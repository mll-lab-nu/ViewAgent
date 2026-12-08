"""Headless AI2-THOR rendering probe for one GPU host (256x256, ThirdPartyCamera).

Answers, on the host it runs on:
  1. Can Unity's CloudRendering build (Vulkan) render real frames here?  Vulkan loader + the
     NVIDIA ICD are located (or written), devices are enumerated through ctypes and matched to
     CUDA devices by UUID, which also produces ai2thor's ``cuda-vulkan-mapping.json``
     (ai2thor builds it with ``vulkaninfo``, which hosts often lack).
  2. Per-controller latency and host-level throughput with 1, 1-per-GPU and k-per-GPU
     controllers, scene-reset time, GPU memory per controller, flat (black) frames.
  3. The same on the CPU through Mesa lavapipe (``--lvp_icd``), and the mean absolute pixel
     difference between the two renderers on identical poses.

Every phase writes into ``--out`` (results.json + a few PNGs); a phase that fails records
its error and the probe moves on.

    python -m view_agent.envs.ai2thor.tests.headless_probe --out /tmp/thor_probe \\
        [--gpus 0,1,2,3,4,5,6,7] [--per_gpu 1,4] [--lvp_icd lvp_icd.json --lvp_procs 16,32]
        [--build_dir <unzipped thor-CloudRendering-<commit> dir>] [--skip_gpu]
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import glob
import json
import multiprocessing as mp
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any, Dict, List, Optional

SIZE = 256
FOV = 90.0
SCENES = ["FloorPlan1", "FloorPlan201", "FloorPlan301", "FloorPlan401", "FloorPlan2", "FloorPlan202",
          "FloorPlan302", "FloorPlan402", "FloorPlan3", "FloorPlan203", "FloorPlan303", "FloorPlan403",
          "FloorPlan4", "FloorPlan204", "FloorPlan304", "FloorPlan404", "FloorPlan5", "FloorPlan205",
          "FloorPlan305", "FloorPlan405", "FloorPlan6", "FloorPlan206", "FloorPlan306", "FloorPlan406",
          "FloorPlan7", "FloorPlan207", "FloorPlan307", "FloorPlan407", "FloorPlan8", "FloorPlan208",
          "FloorPlan308", "FloorPlan408"]
NV_LIB_DIRS = tuple(d for d in os.environ.get("NV_LIB_DIRS", "").split(":") if d) + (
    "/usr/lib64-nvidia", "/usr/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib/nvidia")
NV_LIB_PATTERNS = ("libGLX_nvidia.so*", "libnvidia-glcore.so*", "libnvidia-glsi.so*", "libnvidia-glvkspirv.so*",
                   "libnvidia-tls.so*", "libnvidia-gpucomp.so*", "libnvidia-eglcore.so*", "libnvidia-rtcore.so*",
                   "libnvidia-cbl.so*", "libnvidia-allocator.so*")


# ----------------------------------------------------------------------------- environment

def sh(cmd: List[str], timeout: float = 60.0) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception as exc:  # noqa: BLE001
        return f"ERR {exc!r}"


def host_report() -> Dict[str, Any]:
    cpu = ""
    try:
        cpu = next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")), "")
    except OSError:
        pass
    mem = ""
    try:
        mem = next((ln.split(":", 1)[1].strip() for ln in open("/proc/meminfo") if ln.startswith("MemTotal")), "")
    except OSError:
        pass
    return {"host": platform.node(), "cpu": cpu, "nproc": os.cpu_count(), "mem": mem,
            "loadavg": os.getloadavg(), "gpus": sh(["nvidia-smi", "-L"]).strip().splitlines(),
            "driver": sh(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]).strip().splitlines()[:1],
            "dev_nodes": sorted(os.path.basename(p) for p in glob.glob("/dev/nvidia*") + glob.glob("/dev/dri/*")),
            "system_vulkan_loader": ctypes.util.find_library("vulkan"),
            "system_icds": sorted(glob.glob("/usr/share/vulkan/icd.d/*") + glob.glob("/etc/vulkan/icd.d/*"))}


def prepare_nvidia_icd(workdir: str) -> Dict[str, Any]:
    """Symlink the NVIDIA Vulkan driver libraries into one dir and write an ICD manifest for them."""
    libdir = os.path.join(workdir, "nv-libs")
    os.makedirs(libdir, exist_ok=True)
    found: Dict[str, str] = {}
    for d in NV_LIB_DIRS:
        for pat in NV_LIB_PATTERNS:
            for f in glob.glob(os.path.join(d, pat)):
                name = os.path.basename(f)
                if name not in found:
                    found[name] = f
                    dst = os.path.join(libdir, name)
                    if not os.path.lexists(dst):
                        os.symlink(f, dst)
    glx = next((found[n] for n in ("libGLX_nvidia.so.0",) if n in found), None)
    if glx is None:
        glx = next((p for n, p in sorted(found.items()) if n.startswith("libGLX_nvidia.so")), None)
    icd = None
    if glx is not None:
        icd = os.path.join(workdir, "nvidia_icd.json")
        with open(icd, "w") as fh:
            json.dump({"file_format_version": "1.0.1", "ICD": {"library_path": glx, "api_version": "1.3.0"}}, fh)
    return {"libdir": libdir, "icd": icd, "libs": sorted(found)}


def vk_env(icd: str, extra_libdirs: List[str]) -> Dict[str, str]:
    env = dict(os.environ)
    env["VK_ICD_FILENAMES"] = icd
    env["VK_DRIVER_FILES"] = icd
    ld = [d for d in extra_libdirs if d]
    env["LD_LIBRARY_PATH"] = ":".join(ld + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
    env.pop("CUDA_VISIBLE_DEVICES", None)
    return env


VK_ENUM = r"""
import ctypes, json, sys
try:
    vk = ctypes.CDLL("libvulkan.so.1")
except OSError as e:
    print("VK_RESULT " + json.dumps({"error": "loader: " + str(e)})); sys.exit(0)
class AppInfo(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p), ("pApplicationName", ctypes.c_char_p),
                ("applicationVersion", ctypes.c_uint32), ("pEngineName", ctypes.c_char_p),
                ("engineVersion", ctypes.c_uint32), ("apiVersion", ctypes.c_uint32)]
class InstInfo(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
                ("pApplicationInfo", ctypes.POINTER(AppInfo)), ("enabledLayerCount", ctypes.c_uint32),
                ("ppEnabledLayerNames", ctypes.c_void_p), ("enabledExtensionCount", ctypes.c_uint32),
                ("ppEnabledExtensionNames", ctypes.c_void_p)]
app = AppInfo(0, None, b"probe", 1, b"probe", 1, (1 << 22) | (1 << 12))   # VK_API_VERSION_1_1
ci = InstInfo(1, None, 0, ctypes.pointer(app), 0, None, 0, None)
inst = ctypes.c_void_p()
r = vk.vkCreateInstance(ctypes.byref(ci), None, ctypes.byref(inst))
if r != 0:
    print("VK_RESULT " + json.dumps({"error": f"vkCreateInstance={r}"})); sys.exit(0)
n = ctypes.c_uint32(0)
vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(n), None)
devs = (ctypes.c_void_p * n.value)()
vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(n), devs)
vk.vkGetInstanceProcAddr.restype = ctypes.c_void_p
fp = vk.vkGetInstanceProcAddr(inst, b"vkGetPhysicalDeviceProperties2")
GP2 = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)(fp)
out = []
for i in range(n.value):
    idp = (ctypes.c_ubyte * 64)()
    ctypes.memset(idp, 0, 64)
    ctypes.c_int.from_buffer(idp, 0).value = 1000071004            # PHYSICAL_DEVICE_ID_PROPERTIES
    p2 = (ctypes.c_ubyte * 2048)()
    ctypes.memset(p2, 0, 2048)
    ctypes.c_int.from_buffer(p2, 0).value = 1000059001             # PHYSICAL_DEVICE_PROPERTIES_2
    ctypes.c_void_p.from_buffer(p2, 8).value = ctypes.addressof(idp)
    GP2(devs[i], ctypes.addressof(p2))
    dtype = ctypes.c_uint32.from_buffer(p2, 16 + 16).value
    name = bytes(p2[16 + 20:16 + 20 + 256]).split(b"\0", 1)[0].decode(errors="replace")
    u = bytes(idp[16:32]).hex()
    uuid = f"{u[:8]}-{u[8:12]}-{u[12:16]}-{u[16:20]}-{u[20:]}"
    out.append({"index": i, "name": name, "type": dtype, "uuid": uuid})
print("VK_RESULT " + json.dumps({"devices": out}))
"""


def vk_enumerate(env: Dict[str, str]) -> Dict[str, Any]:
    p = subprocess.run([sys.executable, "-c", VK_ENUM], env=env, capture_output=True, text=True, timeout=120)
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("VK_RESULT ")), None)
    if line is None:
        return {"error": (p.stdout + p.stderr)[-600:]}
    return json.loads(line[len("VK_RESULT "):])


def cuda_vulkan_mapping(vk_devices: List[Dict[str, Any]]) -> Dict[int, int]:
    """CUDA index -> Vulkan index by device UUID (what ai2thor derives from vulkaninfo)."""
    by_uuid = {d["uuid"].lower(): d["index"] for d in vk_devices}
    out: Dict[int, int] = {}
    for ln in sh(["nvidia-smi", "-L"]).splitlines():
        m = re.match(r"GPU (\d+):.*\(UUID: GPU-([0-9a-fA-F-]+)\)", ln)
        if m and m.group(2).lower() in by_uuid:
            out[int(m.group(1))] = by_uuid[m.group(2).lower()]
    return out


# ----------------------------------------------------------------------------- rendering workers

def _gpu_rows(pids) -> List[Dict[str, Any]]:
    rows = []
    for ln in sh(["nvidia-smi"]).splitlines():
        m = re.match(r"\|\s+(\d+)\s+\S+\s+\S+\s+(\d+)\s+(\S+)\s+.*?\s+(\d+)MiB", ln)
        if m and int(m.group(2)) in pids:
            rows.append({"gpu": int(m.group(1)), "pid": int(m.group(2)), "type": m.group(3), "mib": int(m.group(4))})
    return rows


def _unity_kids():
    import psutil
    return [p for p in psutil.Process().children(recursive=True)
            if "thor" in (p.name() + " ".join(p.cmdline())).lower()]


def _poses(c, n: int, rng: random.Random) -> List[Dict[str, Any]]:
    pts = c.step(action="GetReachablePositions").metadata["actionReturn"]
    out = []
    for _ in range(n):
        p = rng.choice(pts)
        out.append({"position": {"x": p["x"], "y": 1.2 + 0.25 * rng.randrange(4), "z": p["z"]},
                    "rotation": {"x": float(rng.choice([-30, 0, 30])), "y": 30.0 * rng.randrange(12), "z": 0.0}})
    return out


def render_worker(args: Dict[str, Any], barrier, q) -> None:
    """One Unity controller: start, (optionally) park the main camera, render n poses, report."""
    try:
        for k, v in args.get("env", {}).items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        import numpy as np
        from ai2thor.controller import Controller
        from ai2thor.platform import CloudRendering
        if os.environ.get("VK_ICD_FILENAMES"):
            # ai2thor validates the platform with ctypes.util.find_library("vulkan"), which misses a loader that is
            # only on LD_LIBRARY_PATH; the loader and ICD are explicit here, Unity finds them through the environment.
            CloudRendering.validate = classmethod(lambda cls, request: [])
        kw = dict(platform=CloudRendering, scene=args["scene"], width=SIZE, height=SIZE, fieldOfView=FOV,
                  renderDepthImage=False, renderInstanceSegmentation=False, agentMode="default")
        if args.get("gpu_device") is not None:
            kw["gpu_device"] = int(args["gpu_device"])
        if args.get("local_executable_path"):
            kw["local_executable_path"] = args["local_executable_path"]
        t = time.time()
        c = Controller(**kw)
        start_s = time.time() - t
        main_std = float(c.last_event.frame.std())
        rng = random.Random(args.get("seed", 0))
        poses = args.get("poses") or _poses(c, args["n"] + 3, rng)      # needs the agent on the floor
        c.step(action="AddThirdPartyCamera", position={"x": 0, "y": 1.5, "z": 0}, rotation={"x": 0, "y": 0, "z": 0},
               fieldOfView=FOV)
        if args.get("park", True):
            # the main camera looks into empty space so only the ThirdPartyCamera costs render time
            c.step(action="TeleportFull", x=0.0, y=50.0, z=0.0, rotation={"x": 0, "y": 0, "z": 0}, horizon=-30.0,
                   standing=True, forceAction=True)
        kids = _unity_kids()
        rows = _gpu_rows({k.pid for k in kids})

        def one(p):
            ev = c.step(action="UpdateThirdPartyCamera", thirdPartyCameraId=0, position=p["position"],
                        rotation=p["rotation"], fieldOfView=FOV)
            return np.ascontiguousarray(ev.third_party_camera_frames[0][..., :3])

        for p in poses[:3]:
            one(p)
        if barrier is not None:
            barrier.wait(timeout=600)
        cpu0 = sum(k.cpu_times().user + k.cpu_times().system for k in kids)
        lat, frames = [], []
        t0 = time.time()
        for p in poses[3:]:
            t = time.perf_counter()
            frames.append(one(p))
            lat.append(time.perf_counter() - t)
        wall = time.time() - t0
        cpu1 = sum(k.cpu_times().user + k.cpu_times().system for k in kids)
        t = time.time()
        c.reset(scene=SCENES[(SCENES.index(args["scene"]) + 1) % len(SCENES)] if args["scene"] in SCENES else args["scene"])
        reset_s = time.time() - t
        res = {"scene": args["scene"], "gpu_device": args.get("gpu_device"), "start_s": round(start_s, 2),
               "reset_s": round(reset_s, 2), "main_frame_std": round(main_std, 2), "n": len(lat), "wall": wall,
               "lat_ms": sorted(round(x * 1e3, 2) for x in lat),
               "unity_cpu_s_per_img": round((cpu1 - cpu0) / max(1, len(lat)), 4),
               "flat": int(sum(1 for f in frames if f.std() <= 1.0)), "gpu_rows": rows,
               "rss_mib": round(sum(k.memory_info().rss for k in kids) / 2**20, 1)}
        if args.get("save_frames"):
            res["frames_npy"] = args["save_frames"]
            np.save(args["save_frames"], np.stack(frames[: args.get("keep", 8)]))
        c.stop()
        q.put(res)
    except Exception as exc:  # noqa: BLE001
        q.put({"scene": args.get("scene"), "gpu_device": args.get("gpu_device"), "error": repr(exc)[:400],
               "tb": traceback.format_exc()[-1500:]})


def run_group(jobs: List[Dict[str, Any]], timeout: float = 1800.0) -> Dict[str, Any]:
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(len(jobs)) if len(jobs) > 1 else None
    q = ctx.Queue()
    procs = [ctx.Process(target=render_worker, args=(j, barrier, q)) for j in jobs]
    for p in procs:
        p.start()
    rows = []
    deadline = time.time() + timeout
    for _ in procs:
        try:
            rows.append(q.get(timeout=max(1.0, deadline - time.time())))
        except Exception:  # noqa: BLE001
            rows.append({"error": "timeout"})
            break
    if barrier is not None:
        try:
            barrier.abort()
        except Exception:  # noqa: BLE001
            pass
    for p in procs:
        p.join(timeout=30)
        if p.is_alive():
            p.kill()
    ok = [r for r in rows if "error" not in r]
    lat = sorted(x for r in ok for x in r["lat_ms"])
    pct = (lambda f: lat[min(len(lat) - 1, int(f * len(lat)))] if lat else None)
    summary = {"procs": len(jobs), "ok": len(ok), "errors": [r for r in rows if "error" in r][:3],
               "agg_img_per_s": round(sum(r["n"] for r in ok) / max(r["wall"] for r in ok), 1) if ok else 0.0,
               "lat_ms_p50": pct(0.5), "lat_ms_p90": pct(0.9), "lat_ms_p99": pct(0.99),
               "flat": sum(r["flat"] for r in ok), "start_s_max": max((r["start_s"] for r in ok), default=None),
               "reset_s_mean": round(sum(r["reset_s"] for r in ok) / len(ok), 2) if ok else None,
               "unity_cpu_s_per_img": round(sum(r["unity_cpu_s_per_img"] for r in ok) / len(ok), 4) if ok else None,
               "gpu_mib_per_proc": sorted({row["mib"] for r in ok for row in r["gpu_rows"]})[-3:] if ok else [],
               "gpus_touched": sorted({row["gpu"] for r in ok for row in r["gpu_rows"]}) if ok else [],
               "rss_mib_mean": round(sum(r["rss_mib"] for r in ok) / len(ok), 1) if ok else None}
    return {"summary": summary, "rows": [{k: v for k, v in r.items() if k != "lat_ms"} for r in rows]}


# ----------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", default="")
    ap.add_argument("--per_gpu", default="1,4")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--skip_gpu", action="store_true")
    ap.add_argument("--lvp_icd", default="")
    ap.add_argument("--lvp_libdir", default="", help="extra LD_LIBRARY_PATH for lavapipe's dependencies")
    ap.add_argument("--lvp_procs", default="16,32")
    ap.add_argument("--lvp_threads", type=int, default=2)
    ap.add_argument("--vulkan_loader_dir", default="", help="dir holding libvulkan.so.1 if the host has none")
    ap.add_argument("--build_dir", default="", help="unzipped thor-CloudRendering-<commit> directory")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res: Dict[str, Any] = {"host": host_report()}
    save = lambda: json.dump(res, open(os.path.join(args.out, "results.json"), "w"), indent=1, default=str)  # noqa: E731
    save()
    exe = ""
    if args.build_dir:
        cands = [p for p in glob.glob(os.path.join(args.build_dir, "thor-*")) if os.access(p, os.X_OK)
                 and not p.endswith(".so") and os.path.isfile(p)]
        exe = cands[0] if cands else ""
        res["local_executable_path"] = exe
    work = tempfile.mkdtemp(prefix="thor_probe_")
    nv = prepare_nvidia_icd(work)
    res["nvidia_icd"] = nv
    gpu_frames = {}
    if not args.skip_gpu and nv["icd"]:
        env = vk_env(nv["icd"], [args.vulkan_loader_dir, nv["libdir"]])
        enum = vk_enumerate(env)
        res["vk_enum_nvidia"] = enum
        mapping = cuda_vulkan_mapping(enum.get("devices", []))
        res["cuda_vulkan_mapping"] = mapping
        save()
        if mapping:
            base = os.path.join(os.path.expanduser("~"), ".ai2thor")
            os.makedirs(base, exist_ok=True)
            json.dump({str(k): v for k, v in mapping.items()}, open(os.path.join(base, "cuda-vulkan-mapping.json"), "w"))
            gpus = [int(g) for g in args.gpus.split(",") if g.strip()] or sorted(mapping)
            wenv = {"VK_ICD_FILENAMES": nv["icd"], "VK_DRIVER_FILES": nv["icd"], "CUDA_VISIBLE_DEVICES": None,
                    "LD_LIBRARY_PATH": env["LD_LIBRARY_PATH"]}
            # one controller, one GPU; keep frames for the cross-renderer comparison
            fixed = None
            one = run_group([{"scene": "FloorPlan1", "gpu_device": gpus[0], "n": args.n, "env": wenv, "seed": 0,
                              "local_executable_path": exe,
                              "save_frames": os.path.join(args.out, "gpu_frames.npy"), "keep": 16}])
            res["gpu_single"] = one
            save()
            for per in [int(x) for x in args.per_gpu.split(",") if x.strip()]:
                jobs = [{"scene": SCENES[i % len(SCENES)], "gpu_device": gpus[i % len(gpus)], "n": args.n,
                         "env": wenv, "seed": i, "local_executable_path": exe}
                        for i in range(per * len(gpus))]
                res[f"gpu_{per}_per_gpu"] = run_group(jobs)
                save()
            gpu_frames = {"path": os.path.join(args.out, "gpu_frames.npy")}
    if args.lvp_icd:
        lenv = {"VK_ICD_FILENAMES": args.lvp_icd, "VK_DRIVER_FILES": args.lvp_icd, "CUDA_VISIBLE_DEVICES": None,
                "LP_NUM_THREADS": str(args.lvp_threads),
                "LD_LIBRARY_PATH": ":".join(d for d in (args.vulkan_loader_dir, args.lvp_libdir,
                                                         os.environ.get("LD_LIBRARY_PATH", "")) if d)}
        # Unity's automatic device pick rejects CPU devices; index 0 (the only device) is forced.
        base = os.path.join(os.path.expanduser("~"), ".ai2thor")
        os.makedirs(base, exist_ok=True)
        mp_path = os.path.join(base, "cuda-vulkan-mapping.json")
        if not os.path.exists(mp_path):
            json.dump({"0": 0}, open(mp_path, "w"))
        one = run_group([{"scene": "FloorPlan1", "gpu_device": 0, "n": min(args.n, 40), "env": lenv, "seed": 0,
                          "local_executable_path": exe,
                          "save_frames": os.path.join(args.out, "lvp_frames.npy"), "keep": 16}])
        res["lvp_single"] = one
        save()
        for k in [int(x) for x in args.lvp_procs.split(",") if x.strip()]:
            jobs = [{"scene": SCENES[i % len(SCENES)], "gpu_device": 0, "n": 30, "env": lenv, "seed": i,
                     "local_executable_path": exe} for i in range(k)]
            res[f"lvp_{k}_procs"] = run_group(jobs)
            save()
        if gpu_frames and os.path.exists(gpu_frames["path"]) and os.path.exists(os.path.join(args.out, "lvp_frames.npy")):
            import numpy as np
            a = np.load(gpu_frames["path"]).astype(np.float64)
            b = np.load(os.path.join(args.out, "lvp_frames.npy")).astype(np.float64)
            k = min(len(a), len(b))
            res["gpu_vs_lvp_mad"] = round(float(np.abs(a[:k] - b[:k]).mean()), 3)
            res["gpu_vs_lvp_max"] = int(np.abs(a[:k] - b[:k]).max())
    for name in ("gpu_frames.npy", "lvp_frames.npy"):
        p = os.path.join(args.out, name)
        if os.path.exists(p):
            import numpy as np
            from PIL import Image
            arr = np.load(p)
            Image.fromarray(np.concatenate(list(arr[:4]), axis=1).astype(np.uint8)).save(p.replace(".npy", ".png"))
    save()
    shutil.rmtree(work, ignore_errors=True)
    print("PROBE_DONE " + json.dumps({k: (v.get("summary") if isinstance(v, dict) and "summary" in v else None)
                                      for k, v in res.items() if k.startswith(("gpu_", "lvp_"))}, default=str))


if __name__ == "__main__":
    main()
