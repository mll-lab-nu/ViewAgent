"""Bring up the render services IVP needs, sized to the test sets, on one multi-GPU box.

    python -m view_agent.eval.services start --gpus 0,1,2,3,4,5,6,7
    python -m view_agent.eval.services status
    python -m view_agent.eval.services stop

Each service INSTANCE keeps one scene resident per worker and routes requests by scene
id (sticky inside the instance), so its worker count is the number of distinct test
scenes (read from the IVP test jsonl; 2026-09: ScanNet 29, AI2-THOR 18, Habitat-GS 16).
Inside an instance a scene therefore has exactly one render process. Parallelism per
scene comes from REPLICAS: R identical instances of a service on ports base, base+10,
..., every one spanning all GPUs and holding every scene; the client spreads requests
over them by load (``async_client_routed``, ``least_inflight``), so each scene has R
render processes on R different GPUs. The GPU order handed to every instance is rotated
so all instances of all services together load the cards evenly.

Measured resident VRAM per worker (RTX PRO 6000, 512px renders): ScanNet/Habitat-Sim
~0.22 GB, AI2-THOR ~0.3 GB, Habitat-GS ~1.05 GB. One replica set of all three is ~29 GB.
Defaults for an 8 x 80 GB box: API models (GPUs free) scannet 4, ai2thor 4, habitat_gs 3
(~12 GB per GPU); alongside an SGLang server at mem_fraction_static 0.85 (~8 GB per GPU
left) 2 / 2 / 2. Scale the replicas with the cards you have.

Service processes are the corpus launch scripts (``view_agent/envs/<corpus>/scripts/
launch_service.sh``: a supervisor around the FastAPI app), started detached so they
outlive the caller. Interpreters come from the environment (HABITAT_PY, AI2THOR_PY,
HABITAT_GS_PY; see .env.example). On success ``$VIEWAGENT_ROOT/client_url*.txt`` is
written, which is where the IVP env configs look.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

CORPORA = ["scannet", "ai2thor", "habitat_gs", "scannet_gs"]

#: Replicas per corpus for an 8 x 80 GB box. Keys are the `services.replicas` presets.
REPLICA_PRESETS: Dict[str, Dict[str, int]] = {
    "api": {"scannet": 4, "ai2thor": 4, "habitat_gs": 3, "scannet_gs": 1},     # GPUs hold only the services
    "local": {"scannet": 2, "ai2thor": 2, "habitat_gs": 2, "scannet_gs": 1},   # next to an SGLang server (0.85)
}
PORT_STRIDE = 10   # instance i of a service listens on base_port + 10 * i (bases differ mod 10)

# Where each corpus's IVP test env config lives (only to find its jsonl and client_url file).
_CONFIG_DIR = Path(__file__).resolve().parent / "configs" / "suite"


@dataclass
class ServiceSpec:
    corpus: str
    port: int
    url_file: str                 # relative to VIEWAGENT_ROOT
    launch_script: str            # relative to the repo root
    interpreter_env: str          # env var naming the python for this service
    interpreter_default: str      # ...and its default
    launch_env_name: str          # the variable the launch script reads the interpreter from
    omp_cap: int = 1
    data_root_env: Optional[str] = None      # env var naming the service's scene data root...
    data_root_default: Optional[str] = None  # ...and its default, relative to VIEWAGENT_ROOT
    #: Extra variables the launch script needs, e.g. which renderer backend to use. Set
    #: here rather than left to the host, so a deployment cannot silently pick another one.
    extra_env: Dict[str, str] = field(default_factory=dict)


SPECS: Dict[str, ServiceSpec] = {
    "scannet": ServiceSpec(
        corpus="scannet", port=8767, url_file="client_url.txt",
        launch_script="view_agent/envs/scannet/scripts/launch_service.sh",
        interpreter_env="HABITAT_PY", interpreter_default="~/miniconda3/envs/habitat/bin/python",
        launch_env_name="HABITAT_PY",
        data_root_env="SCANNET_ROOT", data_root_default="data/viewagent_scannet/scans",
    ),
    "ai2thor": ServiceSpec(
        corpus="ai2thor", port=8765, url_file="client_url_ai2thor.txt",
        launch_script="view_agent/envs/ai2thor/scripts/launch_service.sh",
        interpreter_env="AI2THOR_PY", interpreter_default="python",
        launch_env_name="PY_BIN", omp_cap=2,
    ),
    "scannet_gs": ServiceSpec(
        # Same ScanNet scenes through gsplat instead of the mesh (paper Table 3 GS block).
        # A worker holds one scene's gaussians plus a CUDA context, so its worker count is
        # set by GPU memory, not by scene count -- pass --workers scannet_gs=N.
        corpus="scannet_gs", port=8768, url_file="client_url_scannet_gs.txt",
        launch_script="view_agent/envs/scannet/scripts/launch_service_gsplat.sh",
        interpreter_env="GSPLAT_PY", interpreter_default="../conda_envs/viewagent-gs/bin/python",
        launch_env_name="GSPLAT_PY",
        data_root_env="SCANNET_GS_ROOT", data_root_default="data/scannet_3dgs_mcmc",
    ),
    "habitat_gs": ServiceSpec(
        # The Habitat-GS corpus is gaussians, and they are rasterised with gsplat rather
        # than the habitat-gs fork: the fork needs CUDA-GL interop, which it loses on some
        # hosts, and then returns black frames without raising. That is invisible in a
        # rollout -- an agent navigating blank images just scores badly -- so the renderer
        # is pinned here instead of left to the host. On a matched camera the two agree to
        # corr 0.994-0.998. Set HABITAT_GS_BACKEND=habitat_gs to use the fork.
        corpus="habitat_gs", port=8812, url_file="client_url_habitat_gs.txt",
        launch_script="view_agent/envs/scannet/scripts/launch_service.sh",
        interpreter_env="HABITAT_GS_PY", interpreter_default="../conda_envs/viewagent-gs/bin/python",
        launch_env_name="HABITAT_PY",
        data_root_env="SCANNET_ROOT", data_root_default="data/gs_scenes",
        extra_env={"SCANNET_BACKEND": os.environ.get("HABITAT_GS_BACKEND", "habitat_gs_splat")},
    ),
}


# ------------------------------------------------------------------ paths
def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def viewagent_root() -> Path:
    return Path(os.environ.get("VIEWAGENT_ROOT") or repo_root()).expanduser().resolve()


def _runs_dir() -> Path:
    return viewagent_root() / "exps" / "services"


def instance_port(corpus: str, i: int, ports: Optional[Dict[str, List[int]]] = None) -> int:
    """Internal port of instance i: ``ports[corpus][i]`` when given, else base + 10 i."""
    if ports and corpus in ports and i < len(ports[corpus]):
        return int(ports[corpus][i])
    return SPECS[corpus].port + PORT_STRIDE * i


def public_url(port: int, public) -> Optional[str]:
    """How a client on another host reaches internal ``port``, or None for a local run.

    ``public`` is a dict ``{"host": "http://1.2.3.4", "port_map": {8080: 41703, ...}}``.
    A port with no entry in ``port_map`` is assumed to be reachable as itself, which is
    the usual case; a mapping is only needed where the host forwards a service's port to
    a different external one. Both may instead come from the environment, as
    ``RENDER_PUBLIC_HOST`` and ``RENDER_PORT_MAP`` (``"8080:41703,8081:41704"``), so a
    deployment can set them without editing a config.
    """
    if not public:
        return None
    if public is True or isinstance(public, str):
        host = os.environ.get("RENDER_PUBLIC_HOST", "")
        mapping = {}
        for item in (os.environ.get("RENDER_PORT_MAP") or "").split(","):
            if ":" in item:
                internal, _, external = item.partition(":")
                mapping[internal.strip()] = external.strip()
        if not host:
            raise RuntimeError(
                "a public deployment needs RENDER_PUBLIC_HOST (and RENDER_PORT_MAP when "
                "the host forwards service ports to different external ones)")
        public = {"host": host, "port_map": mapping}
    host = str(public.get("host", "")).rstrip("/")
    port_map = dict(public.get("port_map") or {})
    ext = port_map.get(port, port_map.get(str(port), port))
    return f"{host}:{ext}"


def _registry_path(corpus: str) -> Path:
    return _runs_dir() / corpus / "instances.json"


def instance_dir(corpus: str, i: int) -> Path:
    return _runs_dir() / corpus / f"r{i}"


def resolve_replicas(replicas) -> Dict[str, int]:
    """``replicas`` is a preset name ("api" / "local"), a per-corpus dict, or None (= 1 each)."""
    if replicas is None:
        return {c: 1 for c in CORPORA}
    if isinstance(replicas, str):
        if replicas not in REPLICA_PRESETS:
            raise ValueError(f"unknown replicas preset {replicas!r}; presets: {sorted(REPLICA_PRESETS)}")
        return dict(REPLICA_PRESETS[replicas])
    out = {c: 1 for c in CORPORA}
    out.update({k: int(v) for k, v in dict(replicas).items()})
    return out


# ------------------------------------------------------------------ scenes
def ivp_test_jsonl(corpus: str) -> Path:
    """The IVP test jsonl of a corpus, as named in its eval config."""
    import yaml

    cfg = yaml.safe_load((_CONFIG_DIR / f"{corpus}_test.yaml").read_text())
    for env in cfg["envs"]:
        if str(env["tag_id"]).endswith("_ivp"):
            path = str(env["config"]["jsonl_path"]).replace("${fileroot}", str(viewagent_root()))
            return Path(path)
    raise KeyError(f"no IVP env in {corpus}_test.yaml")


def count_scenes(jsonl: Path) -> int:
    """Distinct ``scene_id`` values in a jsonl (one worker per scene is the target)."""
    scenes = set()
    with open(jsonl, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                scenes.add(json.loads(line)["scene_id"])
    return len(scenes)


def default_workers(corpus: str) -> int:
    jsonl = ivp_test_jsonl(corpus)
    if not jsonl.is_file():
        raise FileNotFoundError(f"{corpus}: test jsonl {jsonl} missing (download_data.sh client), "
                                "so the worker count cannot be derived; pass --workers")
    return count_scenes(jsonl)


# ------------------------------------------------------------------ placement
def plan_gpus(workers: Dict[str, int], gpus: List[int],
              replicas: Optional[Dict[str, int]] = None) -> Dict[Tuple[str, int], List[int]]:
    """GPU order per (corpus, instance), rotated so all instances together load the cards evenly.

    An instance places worker i on ``gpus[i % len(gpus)]``, so 29 workers on 8 GPUs put 4 on
    the first five cards and 3 on the rest. Starting the next instance where the previous
    one stopped evens that out.
    """
    replicas = replicas or {c: 1 for c in workers}
    plan: Dict[Tuple[str, int], List[int]] = {}
    offset = 0
    for corpus in CORPORA:
        if corpus not in workers:
            continue
        for i in range(replicas.get(corpus, 1)):
            plan[(corpus, i)] = gpus[offset % len(gpus):] + gpus[:offset % len(gpus)]
            offset += workers[corpus]
    return plan


def per_gpu_load(workers: Dict[str, int], plan: Dict[Tuple[str, int], List[int]]) -> Dict[int, int]:
    load: Dict[int, int] = {}
    for (corpus, _i), gpus in plan.items():
        for w in range(workers[corpus]):
            g = gpus[w % len(gpus)]
            load[g] = load.get(g, 0) + 1
    return dict(sorted(load.items()))


# ------------------------------------------------------------------ health
def healthy(url: str, timeout: float = 3.0) -> bool:
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def url_of(corpus: str) -> Optional[str]:
    """The URL the env configs will read for this corpus, if the url file exists."""
    p = viewagent_root() / SPECS[corpus].url_file
    if p.exists():
        text = p.read_text().strip()
        return text or None
    return None


def urls_of(corpus: str) -> List[str]:
    url = url_of(corpus)
    return [u for u in (url or "").split(";") if u]


def local_urls_of(corpus: str) -> List[str]:
    """The instances' internal URLs, from the registry written at start (public deployments
    cannot health-check themselves through the public address)."""
    reg = _registry_path(corpus)
    if reg.exists():
        try:
            return [f"http://127.0.0.1:{p}" for p in json.loads(reg.read_text()).get("ports", [])]
        except Exception:
            pass
    return urls_of(corpus)


def running(corpus: str, replicas: Optional[int] = None) -> bool:
    """All instances answer; with ``replicas``, also exactly that many of them."""
    urls = local_urls_of(corpus)
    if not urls or (replicas is not None and len(urls) != replicas):
        return False
    return all(healthy(u) for u in urls)


# ------------------------------------------------------------------ start / stop
def start(
    corpora: Iterable[str],
    gpus: List[int],
    workers: Optional[Dict[str, int]] = None,
    replicas=None,
    reuse_running: bool = True,
    host_url: Optional[str] = None,
    wait_s: float = 300.0,
    ports: Optional[Dict[str, List[int]]] = None,
    public=None,
    proxy_ports: Optional[Dict[str, int]] = None,
    log=print,
) -> Dict[str, str]:
    """Start ``replicas`` instances of each service; return corpus -> "url1;url2;..." (also written to the url files).

    ``ports`` pins the internal port of every instance (needed when the box only exposes
    fixed ports), ``public`` (see :func:`public_url`) makes the url files carry the addresses
    a client on another machine uses. ``proxy_ports`` (corpus -> port) puts one least-
    connections balancer per corpus on that port in front of its instances, so a box with
    few exposed ports still publishes every replica behind one URL. A token in
    RENDER_SERVICE_TOKEN is required from every client (UNIFIED_API_KEY on the service
    side) -- set one for a public deployment.
    """
    corpora = [c for c in CORPORA if c in set(corpora)]
    workers = dict(workers or {})
    for c in corpora:
        if not workers.get(c):
            workers[c] = default_workers(c)
    reps = resolve_replicas(replicas)
    plan = plan_gpus({c: workers[c] for c in corpora}, gpus, reps)
    root = viewagent_root()
    runs = _runs_dir()
    runs.mkdir(parents=True, exist_ok=True)
    host_url = host_url or os.environ.get("SERVICE_HOST_URL", "http://127.0.0.1")
    urls: Dict[str, str] = {}

    log(f"render services: workers/instance={workers} replicas={ {c: reps[c] for c in corpora} } "
        f"per-gpu workers={per_gpu_load(workers, plan)}")
    internal: Dict[str, List[int]] = {}          # corpus -> internal ports of its instances
    pending: List[Tuple[str, int]] = []
    for c in corpora:
        spec = SPECS[c]
        if reuse_running and running(c, reps[c]):
            internal[c] = _internal_ports_of(c)
            log(f"{c}: {reps[c]} healthy instance(s) on ports {internal[c]}, keeping them")
            continue
        stop([c], log=log)   # a stale or differently-sized deployment
        interp = os.path.expanduser(os.environ.get(spec.interpreter_env, spec.interpreter_default))
        if not (interp == "python" or Path(interp).exists()):
            raise FileNotFoundError(f"{c}: interpreter {interp} not found; set {spec.interpreter_env} in .env")
        data_root = None
        if spec.data_root_env:
            data_root = Path(os.environ.get(spec.data_root_env) or root / spec.data_root_default)
            if not data_root.is_dir():
                raise FileNotFoundError(f"{c}: scene data root {data_root} missing; set {spec.data_root_env} "
                                        f"in .env or run download_data.sh service")
        if public and not os.environ.get("RENDER_SERVICE_TOKEN"):
            raise RuntimeError("a public deployment needs RENDER_SERVICE_TOKEN in .env (shared with the clients)")
        internal[c] = []
        for i in range(reps[c]):
            env = dict(os.environ)
            env.update(spec.extra_env)
            if spec.data_root_env and data_root is not None:
                env[spec.data_root_env] = str(data_root)
            env[spec.launch_env_name] = interp
            env["VIEWAGENT_ROOT"] = str(root)
            env["RUN_DIR"] = str(instance_dir(c, i))
            if os.environ.get("RENDER_SERVICE_TOKEN"):
                env["UNIFIED_API_KEY"] = os.environ["RENDER_SERVICE_TOKEN"]
            gpu_arg = ",".join(str(g) for g in plan[(c, i)])
            port = instance_port(c, i, ports)
            if not (proxy_ports and c in proxy_ports):
                public_url(port, public)   # fail before launching if the port is not reachable from outside
            cmd = ["bash", str(repo_root() / spec.launch_script), str(workers[c]), gpu_arg,
                   str(spec.omp_cap), str(port), "864000"]
            instance_dir(c, i).mkdir(parents=True, exist_ok=True)
            launch_log = open(instance_dir(c, i) / "launch.log", "ab")
            subprocess.Popen(cmd, env=env, stdout=launch_log, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True, cwd=str(root))
            log(f"{c}[{i}]: launching {workers[c]} workers on GPUs {gpu_arg} (port {port}, {interp})")
            internal[c].append(port)
            pending.append((c, i))

    deadline = time.time() + wait_s
    while pending and time.time() < deadline:
        for c, i in list(pending):
            port = instance_port(c, i, ports)
            if healthy(f"http://127.0.0.1:{port}"):
                log(f"{c}[{i}]: up on :{port}")
                pending.remove((c, i))
        if pending:
            time.sleep(3)
    for c, i in pending:
        raise RuntimeError(f"{c}[{i}] not healthy after {wait_s:.0f}s; see {instance_dir(c, i)}/launch.log "
                           f"and {instance_dir(c, i)}/service_*.log")

    # Publish: a balancer per corpus (when asked) or every instance; the url file gets the
    # addresses a client uses, the registry the internal ports for health checks.
    for c in corpora:
        proxy_port = int(proxy_ports[c]) if proxy_ports and c in proxy_ports else None
        if proxy_port is not None:
            _start_balancer(c, proxy_port, [f"http://127.0.0.1:{p}" for p in internal[c]], log)
            urls[c] = public_url(proxy_port, public) or f"{host_url}:{proxy_port}"
        else:
            urls[c] = ";".join(public_url(p, public) or f"{host_url}:{p}" for p in internal[c])
        (root / SPECS[c].url_file).write_text(urls[c] + "\n")
        _registry_path(c).parent.mkdir(parents=True, exist_ok=True)
        _registry_path(c).write_text(json.dumps({"ports": internal[c], "urls": urls[c].split(";"), "proxy_port": proxy_port}))
        log(f"{c}: {len(internal[c])} instance(s) -> {SPECS[c].url_file}: {urls[c]}")
    return urls


def _internal_ports_of(corpus: str) -> List[int]:
    """Internal ports of a running deployment: the registry, else the url file's localhost ports."""
    reg = _registry_path(corpus)
    if reg.exists():
        try:
            return [int(p) for p in json.loads(reg.read_text()).get("ports", [])]
        except Exception:
            pass
    out = []
    for u in urls_of(corpus):
        m = re.search(r":(\d+)$", u)
        if m:
            out.append(int(m.group(1)))
    return out


def _start_balancer(corpus: str, port: int, backends: List[str], log=print, wait_s: float = 60.0) -> None:
    """One least-connections proxy in front of the corpus's instances, detached."""
    d = _runs_dir() / corpus
    d.mkdir(parents=True, exist_ok=True)
    pidfile = d / "balancer.pid"
    if pidfile.exists():
        try:
            os.killpg(int(pidfile.read_text().strip()), signal.SIGTERM)
            time.sleep(1)
        except (ProcessLookupError, ValueError):
            pass
    env = dict(os.environ)
    if os.environ.get("RENDER_SERVICE_TOKEN"):
        env["UNIFIED_API_KEY"] = os.environ["RENDER_SERVICE_TOKEN"]
    cmd = [sys.executable, "-m", "view_agent.envs._common.service.balancer", "--port", str(port),
           "--backends", ",".join(backends)]
    with open(d / "balancer.log", "ab") as f:
        proc = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
    (d / "balancer.pid").write_text(str(proc.pid))
    deadline = time.time() + wait_s
    while time.time() < deadline:
        if healthy(f"http://127.0.0.1:{port}"):
            log(f"{corpus}: balancer on :{port} -> {len(backends)} instances")
            return
        if proc.poll() is not None:
            break
        time.sleep(1)
    raise RuntimeError(f"{corpus}: balancer on :{port} did not come up; see {d / 'balancer.log'}")


def stop(corpora: Optional[Iterable[str]] = None, log=print) -> None:
    """Stop every instance's supervisor (each reaps its own worker process group)."""
    for c in (corpora or CORPORA):
        pidfiles = list((_runs_dir() / c).glob("r*/supervisor.pid")) + [_runs_dir() / c / "supervisor.pid"]
        for pidfile in pidfiles:
            if not pidfile.exists():
                continue
            try:
                os.kill(int(pidfile.read_text().strip()), signal.SIGTERM)
                log(f"stopped {c} ({pidfile.parent.name})")
            except (ProcessLookupError, ValueError):
                pass
            pidfile.unlink(missing_ok=True)
        bal = _runs_dir() / c / "balancer.pid"
        if bal.exists():
            try:
                os.killpg(int(bal.read_text().strip()), signal.SIGTERM)
                log(f"stopped {c} balancer")
            except (ProcessLookupError, ValueError):
                pass
            bal.unlink(missing_ok=True)
        _registry_path(c).unlink(missing_ok=True)


def status(log=print) -> None:
    for c in CORPORA:
        urls = urls_of(c)
        if not urls:
            log(f"{c:11s} no url file")
            continue
        local = local_urls_of(c)
        for k, u in enumerate(urls):
            probe = local[k] if k < len(local) else u
            state = "healthy" if healthy(probe) else "DOWN"
            log(f"{c:11s} {u:40s} {state}" + (f"  (checked at {probe})" if probe != u else ""))


# ------------------------------------------------------------------ CLI
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("--gpus", default="0", help="comma-separated GPU ids, e.g. 0,1,2,3,4,5,6,7")
    s.add_argument("--corpora", nargs="*", default=CORPORA)
    s.add_argument("--workers", default="", help="override per instance, e.g. scannet=29 (default: test scene count)")
    s.add_argument("--replicas", default="api", help="instances per service: preset api|local, or scannet=4,ai2thor=4,habitat_gs=3")
    s.add_argument("--no-reuse", action="store_true", help="restart even if a healthy deployment is up")
    s.add_argument("--ports", default="", help="internal ports per instance, e.g. 'scannet=8080,8086,6006;ai2thor=1111,10100;habitat_gs=10200,8384'")
    s.add_argument("--public", default="", help="'http://host' for clients on another machine "
                   "(add --port-map when the host forwards service ports), or 'env' to read "
                   "RENDER_PUBLIC_HOST and RENDER_PORT_MAP")
    s.add_argument("--port-map", default="", help="internal=external pairs for --public http://host, e.g. 8080=41703,8086=41204")
    s.add_argument("--proxy-ports", default="", help="one balancer per corpus on these ports, e.g. scannet=8086,ai2thor=10100,habitat_gs=10200")
    st = sub.add_parser("stop")
    st.add_argument("--corpora", nargs="*", default=CORPORA)
    sub.add_parser("status")
    p = sub.add_parser("plan", help="print worker counts and GPU placement without starting anything")
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--replicas", default="api")
    args = ap.parse_args(argv)

    def parse_replicas(text: str):
        return text if text in REPLICA_PRESETS else {k: int(v) for k, v in (kv.split("=") for kv in text.split(",") if kv)}

    if args.cmd == "start":
        workers = {k: int(v) for k, v in (kv.split("=") for kv in args.workers.split(",") if kv)}
        ports = {k: [int(x) for x in v.split(",")] for k, v in (kv.split("=") for kv in args.ports.split(";") if kv)}
        public = None
        if args.public == "env":
            public = "env"
        elif args.public:
            public = {"host": args.public, "port_map": {int(a): int(b) for a, b in (kv.split("=") for kv in args.port_map.split(",") if kv)}}
        proxy_ports = {k: int(v) for k, v in (kv.split("=") for kv in args.proxy_ports.split(",") if kv)}
        start(args.corpora, [int(g) for g in args.gpus.split(",")], workers, replicas=parse_replicas(args.replicas),
              reuse_running=not args.no_reuse, ports=ports or None, public=public, proxy_ports=proxy_ports or None)
    elif args.cmd == "stop":
        stop(args.corpora)
    elif args.cmd == "status":
        status()
    elif args.cmd == "plan":
        w = {c: default_workers(c) for c in CORPORA}
        gpus = [int(g) for g in args.gpus.split(",")]
        reps = resolve_replicas(parse_replicas(args.replicas))
        plan = plan_gpus(w, gpus, reps)
        print(f"workers per instance (= distinct test scenes): {w}   replicas: {reps}")
        print(f"gpu order per instance: {plan}")
        print(f"workers per gpu: {per_gpu_load(w, plan)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
