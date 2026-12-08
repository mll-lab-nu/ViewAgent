#!/usr/bin/env python3
"""Habitat-GS render service on gsplat: one process, one GPU, many resident scenes.

Speaks the ScanNet-family protocol (``POST /render``, multipart ``meta`` with ``scene_id`` and
``cam_param`` tasks; ``multipart/mixed`` reply), so ``HabitatGSRemoteRenderer`` /
``RemoteRenderer`` talk to it unchanged. Differences from ``scannet/_common/service``:

- No worker pool and no GL. Scenes stay resident on the GPU in an LRU (``--max_resident`` /
  ``--mem_budget_gb``), so a request never waits on a scene reload once warm, and one process
  can hold the whole test split (16 scenes, ~2 GB) or all 129 scenes (~12-20 GB).
- The tasks of one request are rasterized in one batched gsplat call (pixel-identical to
  single calls); PNG encoding runs on a thread pool.
- Errors answer HTTP 200 with zero images and ``meta.error``, exactly like the ScanNet service,
  so clients treat them the same way (``RemoteRenderer`` raises on an empty reply).

Scale-out: run several instances (one per GPU, or several per GPU) and give clients all of
their URLs separated by ``;`` with ``RENDER_ROUTE_POLICY=scene_hash``; every scene then goes
to one instance (rendezvous hashing), so each instance only ever loads its share.

Sharing a GPU with training (one instance per GPU of a training host): ``--max_vram_gb`` caps the
process's caching allocator (an over-cap allocation fails that request instead of growing into the
trainer's memory; the request is retried once after parking every resident scene in host memory),
and ``--idle_release_s`` parks every resident scene in pinned host memory and returns the cached
blocks after that many seconds without a request, so between rollouts (PPO update, SFT stages) the
process holds little more than its CUDA context. Parking and uploading are exact copies, so renders
are bit-identical either way.

    CUDA_VISIBLE_DEVICES=0 python \
        -m view_agent.envs.habitat_gs._common.service.splat_service \
        --gs_root=$HABITAT_GS_ROOT --port=8814 --host=:: \
        --ssl_keyfile=$HOME/.render_tls/key.pem --ssl_certfile=$HOME/.render_tls/cert.pem \
        --warm_scenes=<file or comma list> --mem_budget_gb=4
"""
from __future__ import annotations

import asyncio
import collections
import concurrent.futures
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from view_agent.envs._common.service.app import build_app
from view_agent.envs._common.service.handler import BaseHandler, HandlerResult
from view_agent.envs._common.service.multipart import numpy_to_png_bytes

LOGGER = logging.getLogger("habitat_gs.splat_service")


def _scene_list(value) -> List[str]:
    if not value:
        return []
    if isinstance(value, (list, tuple)):
        items = [str(v) for v in value]
    elif os.path.isfile(str(value)):
        items = [ln.split("#", 1)[0].strip() for ln in open(str(value))]
    else:
        items = [t.strip() for t in str(value).split(",")]
    return [s for s in dict.fromkeys(items) if s]


class SplatHandler(BaseHandler):
    def __init__(self, gs_root: str, device: str = "cuda:0", max_resident: int = 0,
                 mem_budget_gb: float = 0.0, png_threads: int = 8, warm_scenes: Sequence[str] = (),
                 host_cache: bool = True, cache_slack_gb: float = 1.0, max_vram_gb: float = 0.0,
                 idle_release_s: float = 0.0):
        import torch

        self.gs_root = gs_root
        self.device = device
        self.max_resident = int(max_resident)
        self.mem_budget = float(mem_budget_gb) * 2**30
        self._torch = torch
        self._scenes: "collections.OrderedDict[str, Any]" = collections.OrderedDict()
        # Host tier: a scene evicted from the GPU budget is parked in pinned host memory and comes
        # back with one host->device copy (~10 ms per 300 MB) instead of a PLY reload (~1-3 s), so a
        # small GPU budget can serve many scenes (an RL batch touches ~100 at once).
        self.host_cache = bool(host_cache)
        self._host: Dict[str, Any] = {}
        # Rasterization workspaces differ per scene and view, so the caching allocator keeps growing its
        # reserved pool; release the unused part once it exceeds this slack (keeps the process's VRAM
        # near resident scenes + one workspace, e.g. under a hard per-process cap).
        self.cache_slack = float(cache_slack_gb) * 2**30
        self._lock = threading.Lock()                     # one GPU, one rasterization at a time
        self._render_pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="gs-render")
        self._png_pool = concurrent.futures.ThreadPoolExecutor(int(png_threads), thread_name_prefix="gs-png")
        self.warm_scenes = list(warm_scenes)
        self._warm_done = 0
        self.counters = collections.Counter()
        self.lat_ms: "collections.deque[float]" = collections.deque(maxlen=2000)
        self.started = time.time()
        # Co-tenancy with a trainer on the same GPU (see the module docstring).
        self.max_vram = float(max_vram_gb) * 2**30
        if self.max_vram > 0 and torch.cuda.is_available():
            dev = torch.device(device)
            total = torch.cuda.get_device_properties(dev).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, self.max_vram / total), dev)
        self.idle_release_s = float(idle_release_s)
        self._last_use = time.monotonic()
        self._stop = threading.Event()
        if self.idle_release_s > 0:
            threading.Thread(target=self._idle_loop, name="gs-idle", daemon=True).start()

    # ------------------------------------------------------------------ scenes
    def _resident_bytes(self) -> int:
        return sum(s.gpu_bytes() for s in self._scenes.values())

    def _get_scene(self, scene_id: str):
        from view_agent.envs.habitat_gs._common.splat import SplatScene

        s = self._scenes.get(scene_id)
        if s is not None:
            self._scenes.move_to_end(scene_id)
            return s
        t0 = time.time()
        s = self._host.pop(scene_id, None)
        if s is not None:
            try:
                s.to(self.device)
            except BaseException:
                s.to("cpu")                    # back to its pinned copy (exact), still parked
                self._host[scene_id] = s
                raise
            self.counters["scene_uploads"] += 1
            LOGGER.debug("uploaded %s from host in %.3fs", scene_id, time.time() - t0)
        else:
            s = SplatScene(scene_id, root=self.gs_root, device=self.device)
            self.counters["scene_loads"] += 1
            LOGGER.info("loaded %s (%d gaussians, %.0f MB) in %.1fs", scene_id, s.num_gaussians,
                        s.gpu_bytes() / 2**20, time.time() - t0)
        self._scenes[scene_id] = s
        evicted = 0
        while len(self._scenes) > 1 and (
                (self.max_resident and len(self._scenes) > self.max_resident)
                or (self.mem_budget and self._resident_bytes() > self.mem_budget)):
            old_id, old = self._scenes.popitem(last=False)
            if self.host_cache:
                self._host[old_id] = old.to("cpu")
            else:
                old.close()
            evicted += 1
            self.counters["scene_evictions"] += 1
            LOGGER.debug("evicted %s", old_id)
        if evicted:
            self._torch.cuda.empty_cache()     # keep the process's reserved VRAM near the budget
        return s

    def _release_all(self) -> int:
        """Park every resident scene in host memory (or drop it without the host tier) and return the
        allocator's cached blocks. Caller holds ``self._lock``."""
        n = 0
        while self._scenes:
            sid, s = self._scenes.popitem(last=False)
            if self.host_cache:
                self._host[sid] = s.to("cpu")
            else:
                s.close()
            n += 1
        self._torch.cuda.empty_cache()
        return n

    def _idle_loop(self) -> None:
        period = max(1.0, min(10.0, self.idle_release_s / 3))
        while not self._stop.wait(period):
            if not self._scenes or time.monotonic() - self._last_use < self.idle_release_s:
                continue
            with self._lock:
                if not self._scenes or time.monotonic() - self._last_use < self.idle_release_s:
                    continue
                try:
                    n = self._release_all()
                except Exception:  # noqa: BLE001
                    LOGGER.exception("idle release failed")
                    continue
                self.counters["idle_releases"] += 1
                LOGGER.debug("idle %.0fs: parked %d scene(s) in host memory", self.idle_release_s, n)

    def _render(self, scene_id: str, tasks: List[Dict[str, Any]]) -> List[np.ndarray]:
        with self._lock:
            self._last_use = time.monotonic()
            try:
                return self._render_locked(scene_id, tasks)
            except self._torch.cuda.OutOfMemoryError:
                # over the cap (or the card is full): park everything, return the cached blocks, retry once
                self.counters["oom_retries"] += 1
                LOGGER.warning("CUDA OOM rendering %s; parking %d resident scene(s) and retrying once",
                               scene_id, len(self._scenes))
                self._release_all()
                return self._render_locked(scene_id, tasks)
            finally:
                self._last_use = time.monotonic()

    def _render_locked(self, scene_id: str, tasks: List[Dict[str, Any]]) -> List[np.ndarray]:
        """The render itself (caller holds ``self._lock``)."""
        scene = self._get_scene(scene_id)
        out: List[Optional[np.ndarray]] = [None] * len(tasks)
        groups: Dict[tuple, List[int]] = collections.defaultdict(list)
        for i, t in enumerate(tasks):
            if (t.get("mode") or "").lower() != "cam_param":
                raise ValueError(f"task {i}: unsupported mode {t.get('mode')!r} (only cam_param)")
            w, h = (int(v) for v in (t.get("size") or [256, 256]))
            groups[(w, h)].append(i)
        for (w, h), idx in groups.items():
            Ks = [np.asarray(tasks[i]["intrinsics"], dtype=np.float64) for i in idx]
            c2ws = [np.asarray(tasks[i]["extrinsics"], dtype=np.float64) for i in idx]
            imgs = scene.render_batch(Ks, c2ws, w, h)
            for j, i in enumerate(idx):
                out[i] = imgs[j]
        torch = self._torch
        if self.cache_slack and torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > self.cache_slack:
            torch.cuda.empty_cache()
            self.counters["cache_releases"] += 1
        return out  # type: ignore[return-value]

    # ------------------------------------------------------------------ service hooks
    async def astart(self) -> None:
        if not self.warm_scenes:
            return
        loop = asyncio.get_running_loop()

        def warm():
            for sid in self.warm_scenes:
                try:
                    with self._lock:
                        self._get_scene(sid)
                except Exception as exc:  # noqa: BLE001
                    LOGGER.error("warm %s failed: %r", sid, exc)
                self._warm_done += 1
        loop.run_in_executor(None, warm)

    async def handle(self, meta: Dict[str, Any], images) -> HandlerResult:
        t0 = time.perf_counter()
        scene_id = (meta or {}).get("scene_id")
        tasks = (meta or {}).get("tasks") or []
        if not scene_id or not tasks:
            self.counters["bad_request"] += 1
            return HandlerResult(meta={"error": "need scene_id and tasks"}, encoded_images=[])
        loop = asyncio.get_running_loop()
        try:
            arrays = await loop.run_in_executor(self._render_pool, self._render, scene_id, tasks)
            pngs = await asyncio.gather(*[loop.run_in_executor(self._png_pool, numpy_to_png_bytes, a)
                                          for a in arrays])
        except Exception as exc:  # noqa: BLE001
            self.counters["errors"] += 1
            LOGGER.exception("render failed scene=%s", scene_id)
            return HandlerResult(meta={"error": f"{type(exc).__name__}: {exc}", "scene_id": scene_id},
                                 encoded_images=[])
        self.counters["requests"] += 1
        self.counters["images"] += len(pngs)
        self.lat_ms.append((time.perf_counter() - t0) * 1e3)
        return HandlerResult(meta={"scene_id": scene_id, "num_images": len(pngs), "renderer": "gsplat"},
                             encoded_images=list(pngs), image_format="PNG", image_mime="image/png")

    def health(self) -> Dict[str, Any]:
        lat = np.array(self.lat_ms) if self.lat_ms else np.zeros(1)
        torch = self._torch
        return {
            "backend": "habitat_gs_gsplat", "device": self.device,
            "resident": len(self._scenes), "resident_mb": round(self._resident_bytes() / 2**20, 1),
            "host_parked": len(self._host),
            "host_parked_mb": round(sum(s.gpu_bytes() for s in self._host.values()) / 2**20, 1),
            "warm": {"done": self._warm_done, "total": len(self.warm_scenes)},
            "counters": dict(self.counters),
            "latency_ms": {"p50": round(float(np.percentile(lat, 50)), 2),
                           "p95": round(float(np.percentile(lat, 95)), 2)},
            "cuda_alloc_mb": round(torch.cuda.memory_allocated() / 2**20, 1),
            "cuda_reserved_mb": round(torch.cuda.memory_reserved() / 2**20, 1),
            "cuda_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1),
            "max_vram_mb": round(self.max_vram / 2**20, 1) if self.max_vram else None,
            "idle_release_s": self.idle_release_s or None,
            "uptime_s": round(time.time() - self.started, 1),
        }

    async def aclose(self) -> None:
        self._stop.set()
        self._render_pool.shutdown(wait=False, cancel_futures=True)
        self._png_pool.shutdown(wait=False, cancel_futures=True)


def run(gs_root: Optional[str] = None, host: str = "0.0.0.0", port: int = 8814,
        ssl_keyfile: Optional[str] = None, ssl_certfile: Optional[str] = None,
        max_resident: int = 0, mem_budget_gb: float = 0.0, png_threads: int = 8,
        warm_scenes: Optional[str] = None, log_level: str = "info", timeout_keep_alive: int = 120,
        host_cache: bool = True, cache_slack_gb: float = 1.0, max_vram_gb: float = 0.0,
        idle_release_s: float = 0.0) -> None:
    import uvicorn

    logging.basicConfig(level=getattr(logging, log_level.upper(), logging.INFO),
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    if gs_root is None:
        gs_root = os.environ.get("HABITAT_GS_ROOT") or os.path.join(os.environ.get("VIEWAGENT_ROOT", "."),
                                                                    "data", "gs_scenes")
    handler = SplatHandler(gs_root, max_resident=max_resident, mem_budget_gb=mem_budget_gb,
                           png_threads=png_threads, warm_scenes=_scene_list(warm_scenes), host_cache=host_cache,
                           cache_slack_gb=cache_slack_gb, max_vram_gb=max_vram_gb, idle_release_s=idle_release_s)
    app = build_app(handler)
    LOGGER.info("habitat-gs gsplat service on %s:%s root=%s warm=%d budget=%.1fGB resident<=%s cap=%s idle_release=%s",
                host, port, gs_root, len(handler.warm_scenes), mem_budget_gb, max_resident or "inf",
                f"{max_vram_gb:.1f}GB" if max_vram_gb else "none", f"{idle_release_s:.0f}s" if idle_release_s else "off")
    uvicorn.run(app, host=host, port=int(port), log_level=log_level, ssl_keyfile=ssl_keyfile,
                ssl_certfile=ssl_certfile, timeout_keep_alive=int(timeout_keep_alive))


if __name__ == "__main__":
    import fire

    fire.Fire(run)
