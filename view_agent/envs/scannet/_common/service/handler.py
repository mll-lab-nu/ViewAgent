# handler.py - ScanNet Render Handler for HTTP Service
"""
ScanNet-specific handler implementation for HTTP service.
Handles 3D scene rendering using mesh renderers with GPU support.

Concurrency control is delegated to the service layer via UNIFIED_MAX_INFLIGHT env var.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import multiprocessing as mp
import os
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from view_agent.envs._common.service.handler import BaseHandler, HandlerResult
from view_agent.envs.scannet._common.path_utils import resolve_scene_gs_ply, resolve_scene_ply
from view_agent.envs._common.service.multipart import numpy_to_png_bytes

SUPPORTED_BACKENDS = ("habitat", "habitat_gs", "habitat_gs_splat", "gsplat")

LOGGER = logging.getLogger(__name__)
if not LOGGER.handlers:
    LOGGER.setLevel(logging.INFO)

# ---------- Worker-side globals (kept minimal) ----------
_ACTIVE_SCENE_ID: Optional[str] = None
_ACTIVE_RENDERER = None  # MeshRenderer or GaussianSplatRenderer
_RENDERER_LOCK = threading.Lock()
_FORCED_RENDER_SIZE: Optional[Tuple[int, int]] = None
# PHYSICAL gpu index this worker owns. Kept separate from CUDA_VISIBLE_DEVICES because
# habitat's gpu_device_id goes through EGL enumeration, which CUDA masking does not
# touch — after _bind_process_to_gpu(6) CUDA sees one device numbered 0, but habitat
# still needs the real "6" to pick the right EGL device.
_WORKER_GPU_ID: Optional[int] = None


def _bind_process_to_gpu(gpu_id: Optional[int], backend: str = "") -> None:
    """Bind this worker process to a single GPU.

    Habitat resolves its device through EGL enumeration, which CUDA masking does not
    touch, so the physical id is kept in ``_WORKER_GPU_ID`` and handed to the renderer
    as ``gpu_device_id`` (see ``_habitat_device_id``). ``CUDA_VISIBLE_DEVICES`` is set as
    well so anything CUDA-based a worker imports lands on the same card.

    Args:
        gpu_id: GPU device ID to bind to, or None to skip binding
    """
    global _WORKER_GPU_ID
    if gpu_id is None:
        return
    _WORKER_GPU_ID = int(gpu_id)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["EGL_DEVICE_ID"] = str(gpu_id)  # honoured by some EGL loaders
    os.environ.setdefault("MAGNUM_DEVICE", str(gpu_id))  # habitat/Magnum device pick
    # habitat renders through EGL and never touches torch; importing torch here would
    # create a CUDA context per worker (~1GB of VRAM each). The gsplat backend does use
    # torch, and CUDA_VISIBLE_DEVICES above already pins it to this worker's card.


def _habitat_device_id() -> int:
    """GPU index to hand habitat, expressed in the worker's CUDA numbering.

    Habitat resolves gpu_device_id by matching a *CUDA* device against the EGL device
    list, so it must be given a CUDA-visible index, not a physical one. Since
    _bind_process_to_gpu() sets CUDA_VISIBLE_DEVICES to this worker's single GPU, the
    physical device is renumbered to 0 inside the process — passing the physical id
    instead aborts the worker with "unable to find CUDA device N among M EGL devices",
    which shows up as a BrokenProcessPool respawn loop on every GPU except 0.
    """
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not vis:
        return _WORKER_GPU_ID or 0  # unmasked: physical id is correct
    ids = [t.strip() for t in vis.split(",") if t.strip()]
    if _WORKER_GPU_ID is not None and str(_WORKER_GPU_ID) in ids:
        return ids.index(str(_WORKER_GPU_ID))
    return 0


def _normalize_gpu_ids(value: Sequence[int] | str | int | None) -> list[int]:
    """
    Parse GPU IDs from various input formats.

    Args:
        value: GPU IDs as comma-separated string, list of ints, or None

    Returns:
        List of valid GPU IDs (empty list means CPU/soft fallback)
    """
    if value is None:
        return []
    if isinstance(value, int):
        tokens = [str(value)]
    elif isinstance(value, str):
        tokens = [tok.strip() for tok in value.split(",") if tok.strip()]
    else:
        tokens = [str(v).strip() for v in value]
    out: list[int] = []
    for tok in tokens:
        try:
            out.append(int(tok))
        except Exception:
            LOGGER.warning("Ignoring invalid GPU id token: %s", tok)
    return out


def _normalize_forced_size(
    value: Sequence[int] | int | str | None,
) -> Optional[Tuple[int, int]]:
    """
    Parse forced render size from various input formats.

    Args:
        value: Size as 'W,H', 'WxH', int, [w,h], or None

    Returns:
        (width, height) tuple or None to use task-specific sizes

    Raises:
        ValueError: If format is invalid
    """
    if value is None:
        return None
    if isinstance(value, int):
        v = max(1, int(value))
        return (v, v)
    if isinstance(value, str):
        tokens = value.replace("x", ",").replace("X", ",").split(",")
        vals = [int(tok.strip()) for tok in tokens if tok.strip()]
    else:
        vals = [int(x) for x in value]
    if len(vals) != 2:
        raise ValueError("forced_render_size must be exactly two ints (width,height)")
    return (max(1, vals[0]), max(1, vals[1]))


@contextlib.contextmanager
def _gpu_load_slot():
    """Hold one of this GPU's scene-load slots (cross-process ``flock``) while loading.

    Building a Simulator is the GPU-heavy moment (~2 s): EGL context creation, mesh
    upload, shader compilation and habitat's PBR/IBL precompute. A fresh service hit by
    a burst of new scenes used to build 16+ per card at once; on a host with faulty
    H200s (GPUs 4-6) that ended in NVRM Xid 109 (CTX SWITCH TIMEOUT) + Xid 31 (MMU fault)
    with workers hung inside the driver at 100% GPU util. Loads are therefore admitted
    ``RENDER_LOADS_PER_GPU`` (default 1; 0 disables) at a time per physical GPU, across
    every worker process (and any other service on the box using the same lock directory).
    """
    gpu = _WORKER_GPU_ID
    try:
        slots = int(os.environ.get("RENDER_LOADS_PER_GPU", "1"))
    except ValueError:
        slots = 1
    if gpu is None or slots <= 0:
        yield
        return
    import fcntl

    lock_dir = (os.environ.get("RENDER_LOAD_LOCK_DIR") or os.environ.get("XDG_RUNTIME_DIR")
                or "/tmp")
    os.makedirs(lock_dir, exist_ok=True)
    paths = [os.path.join(lock_dir, f"viewagent_render_load_gpu{gpu}.{i}.lock") for i in range(slots)]
    fd = None
    t0 = time.monotonic()
    try:
        for p in paths:  # any free slot
            f = os.open(p, os.O_RDWR | os.O_CREAT, 0o600)
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fd = f
                break
            except OSError:
                os.close(f)
        if fd is None:  # all busy: queue on one of them
            fd = os.open(paths[os.getpid() % slots], os.O_RDWR | os.O_CREAT, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX)
        waited = time.monotonic() - t0
        if waited > 1.0:
            LOGGER.info("[ScanNetRender] waited %.1fs for a load slot on gpu %s", waited, gpu)
        yield
    finally:
        if fd is not None:
            with contextlib.suppress(Exception):
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)


def _default_K(width: int) -> np.ndarray:
    """ScanNet's default perspective K scaled to ``width`` (512 is the corpus size)."""
    from view_agent.envs.scannet._common.pose_utils import default_intrinsics

    K = np.asarray(default_intrinsics(), dtype=np.float64)[:3, :3].copy()
    K[:2] *= float(width) / 512.0
    return K


def _ensure_scene_loaded(
    scene_id: str,
    scene_root: str,
    backend: str,
    size: Optional[Tuple[int, int]] = None,
    intrinsics=None,
):
    """
    Keep one scene cached per process. Replace if scene_id changes.

    Args:
        scene_id: ScanNet scene identifier (e.g., "scene0011_00")
        scene_root: ScanNet mesh root (backend="habitat") or the gs_scenes corpus root
                    (backend="habitat_gs")
        backend: "habitat" or "habitat_gs"
        size: (width, height) of the first render
        intrinsics: K of the first render (habitat builds its first sensor for it);
                    defaults to ScanNet's default perspective K scaled to ``size``

    Returns:
        Renderer instance for the requested scene.

    Raises:
        FileNotFoundError: If the expected PLY file is missing.
    """
    global _ACTIVE_SCENE_ID, _ACTIVE_RENDERER
    with _RENDERER_LOCK:
        if _ACTIVE_SCENE_ID == scene_id and _ACTIVE_RENDERER is not None:
            return _ACTIVE_RENDERER

    # Loading: hold this GPU's load slot (see _gpu_load_slot). The worker runs one task
    # at a time, so nothing can load the scene between the check above and here.
    with _RENDERER_LOCK, _gpu_load_slot():
        # Release previous renderer: habitat frees its Simulator (and the GPU memory)
        # via close(), and an explicit close is required -- the Simulator sits in a
        # reference cycle and would otherwise stay resident until a cyclic gc runs.
        if _ACTIVE_RENDERER is not None and hasattr(_ACTIVE_RENDERER, "close"):
            with contextlib.suppress(Exception):
                _ACTIVE_RENDERER.close()
        _ACTIVE_RENDERER = None
        _ACTIVE_SCENE_ID = None

        # Load new scene
        if backend == "habitat":
            from view_agent.envs.scannet._common.render.habitat_render import HabitatRenderer

            ply_path = resolve_scene_ply(scene_root, scene_id)
            # Build the first sensor for the geometry we are about to render at: the
            # resolution AND the K-derived hfov / fy-corrected height (the 512x512,
            # 90-degree class default made the first real request rebuild the scene).
            # Other geometries later get their own sensor, without a reload.
            w, h = size or (512, 512)
            K0 = intrinsics if intrinsics is not None else _default_K(w)
            appearance = (
                os.environ.get("SCANNET_HABITAT_APPEARANCE", "baked").strip().lower()
            )
            if appearance == "baked":
                appearance_kwargs = {
                    "lighting": False,
                    "output_transfer": "srgb",
                }
            elif appearance == "legacy_lit":
                appearance_kwargs = {
                    "lighting": True,
                    "output_transfer": "none",
                }
            elif appearance == "raw_unlit":
                appearance_kwargs = {
                    "lighting": False,
                    "output_transfer": "none",
                    "color_gain": (1.0, 1.0, 1.0),
                    "perspective_exposure": 1.0,
                }
            else:
                raise ValueError(
                    "SCANNET_HABITAT_APPEARANCE must be one of "
                    "baked, legacy_lit, or raw_unlit"
                )
            renderer = HabitatRenderer(
                ply_path,
                gpu_device_id=_habitat_device_id(),
                width=w,
                height=h,
                camera_intrinsics=K0,
                **appearance_kwargs,
            )
        elif backend == "habitat_gs":
            # Habitat-GS: same simulator, gaussian stage instead of a mesh, and a
            # different corpus layout (<root>/<split>/<scene>/<scene>.gs.ply), so the
            # path comes from the GS scene list rather than resolve_scene_ply.
            # Needs the `habitat-gs` conda env -- that build and habitat-sim 0.3.3
            # cannot live in the same interpreter.
            from view_agent.envs.habitat_gs._common.render import HabitatGSRenderer
            from view_agent.envs.habitat_gs._common.scene_list import scene_navmesh, scene_ply

            w, h = size or (512, 512)
            renderer = HabitatGSRenderer(
                scene_ply(scene_root, scene_id),
                gpu_device_id=_habitat_device_id(),
                width=w,
                height=h,
                navmesh_path=scene_navmesh(scene_root, scene_id),
            )
        elif backend == "gsplat":
            # 3DGS reconstruction of the same ScanNet scene, rasterized with gsplat. Needs
            # torch + gsplat, which cannot share an interpreter with habitat-sim 0.3.3, so
            # this backend runs from the `viewagent-gs` env. Cameras are OpenCV in ScanNet's
            # own frame, as for the mesh backend. Opt-in knobs (see gsplat_render.py):
            # SCANNET_GS_CAMERA_MODEL=habitat draws the intrinsics the way the mesh backend
            # does (default pinhole); SCANNET_GS_BACKGROUND="r,g,b" in [0, 1] (default black).
            from view_agent.envs.scannet._common.render.gsplat_render import GaussianSplatRenderer

            bg = os.environ.get("SCANNET_GS_BACKGROUND", "").strip()
            renderer = GaussianSplatRenderer(
                resolve_scene_gs_ply(scene_root, scene_id),
                camera_model=os.environ.get("SCANNET_GS_CAMERA_MODEL", "pinhole"),
                background=tuple(float(c) for c in bg.split(",")) if bg else None)
        elif backend == "habitat_gs_splat":
            # The Habitat-GS corpus rasterized by gsplat instead of the habitat-gs fork.
            # Same gaussians, and on a matched camera the two agree to corr 0.994, but this
            # path needs no CUDA-GL interop, which the fork's rasterizer silently loses on
            # some hosts (it returns black frames without erroring). Corpus layout is the GS
            # one (<root>/<split>/<scene>/<scene>.gs.ply), so the path comes from the GS
            # scene list; runs from the `viewagent-gs` env.
            from view_agent.envs.scannet._common.render.gsplat_render import GaussianSplatRenderer
            from view_agent.envs.habitat_gs._common.scene_list import scene_ply

            renderer = GaussianSplatRenderer(scene_ply(scene_root, scene_id))
        else:
            raise ValueError(
                f"Unsupported backend={backend!r}; expected one of {SUPPORTED_BACKENDS}"
            )
        _ACTIVE_RENDERER = renderer
        _ACTIVE_SCENE_ID = scene_id
        LOGGER.info("[ScanNetRender] Loaded %s renderer scene_id=%s gpu=%s", backend, scene_id,
                    _WORKER_GPU_ID)
        return renderer


def _render_images_worker(
    scene_id: str,
    tasks: List[Dict[str, Any]],
    scene_root: str,
    backend: str,
    gpu_id: Optional[int] = None,
    forced_render_size: Optional[Tuple[int, int]] = None,
    warm_size: Optional[Tuple[int, int]] = None,
) -> List[bytes]:
    """
    Worker entry point: bind GPU, load scene, render tasks to PNG bytes.

    This function runs in a separate process. It configures GPU binding on first call,
    loads the requested scene (caching it for subsequent calls), and renders all tasks.

    Args:
        scene_id: ScanNet scene identifier
        tasks: List of render task dicts (each with mode, intrinsics, extrinsics, size)
        scene_root: ScanNet mesh root (habitat) or gs_scenes root (habitat_gs)
        backend: "habitat" or "habitat_gs"
        gpu_id: GPU device ID to bind to (None for CPU)
        forced_render_size: Override render size if specified
        warm_size: with no tasks (a warm-up call), the size to build the scene for

    Returns:
        List of rendered PNG bytes (one per task)

    Raises:
        Exception: Various rendering errors (propagated to caller)
    """
    # Configure per-process static state
    global _FORCED_RENDER_SIZE
    if _FORCED_RENDER_SIZE is None and forced_render_size is not None:
        _FORCED_RENDER_SIZE = forced_render_size

    # Bind GPU (idempotent if already set)
    _bind_process_to_gpu(gpu_id, backend)

    # Peek at the first task's size and K so habitat builds its first sensor for exactly
    # that geometry (other geometries get their own sensor later, without a reload).
    first_K = None
    if _FORCED_RENDER_SIZE is not None:
        first_size = _FORCED_RENDER_SIZE
    elif tasks:
        _s = tasks[0].get("size") or [300, 300]
        first_size = (int(_s[0]), int(_s[1]))
    else:
        first_size = tuple(warm_size) if warm_size else (300, 300)
    if tasks and tasks[0].get("intrinsics") is not None:
        with contextlib.suppress(Exception):
            first_K = np.array(tasks[0]["intrinsics"], dtype=float)
    renderer = _ensure_scene_loaded(scene_id, scene_root, backend, first_size, first_K)

    out: List[bytes] = []
    for idx, task in enumerate(tasks):
        # Determine render size
        if _FORCED_RENDER_SIZE is not None:
            w, h = _FORCED_RENDER_SIZE
        else:
            size = task.get("size") or [300, 300]
            w, h = int(size[0]), int(size[1])

        mode = (task.get("mode") or "").lower()

        try:
            if mode == "cam_param":
                K = np.array(task["intrinsics"], dtype=float)
                T = np.array(task["extrinsics"], dtype=float)
                img_array = renderer.render_image_from_cam_param(
                    K, T, width=w, height=h
                )
                img_bytes = numpy_to_png_bytes(img_array.astype(np.uint8))
            else:
                LOGGER.warning(
                    "[ScanNetRender/Worker] Unknown mode '%s' for task #%d; transparent image",
                    mode,
                    idx,
                )
                img_bytes = numpy_to_png_bytes(np.zeros((h, w, 4), dtype=np.uint8))
        except Exception as exc:
            # Propagate to main process
            raise

        out.append(img_bytes)

    return out


def _kill_executor(executor: ProcessPoolExecutor) -> None:
    """Kill a single-worker executor's process and drop the executor without waiting
    (``shutdown(wait=True)`` on a worker hung in the GL driver would block the event
    loop forever). Futures still queued on it fail with BrokenProcessPool."""
    for proc in list(getattr(executor, "_processes", {}).values()):
        with contextlib.suppress(Exception):
            proc.kill()
    with contextlib.suppress(Exception):
        executor.shutdown(wait=False, cancel_futures=True)


def _normalize_scene_list(value: Sequence[str] | str | None) -> List[str]:
    """Scene ids from a file (one per line, '#' comments) or a comma-separated string."""
    if value is None:
        return []
    if isinstance(value, str):
        if os.path.isfile(value):
            with open(value) as fh:
                items = [ln.split("#", 1)[0].strip() for ln in fh]
        else:
            items = [tok.strip() for tok in value.split(",")]
    else:
        items = [str(v).strip() for v in value]
    return [s for s in dict.fromkeys(items) if s]


# ---------- Worker Pool (fixed-size, minimal) ----------
@dataclass
class _WorkerSlot:
    """
    Represents a single worker process with GPU affinity.

    Attributes:
        executor: ProcessPoolExecutor managing this worker
        gpu_id: GPU device ID assigned to this worker (None for CPU)
        current_scene: Scene ID currently loaded in this worker (for sticky dispatch)
        last_used: Timestamp of last use (for LRU eviction)
    """

    executor: ProcessPoolExecutor
    gpu_id: Optional[int]
    current_scene: Optional[str] = None
    last_used: float = 0.0


class _WorkerPool:
    """
    Fixed-size pool with LRU dispatch and simple BrokenProcessPool recovery.

    This pool maintains a fixed number of worker processes, each potentially bound
    to a specific GPU. It implements:
    - Sticky scheduling: requests for the same scene go to the same worker
    - LRU eviction: when all workers are busy with different scenes
    - Crash recovery: automatic respawn of crashed worker processes
    """

    def __init__(
        self,
        max_workers: int = 4,
        scene_root: str = "",
        backend: str = "habitat",
        gpu_ids: Sequence[int] | None = None,
        forced_render_size: Optional[Tuple[int, int]] = None,
        *,
        max_workers_per_scene: int = 1,
        crash_cooldown_s: float = 0.5,
        render_timeout_s: float = 120.0,
    ):
        """
        Initialize worker pool.

        Args:
            max_workers: Number of worker processes to maintain
            scene_root: Data root for the selected backend
            backend: "habitat" or "habitat_gs"
            gpu_ids: List of GPU IDs to distribute across workers (round-robin)
            forced_render_size: Override all render sizes if specified
            max_workers_per_scene: Workers one scene may occupy. A worker is a process
                holding one loaded scene, so at 1 a scene renders strictly serially.
                Raise it when the split has few scenes and the pool has many workers
                (a 29-scene test split on 29 workers renders 4x faster at 4); leave it
                at 1 when scenes outnumber workers, where every extra copy evicts a
                scene that is still wanted.
            crash_cooldown_s: Seconds to wait before respawning crashed worker
            render_timeout_s: Seconds a request may wait for its worker before the
                worker is presumed wedged, killed and respawned (0 disables)
        """
        if backend not in SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unsupported backend={backend!r}; expected one of {SUPPORTED_BACKENDS}"
            )
        self.max_workers = max(1, int(max_workers))
        self.render_timeout_s = float(render_timeout_s or 0.0)
        self.warm_state: Optional[Dict[str, Any]] = None
        self.scene_root = scene_root
        self.backend = backend
        self.gpu_ids: List[Optional[int]] = [int(g) for g in (gpu_ids or [])] or [None]
        self.forced_render_size = forced_render_size
        self.crash_cooldown_s = float(crash_cooldown_s)

        self._ctx = mp.get_context("spawn")
        self.worker_slots: List[_WorkerSlot] = []
        for i in range(self.max_workers):
            gid = self.gpu_ids[i % len(self.gpu_ids)]
            self.worker_slots.append(
                _WorkerSlot(executor=self._create_executor(), gpu_id=gid)
            )

        self.max_workers_per_scene = max(1, int(max_workers_per_scene))
        self.scene_to_workers: Dict[str, List[int]] = {}
        self._rr: Dict[str, int] = {}          # round-robin cursor per scene
        self._metrics: Counter[str] = Counter()

    def _create_executor(self) -> ProcessPoolExecutor:
        """Create a single-worker process executor."""
        return ProcessPoolExecutor(max_workers=1, mp_context=self._ctx)

    def _assign_worker_locked(self, scene_id: str) -> int:
        """
        Assign a worker to handle the given scene (synchronous; see ``_dispatch``).

        Strategy: sticky by scene, up to ``max_workers_per_scene`` workers each
        (rotating between them), then idle workers, then LRU eviction.

        Args:
            scene_id: Scene identifier

        Returns:
            Worker slot index
        """
        held = self.scene_to_workers.setdefault(scene_id, [])

        # Give the scene another worker while it is under its cap and one is free, so a
        # scene can render that many frames at once instead of queueing them all behind
        # a single process.
        if len(held) < self.max_workers_per_scene:
            for idx, slot in enumerate(self.worker_slots):
                if slot.current_scene is None:
                    slot.current_scene = scene_id
                    held.append(idx)
                    return idx

        # Already at the cap (or nothing free): rotate over the workers holding it.
        if held:
            cursor = self._rr.get(scene_id, 0)
            self._rr[scene_id] = (cursor + 1) % len(held)
            return held[cursor % len(held)]

        # Nothing holds it and nothing is idle: take the least recently used worker.
        idx = min(
            range(len(self.worker_slots)), key=lambda i: self.worker_slots[i].last_used
        )
        prev = self.worker_slots[idx].current_scene
        if prev:
            others = self.scene_to_workers.get(prev)
            if others and idx in others:
                others.remove(idx)
                if not others:
                    self.scene_to_workers.pop(prev, None)
                    self._rr.pop(prev, None)
        self.worker_slots[idx].current_scene = scene_id
        held.append(idx)
        return idx

    def _dispatch(self, scene_id: str) -> Tuple[int, ProcessPoolExecutor, Optional[int]]:
        # Synchronous on purpose: the event loop is single-threaded, so assignment
        # cannot interleave with another request as long as nothing here awaits.
        idx = self._assign_worker_locked(scene_id)
        slot = self.worker_slots[idx]
        slot.last_used = time.monotonic()
        return idx, slot.executor, slot.gpu_id

    async def _run(self, executor, scene_id, tasks, gpu_id, warm_size, timeout):
        loop = asyncio.get_running_loop()
        fut = loop.run_in_executor(
            executor,
            _render_images_worker,
            scene_id,
            tasks,
            self.scene_root,
            self.backend,
            gpu_id,
            self.forced_render_size,
            warm_size,
        )
        if timeout and timeout > 0:
            return await asyncio.wait_for(fut, timeout=timeout)
        return await fut

    def _replace_executor(self, idx: int, failed: ProcessPoolExecutor) -> None:
        """Kill a dead/wedged worker and give its slot a fresh one (idempotent: only the
        first caller holding the failed executor replaces it; the scene is unassigned
        and will be reloaded on its next request)."""
        slot = self.worker_slots[idx]
        if slot.executor is not failed:
            return
        if slot.current_scene:
            others = self.scene_to_workers.get(slot.current_scene)
            if others and idx in others:
                others.remove(idx)
                if not others:
                    self.scene_to_workers.pop(slot.current_scene, None)
                    self._rr.pop(slot.current_scene, None)
        slot.current_scene = None
        _kill_executor(failed)
        slot.executor = self._create_executor()

    async def render(
        self,
        scene_id: str,
        tasks: List[Dict[str, Any]],
        *,
        warm_size: Optional[Tuple[int, int]] = None,
        timeout: Optional[float] = None,
    ) -> List[bytes]:
        """
        Submit render tasks to worker pool.

        Args:
            scene_id: Scene identifier
            tasks: List of render task dictionaries
            warm_size: size to build the scene for when ``tasks`` is empty (warm-up)
            timeout: seconds before the worker is presumed wedged and killed
                (default ``render_timeout_s``; includes time queued behind other
                requests for the same worker)

        Returns:
            List of rendered PNG bytes

        Raises:
            BrokenProcessPool: If worker crashes twice consecutively
            TimeoutError: If the worker did not answer within ``timeout``
            Various rendering errors propagated from worker
        """
        timeout = self.render_timeout_s if timeout is None else timeout
        idx, executor, gpu_id = self._dispatch(scene_id)
        try:
            self._metrics["submit"] += 1
            return await self._run(executor, scene_id, tasks, gpu_id, warm_size, timeout)
        except asyncio.TimeoutError:
            self._on_timeout(idx, executor, gpu_id, scene_id, timeout)
            raise TimeoutError(f"render of {scene_id} timed out after {timeout:.0f}s") from None
        except BrokenProcessPool:
            # Respawn -> cool down -> retry once
            self._metrics["broken_pool"] += 1
            LOGGER.error(
                "[ScanNetRender] BrokenProcessPool on slot=%d gpu=%s scene=%s; respawning after %.2fs",
                idx, gpu_id, scene_id, self.crash_cooldown_s,
            )
            self._replace_executor(idx, executor)
            await asyncio.sleep(self.crash_cooldown_s)
            idx, executor, gpu_id = self._dispatch(scene_id)
            try:
                self._metrics["broken_pool_retry"] += 1
                return await self._run(executor, scene_id, tasks, gpu_id, warm_size, timeout)
            except asyncio.TimeoutError:
                self._on_timeout(idx, executor, gpu_id, scene_id, timeout)
                raise TimeoutError(f"render of {scene_id} timed out after {timeout:.0f}s") from None
            except BrokenProcessPool:
                self._metrics["broken_pool_repeated"] += 1
                LOGGER.error(
                    "[ScanNetRender] repeated BrokenProcessPool on slot=%d gpu=%s scene=%s; giving up",
                    idx, gpu_id, scene_id,
                )
                self._replace_executor(idx, executor)
                raise

    def _on_timeout(self, idx, executor, gpu_id, scene_id, timeout) -> None:
        # A worker that does not answer is almost always hung inside the GL driver
        # (e.g. after an NVRM Xid); left alone it holds its scene, and every later
        # request for that scene, forever. Kill it; the scene reloads on demand.
        self._metrics["timeout"] += 1
        LOGGER.error(
            "[ScanNetRender] no answer from slot=%d gpu=%s scene=%s within %.0fs; killing the worker",
            idx, gpu_id, scene_id, timeout,
        )
        self._replace_executor(idx, executor)

    async def warm(
        self,
        scene_ids: Sequence[str],
        warm_size: Optional[Tuple[int, int]] = None,
        concurrency: Optional[int] = None,
    ) -> None:
        """
        Load the given scenes into workers (one worker each) before traffic needs them.

        Up to ``concurrency`` (default 2 per GPU) loads are dispatched at once; the
        per-GPU load slot (``_gpu_load_slot``) still serialises the GPU-heavy part on
        each card. Progress is in ``self.warm_state`` (served by /health).

        Args:
            scene_ids: List of scene identifiers to preload
            warm_size: render size the scenes are built for (e.g. (256, 256))
            concurrency: loads in flight
        """
        ids = [s for s in dict.fromkeys(scene_ids) if s]
        conc = max(1, int(concurrency or 2 * len(self.gpu_ids)))
        sem = asyncio.Semaphore(conc)  # created here, i.e. inside the serving loop
        t0 = time.monotonic()
        self.warm_state = {"total": len(ids), "done": 0, "failed": 0, "seconds": None}

        async def one(scene_id: str) -> None:
            async with sem:
                try:
                    await self.render(scene_id, [], warm_size=warm_size,
                                      timeout=max(600.0, self.render_timeout_s))
                except Exception as exc:
                    LOGGER.warning("[ScanNetRender] warm failed scene=%s err=%r", scene_id, exc)
                    self._metrics["warm_fail"] += 1
                    self.warm_state["failed"] += 1
                finally:
                    self.warm_state["done"] += 1
                    n = self.warm_state["done"]
                    if n % 32 == 0 or n == len(ids):
                        LOGGER.info("[ScanNetRender] warm-up %d/%d scenes (%.0fs)", n, len(ids),
                                    time.monotonic() - t0)

        await asyncio.gather(*(one(s) for s in ids))
        self.warm_state["seconds"] = round(time.monotonic() - t0, 1)
        LOGGER.info(
            "[ScanNetRender] warm-up done: %d scenes in %.0fs (%d failed)",
            len(ids), time.monotonic() - t0, self.warm_state["failed"],
        )

    async def aclose(self) -> None:
        """Shut down all workers without hanging on a wedged one."""
        procs = []
        for slot in self.worker_slots:
            slot.current_scene = None
            procs.extend(getattr(slot.executor, "_processes", {}).values())
            with contextlib.suppress(Exception):
                slot.executor.shutdown(wait=False, cancel_futures=True)
        deadline = time.monotonic() + 10.0
        for p in procs:
            with contextlib.suppress(Exception):
                p.join(timeout=max(0.0, deadline - time.monotonic()))
                if p.is_alive():
                    p.kill()

    def status(self) -> Dict[str, Any]:
        """Resident scenes per GPU and warm-up progress (for /health)."""
        per_gpu = Counter(str(s.gpu_id) for s in self.worker_slots if s.current_scene)
        return {
            "workers": len(self.worker_slots),
            "resident_scenes": len(self.scene_to_workers),
            "resident_per_gpu": dict(sorted(per_gpu.items())),
            "warm": dict(self.warm_state) if self.warm_state else None,
        }

    def metrics(self) -> Dict[str, int]:
        """Return current metrics counters."""
        return dict(self._metrics)


# ---------- Public handler ----------
class ScanNetRenderHandler(BaseHandler):
    """
    ScanNet render handler for HTTP service framework.

    This handler manages a pool of worker processes for rendering ScanNet scenes.
    Each worker can be bound to a specific GPU and caches one scene at a time.

    Concurrency control: Handled at service level via UNIFIED_MAX_INFLIGHT env var.
    This handler focuses purely on rendering logic and resource management.

    Input meta format:
      {
        "scene_id": "scene0011_00",
        "tasks": [
          {
            "mode": "cam_param",
            "intrinsics": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
            "extrinsics": [[...4x4 matrix...]],
            "size": [width, height]
          },
          ...
        ]
      }

    Output:
      - meta: {"scene_id": "...", "count": N}
      - encoded_images: List[bytes] (PNG frames)
    """

    def __init__(
        self,
        max_workers: int = 4,
        scannet_root: str = "",
        gs_root: str = "",
        backend: str = "habitat",
        log_level: int = logging.INFO,
        gpu_ids: Sequence[int] | str | None = None,
        forced_render_size: Sequence[int] | int | str | None = None,
        *,
        crash_cooldown_s: float = 0.5,
        max_workers_per_scene: int = 1,
        render_timeout_s: float = 120.0,
        warm_scenes: Sequence[str] | str | None = None,
        warm_size: Sequence[int] | int | str | None = None,
        **kwargs: Any,
    ):
        """
        Initialize ScanNet render handler.

        Args:
            max_workers: Number of worker processes
            scannet_root: ScanNet mesh root (habitat) or gs_scenes root (habitat_gs)
            gs_root: unused, kept for signature compatibility
            backend: "habitat" or "habitat_gs"
            log_level: Logging level (default: INFO)
            gpu_ids: GPU IDs to use (comma-separated string or list)
            forced_render_size: Force all renders to this size (e.g., "512,512" or 512)
            crash_cooldown_s: Seconds to wait before respawning crashed worker
            max_workers_per_scene: Workers one scene may occupy (see _WorkerPool)
            render_timeout_s: Seconds before a silent worker is killed and respawned
            warm_scenes: scenes to load at startup, in the background (a file with one
                scene id per line, or a comma-separated list / sequence)
            warm_size: render size to build warmed scenes for (e.g. 256 or "256,256")
        """
        LOGGER.setLevel(log_level)
        if backend not in SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unsupported backend={backend!r}; expected one of {SUPPORTED_BACKENDS}"
            )
        normalized_gpu_ids = _normalize_gpu_ids(gpu_ids)
        normalized_size = _normalize_forced_size(forced_render_size)
        scene_root = scannet_root

        self.backend = backend
        self.scene_root = scene_root
        self.pool = _WorkerPool(
            max_workers=max_workers,
            scene_root=scene_root,
            backend=backend,
            gpu_ids=normalized_gpu_ids,
            forced_render_size=normalized_size,
            crash_cooldown_s=crash_cooldown_s,
            max_workers_per_scene=max_workers_per_scene,
            render_timeout_s=render_timeout_s,
        )
        self.warm_scenes = _normalize_scene_list(warm_scenes)
        self.warm_size = _normalize_forced_size(warm_size)
        self._warm_task: Optional[asyncio.Task] = None

        self._metrics: Counter[str] = Counter()

    async def astart(self) -> None:
        """Called once the serving loop runs: start the background warm-up."""
        if self.warm_scenes and self._warm_task is None:
            LOGGER.info("[ScanNetRender] warming %d scenes at size %s", len(self.warm_scenes),
                        self.warm_size)
            self._warm_task = asyncio.get_running_loop().create_task(
                self.pool.warm(self.warm_scenes, warm_size=self.warm_size)
            )

    def health(self) -> Dict[str, Any]:
        """Extra fields for GET /health."""
        out = self.pool.status()
        out["metrics"] = self.metrics_snapshot()
        return out

    async def handle(
        self, meta: Dict[str, Any], images: List[Image.Image]
    ) -> HandlerResult:
        """
        Handle render request.

        Args:
            meta: Dict containing "scene_id" and "tasks"
            images: Not used for ScanNet rendering (input images ignored)

        Returns:
            HandlerResult with rendered images and metadata
        """
        scene_id: str = meta.get("scene_id") or ""
        tasks: List[Dict[str, Any]] = meta.get("tasks") or []

        if not scene_id:
            LOGGER.error("[ScanNetRender] Missing scene_id in request")
            return HandlerResult(meta={"error": "Missing scene_id"}, images=[])

        if not isinstance(tasks, list):
            LOGGER.error("[ScanNetRender] Invalid tasks format")
            return HandlerResult(meta={"error": "Invalid tasks format"}, images=[])

        LOGGER.info("[ScanNetRender] scene_id=%s tasks=%d", scene_id, len(tasks))

        try:
            rendered_images = await self.pool.render(scene_id, tasks)
            self._metrics["success"] += 1
            self._metrics["images_returned"] += len(rendered_images)

            return HandlerResult(
                meta={"scene_id": scene_id, "count": len(rendered_images)},
                encoded_images=rendered_images,
                image_format="PNG",
                image_mime="image/png",
            )
        except FileNotFoundError as exc:
            self._metrics["not_found"] += 1
            LOGGER.error("[ScanNetRender] Scene not found: %s", exc)
            return HandlerResult(meta={"error": f"Scene not found: {exc}"}, images=[])
        except TimeoutError as exc:
            self._metrics["timeout"] += 1
            return HandlerResult(meta={"error": f"Render timed out: {exc}"}, images=[])
        except Exception as exc:
            tb = traceback.format_exc()
            LOGGER.error("[ScanNetRender] Internal error: %s\n%s", exc, tb)
            self._metrics["internal_error"] += 1
            return HandlerResult(meta={"error": "Internal rendering error"}, images=[])

    async def aclose(self) -> None:
        """Cleanup: shutdown worker pool."""
        await self.pool.aclose()

    async def warm_cache(self, scene_ids: Sequence[str]) -> None:
        """
        Preload scenes into workers (optional warmup).

        Args:
            scene_ids: List of scene identifiers to preload
        """
        await self.pool.warm(scene_ids)

    def metrics_snapshot(self) -> Dict[str, int]:
        """
        Get current metrics snapshot.

        Returns:
            Dictionary with handler and pool metrics
        """
        merged = dict(self._metrics)
        try:
            merged.update({f"pool_{k}": v for k, v in self.pool.metrics().items()})
        except Exception:
            pass
        return merged
