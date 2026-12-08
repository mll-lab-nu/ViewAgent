"""One AI2-THOR controller set up for rendering arbitrary cameras (Z-up world, see ``zup``).

Shared by the corpus generator, the render service and the validation tools, so a stored view
and a live render come from the same setup:

- Unity's CloudRendering build (Vulkan) on an NVIDIA GPU (``backend="vulkan"``, pinned with
  ``gpu_device``) or on the CPU through Mesa lavapipe (``backend="lavapipe"``: the Vulkan
  loader is pointed at lavapipe's ICD only, so no GPU context is ever opened; Unity's
  automatic device pick rejects CPU devices, hence device index 0 is forced);
- one ThirdPartyCamera that every render moves (``UpdateThirdPartyCamera``);
- the agent PARKED 50 m above the scene, looking up: the default agent's body (arm, hand) is
  visible to third-party cameras, and the main camera then renders an empty frustum, which
  halves the per-frame cost.

Environment knobs (read when a controller is created): ``AI2THOR_RENDER_BACKEND``
(vulkan | lavapipe), ``AI2THOR_LVP_ICD`` (lavapipe ICD manifest), ``AI2THOR_LVP_LIBDIR``
(extra LD_LIBRARY_PATH for lavapipe's libraries), ``LP_NUM_THREADS`` (lavapipe rasterizer
threads, default 2), ``AI2THOR_QUALITY`` (default Ultra, ai2thor's default).
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from view_agent.envs.ai2thor._common.zup import build_render_task, unity_point_to_world

PARK = {"x": 0.0, "y": 50.0, "z": 0.0}
_SCENE_RE = re.compile(r"FloorPlan\d+(_physics)?")


def backend_from_env(default: str = "vulkan") -> str:
    b = os.environ.get("AI2THOR_RENDER_BACKEND", default).strip().lower()
    if b not in ("vulkan", "lavapipe"):
        raise ValueError(f"AI2THOR_RENDER_BACKEND must be vulkan or lavapipe, got {b!r}")
    return b


def _prepare_lavapipe() -> None:
    icd = os.environ.get("AI2THOR_LVP_ICD", "")
    if not icd or not os.path.isfile(icd):
        raise FileNotFoundError(f"lavapipe ICD manifest not found: {icd!r} (set AI2THOR_LVP_ICD to the "
                                "lvp_icd.json of a Mesa lavapipe build)")
    os.environ["VK_ICD_FILENAMES"] = icd
    os.environ["VK_DRIVER_FILES"] = icd
    os.environ.setdefault("LP_NUM_THREADS", "2")
    libdir = os.environ.get("AI2THOR_LVP_LIBDIR")
    if libdir and libdir not in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        os.environ["LD_LIBRARY_PATH"] = libdir + (":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else "")
    # ai2thor resolves gpu_device through CUDA_VISIBLE_DEVICES; lavapipe has one device, index 0
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    base = os.path.join(os.path.expanduser("~"), ".ai2thor")
    os.makedirs(base, exist_ok=True)
    mapping = os.path.join(base, "cuda-vulkan-mapping.json")
    if not os.path.exists(mapping):
        with open(mapping, "w") as fh:
            fh.write('{"0": 0}')


def park_agent(controller: Any) -> None:
    ev = controller.step(action="TeleportFull", x=PARK["x"], y=PARK["y"], z=PARK["z"],
                         rotation={"x": 0.0, "y": 0.0, "z": 0.0}, horizon=-30.0, standing=True, forceAction=True)
    if not ev.metadata.get("lastActionSuccess", False):
        raise RuntimeError(f"could not park the agent: {ev.metadata.get('errorMessage')}")


def add_camera(controller: Any, fov: float) -> None:
    ev = controller.step(action="AddThirdPartyCamera", position={"x": 0.0, "y": 1.5, "z": 0.0},
                         rotation={"x": 0.0, "y": 0.0, "z": 0.0}, fieldOfView=float(fov))
    if not ev.metadata.get("lastActionSuccess", False):
        raise RuntimeError(f"AddThirdPartyCamera failed: {ev.metadata.get('errorMessage')}")


class ThorRenderer:
    """A controller on one scene; ``render(c2w, K)`` returns the RGB uint8 frame of that camera."""

    def __init__(self, scene: str, width: int = 256, height: int = 256, fov: float = 90.0,
                 backend: Optional[str] = None, gpu_device: Optional[int] = None,
                 quality: Optional[str] = None, depth: bool = False):
        from ai2thor.controller import Controller
        from ai2thor.platform import CloudRendering

        # ai2thor starts Unity before it checks the scene name and leaves it running on a bad one
        if not _SCENE_RE.fullmatch(str(scene)):
            raise ValueError(f"not an iTHOR FloorPlan scene name: {scene!r}")
        self.backend = backend or backend_from_env()
        self.width, self.height, self.fov = int(width), int(height), float(fov)
        if self.backend == "lavapipe":
            _prepare_lavapipe()
            gpu_device = 0
        if os.environ.get("VK_ICD_FILENAMES"):
            # ai2thor checks ctypes.util.find_library("vulkan"), which misses a loader that is
            # only on LD_LIBRARY_PATH; the loader/ICD are explicit, Unity resolves them itself.
            CloudRendering.validate = classmethod(lambda cls, request: [])
        kw: Dict[str, Any] = dict(platform=CloudRendering, scene=scene, width=self.width, height=self.height,
                                  fieldOfView=self.fov, renderDepthImage=bool(depth),
                                  renderInstanceSegmentation=False, agentMode="default",
                                  quality=quality or os.environ.get("AI2THOR_QUALITY", "Ultra"))
        if gpu_device is not None:
            kw["gpu_device"] = int(gpu_device)
        self.controller = Controller(**kw)
        self.scene = scene
        self._after_scene_load()

    def _after_scene_load(self) -> None:
        c = self.controller
        pts = c.step(action="GetReachablePositions").metadata.get("actionReturn") or []
        self.reachable_unity = [dict(p) for p in pts]
        add_camera(c, self.fov)
        park_agent(c)
        self.last_depth: Optional[np.ndarray] = None
        # the first capture after adding a camera can be stale: render one and discard it
        self._step_camera({"position": {"x": 0.0, "y": 1.5, "z": 0.0}, "rotation": {"x": 0.0, "y": 0.0, "z": 0.0}},
                          self.fov)

    def reset_scene(self, scene: str) -> None:
        if not _SCENE_RE.fullmatch(str(scene)):
            raise ValueError(f"not an iTHOR FloorPlan scene name: {scene!r}")
        if scene != self.scene:
            self.controller.reset(scene=scene)
            self.scene = scene
            self._after_scene_load()

    # ------------------------------------------------------------------ geometry of the scene
    def reachable_world(self) -> np.ndarray:
        """Reachable agent positions in the Z-up world, (N, 3); Z is the agent's centre height."""
        return np.array([unity_point_to_world(p) for p in self.reachable_unity], dtype=np.float64).reshape(-1, 3)

    # ------------------------------------------------------------------ rendering
    def _step_camera(self, pose: Dict[str, Dict[str, float]], fov: float, **extra) -> np.ndarray:
        ev = self.controller.step(action="UpdateThirdPartyCamera", thirdPartyCameraId=0, position=pose["position"],
                                  rotation=pose["rotation"], fieldOfView=float(fov), **extra)
        if not ev.metadata.get("lastActionSuccess", False):
            raise RuntimeError(f"UpdateThirdPartyCamera failed: {ev.metadata.get('errorMessage')}")
        frames = ev.third_party_camera_frames
        if not frames:
            raise RuntimeError("no third-party camera frame")
        depth = getattr(ev, "third_party_depth_frames", None)
        self.last_depth = np.asarray(depth[0]) if depth else None
        return np.ascontiguousarray(np.asarray(frames[0])[..., :3])

    def render_unity_pose(self, pose: Dict[str, Dict[str, float]], fov: Optional[float] = None) -> np.ndarray:
        """Render a Unity ``{"position", "rotation"}`` camera (the render service's task format)."""
        return self._step_camera(pose, self.fov if fov is None else float(fov))

    def render(self, c2w: np.ndarray, K: np.ndarray, width: Optional[int] = None,
               height: Optional[int] = None) -> np.ndarray:
        w, h = int(width or self.width), int(height or self.height)
        if (w, h) != (self.width, self.height):
            raise ValueError(f"controller renders {self.width}x{self.height}; asked for {w}x{h}")
        task = build_render_task(np.asarray(c2w, dtype=np.float64), np.asarray(K, dtype=np.float64), w, h)
        return self._step_camera(task["pose"], task["fov"])

    def render_top_down(self, c2w: np.ndarray, K: np.ndarray) -> np.ndarray:
        """A camera above the room with the ceiling hidden (ai2thor's map-view toggle)."""
        toggled = bool(self.controller.step(action="ToggleMapView").metadata.get("lastActionSuccess", False))
        try:
            img = self.render(c2w, K)
        finally:
            if toggled:
                self.controller.step(action="ToggleMapView")
            park_agent(self.controller)
        return img

    def close(self) -> None:
        try:
            self.controller.stop()
        except Exception:  # noqa: BLE001 - Unity teardown often raises BrokenPipe; harmless
            pass


__all__ = ["ThorRenderer", "backend_from_env", "park_agent", "add_camera", "PARK"]
