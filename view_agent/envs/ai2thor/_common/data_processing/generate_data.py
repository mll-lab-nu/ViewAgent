"""AI2-THOR scenes for the shared view-pair generator.

    python -m view_agent.envs._common.data_processing.generate_view_pairs --corpus ai2thor \
        --src_root data/viewagent15k_ai2thor_old \
        --out_root data/viewagent15k_ai2thor --gpus 0,1,2,3 --workers 16

This module is the corpus half of that generator (see ``_common/data_processing/
view_pairs.py`` for the construction): a CloudRendering controller per scene, walks along
shortest paths on the reachable grid, the camera controller the IVP env drives, pose and
image gates. It also keeps ``_render_topdown_mapview``, which the top-down regeneration
tools use.

Cameras sit ``EYE_OFFSET_M`` above the agent's reachable-position height, as in the earlier
corpus, and pitch is limited to +/-``PITCH_LIMIT_DEG`` (written into every row, which the
env adopts).
"""
from __future__ import annotations

import json
import os
import math
import random
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from view_agent.envs._common.data_processing.view_pairs import Frame, WalkConfig, informativeness, simulate_walk
from view_agent.envs.ai2thor._common.manipulator import ViewManipulator
from view_agent.envs.ai2thor._common.pose_utils import intrinsics_from_fov

WORLD_UP_AXIS = "Y"
EYE_OFFSET_M = 0.8
PITCH_LIMIT_DEG = 60.0
STEP_ROTATION_DEG = 30.0
GRID_M = 0.25
WIDTH = HEIGHT = 512
FOV_DEG = 90.0
# Pose gates: the camera must stay over the reachable floor and between floor and ceiling.
INSIDE_ROOM_M = 0.4
CAMERA_Y_RANGE = (0.5, 2.5)
# Image gates: a blank wall / floor / ceiling is one colour, or (smoothly shaded) has almost
# no edges. The edge and std floors sit near the 5th percentile of the earlier AI2-THOR
# corpus (0.041 / 17.5) and below ScanNet's (0.062 / 21.8); see view_pairs.informativeness.
MAX_DOMINANT_PIXEL_FRAC = 0.8
MIN_EDGE_DENSITY = 0.04
MIN_GREY_STD = 15.0


# =============================================================================
# Controller helpers
# =============================================================================
def _dominant_pixel_fraction(img: np.ndarray, bits: int = 3) -> float:
    """Fraction of pixels sharing the most common colour after dropping ``bits`` low bits."""
    a = np.asarray(img)
    if a.ndim == 3:
        q = (a[..., :3].astype(np.uint16) >> bits)
        key = (q[..., 0].astype(np.int32) << 12) | (q[..., 1].astype(np.int32) << 6) | q[..., 2].astype(np.int32)
    else:
        key = (a.astype(np.uint16) >> bits).astype(np.int32)
    key = key.reshape(-1)
    if key.size == 0:
        return 1.0
    return float(np.bincount(key).max()) / float(key.size)


def _render_topdown_mapview(controller) -> Tuple[np.ndarray, Dict]:
    """Top-down via AI2-THOR's canonical orthographic map camera, ceiling hidden.

    GetMapViewCameraProperties only supplies the camera; ToggleMapView hides the ceiling
    (without it some scenes, notably FloorPlan23, render the roof). The ceiling is restored
    right after capture.
    """
    toggle = controller.step(action="ToggleMapView")
    ceiling_hidden = bool(toggle.metadata.get("lastActionSuccess", False))
    try:
        props = controller.step(action="GetMapViewCameraProperties").metadata.get("actionReturn") or {}
        pos = dict(props.get("position", {"x": 0.0, "y": 2.5, "z": 0.0}))
        rot = dict(props.get("rotation", {"x": 90.0, "y": 0.0, "z": 0.0}))
        controller.step(
            action="AddThirdPartyCamera", position=pos, rotation=rot,
            fieldOfView=float(props.get("fieldOfView", 90.0)),
            orthographic=bool(props.get("orthographic", True)),
            orthographicSize=float(props.get("orthographicSize", 3.0)),
        )
        frames = controller.last_event.third_party_camera_frames
        if not frames:
            raise RuntimeError("Top-down third-party camera frame not available")
        rgb = np.asarray(frames[-1])
        if rgb.ndim == 3 and rgb.shape[2] == 4:
            rgb = rgb[..., :3]
    finally:
        if ceiling_hidden:
            controller.step(action="ToggleMapView")
    return rgb, {"position": pos, "rotation": rot}


def _ensure_third_party_camera(controller, fov: float) -> None:
    controller.step(action="AddThirdPartyCamera", position={"x": 0.0, "y": 0.0, "z": 0.0},
                    rotation={"x": 0.0, "y": 0.0, "z": 0.0}, fieldOfView=float(fov))


def _render_at(controller, pose: Dict, fov: float) -> np.ndarray:
    controller.step(action="UpdateThirdPartyCamera", thirdPartyCameraId=0,
                    position=pose["position"], rotation=pose["rotation"], fieldOfView=float(fov))
    frames = controller.last_event.third_party_camera_frames
    if not frames:
        raise RuntimeError("No third_party_camera_frames available")
    return np.asarray(frames[0])[..., :3]


# =============================================================================
# Walkable grid
# =============================================================================
def _grid_path(cells: set, start: Tuple[int, int], goal: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
    """Shortest 8-connected path on the reachable grid; diagonals may not cut corners."""
    prev: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        if cur == goal:
            path = [cur]
            while prev[path[-1]] is not None:
                path.append(prev[path[-1]])
            return path[::-1]
        x, z = cur
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == dz == 0:
                    continue
                nxt = (x + dx, z + dz)
                if nxt in prev or nxt not in cells:
                    continue
                if dx and dz and ((x + dx, z) not in cells or (x, z + dz) not in cells):
                    continue
                prev[nxt] = cur
                queue.append(nxt)
    return None


def _simplify(points: List[np.ndarray]) -> List[np.ndarray]:
    """Drop interior points of straight runs so corners are the only polyline vertices."""
    if len(points) < 3:
        return points
    out = [points[0]]
    for a, b, c in zip(points[:-2], points[1:-1], points[2:]):
        u, v = b - a, c - b
        if abs(u[0] * v[2] - u[2] * v[0]) > 1e-9 or np.dot(u, v) < 0:
            out.append(b)
    out.append(points[-1])
    return out


# =============================================================================
# Scene handle
# =============================================================================
def _load_procthor_house(scene_id: str) -> Dict:
    """The house description for a ProcTHOR scene.

    Prefers a dumped JSON under ``$VIEWAGENT_ROOT/data/_procthor_houses``. Falling back to
    `prior` is only for convenience: it is git-backed, so every worker that calls it needs
    git credentials, and without them the generator dies in the options stage.
    """
    root = os.environ.get("VIEWAGENT_ROOT", ".")
    cached = os.path.join(root, "data", "_procthor_houses", f"{scene_id}.json")
    if os.path.exists(cached):
        with open(cached) as fh:
            return json.load(fh)
    import prior
    _, split, idx = scene_id.split("_", 2)
    return prior.load_dataset("procthor-10k")[split][int(idx)]


class ThorScene:
    """Everything the generator needs from one AI2-THOR FloorPlan."""

    def __init__(self, scene_id: str, info: Dict, gpu: int):
        from ai2thor.controller import Controller
        from ai2thor.platform import CloudRendering

        self.scene_id = scene_id
        self.step_t = float(info.get("step_translation_m", 0.5))
        self.step_r = STEP_ROTATION_DEG
        self.pitch_limit = PITCH_LIMIT_DEG
        self.K = intrinsics_from_fov(WIDTH, HEIGHT, FOV_DEG).tolist()
        # A ProcTHOR scene is a house description rather than a built-in FloorPlan name:
        # `procthor_<split>_<index>` indexes ProcTHOR-10K, which ai2thor takes as `scene=<dict>`.
        # Those houses are multi-room and 15-20 m across, where the FloorPlans are single rooms.
        scene: Any = scene_id
        if scene_id.startswith("procthor_"):
            scene = _load_procthor_house(scene_id)
        self.controller = Controller(
            platform=CloudRendering, agentMode="default", scene=scene, width=WIDTH, height=HEIGHT,
            fieldOfView=FOV_DEG, renderDepthImage=False, renderInstanceSegmentation=False, gpu_device=gpu,
        )
        _ensure_third_party_camera(self.controller, FOV_DEG)
        # The first capture after adding a camera can be stale; render and discard one.
        _render_at(self.controller, {"position": {"x": 0.0, "y": 1.0, "z": 0.0},
                                     "rotation": {"x": 0.0, "y": 0.0, "z": 0.0}}, FOV_DEG)
        pts = self.controller.step(action="GetReachablePositions").metadata["actionReturn"] or []
        if not pts:
            raise RuntimeError(f"{scene_id}: no reachable positions")
        self.reachable = np.array([[p["x"], p["y"], p["z"]] for p in pts], dtype=np.float64)
        self.reachable_xz = self.reachable[:, [0, 2]]
        self.floor_y = float(np.median(self.reachable[:, 1]))
        self.cells = {(int(round(x / GRID_M)), int(round(z / GRID_M))) for x, _, z in self.reachable}

    # ---------------------------------------------------------------- walks
    def walks(self, rng: random.Random, cfg: WalkConfig, n_walks: int, goals_per_walk: int) -> List[List[Frame]]:
        cells = sorted(self.cells)
        out: List[List[Frame]] = []
        for _ in range(n_walks):
            cur = rng.choice(cells)
            route = [cur]
            for _ in range(goals_per_walk):
                path = _grid_path(self.cells, cur, rng.choice(cells))
                if path is None or len(path) < 2:
                    continue
                route += path[1:]
                cur = path[-1]
            points = [np.array([x * GRID_M, self.floor_y, z * GRID_M]) for x, z in route]
            out.append(simulate_walk(_simplify(points), EYE_OFFSET_M, rng, cfg,
                                     speed_scale=self.step_t / 0.5, up_axis=1))
        return out

    # ---------------------------------------------------------------- cameras
    @staticmethod
    def _thor_pose(frame: Frame) -> Dict:
        # ViewManipulator: +yaw turns right and forward is (sin yaw, cos yaw) in (x, z), which is
        # Frame's heading convention; Unity's rotation.x is -pitch.
        p = frame.position
        pitch = float(np.clip(frame.pitch_deg, -PITCH_LIMIT_DEG, PITCH_LIMIT_DEG))
        return {"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
                "rotation": {"x": -pitch, "y": float(frame.heading_deg), "z": 0.0}}

    def _vm(self, init_pose=None, discrete: bool = True) -> ViewManipulator:
        return ViewManipulator(init_pose=init_pose, step_translation=self.step_t,
                               step_rotation_deg=self.step_r, pitch_limit_deg=self.pitch_limit,
                               roll_enabled=False, is_discrete=discrete, is_snap_every_step=discrete)

    def c2w_of_frame(self, frame: Frame) -> np.ndarray:
        return self._vm(self._thor_pose(frame), discrete=False).get_pose(mode="c2w")

    def vm_from_frame(self, frame: Frame) -> ViewManipulator:
        return self._vm(self._thor_pose(frame))

    def vm_from_c2w(self, c2w: np.ndarray) -> ViewManipulator:
        vm = self._vm()
        vm.reset(np.asarray(c2w, dtype=np.float64))
        return vm

    # ---------------------------------------------------------------- gates
    def pose_ok(self, vm: ViewManipulator) -> bool:
        x, y, z = vm.pos
        if not (CAMERA_Y_RANGE[0] <= y <= CAMERA_Y_RANGE[1]):
            return False
        return float(np.min(np.hypot(self.reachable_xz[:, 0] - x, self.reachable_xz[:, 1] - z))) <= INSIDE_ROOM_M

    def render(self, vm: ViewManipulator) -> np.ndarray:
        return _render_at(self.controller, vm.get_pose_thor(), FOV_DEG)

    def image_ok(self, img: np.ndarray) -> bool:
        edge, std = informativeness(img)
        return (edge >= MIN_EDGE_DENSITY and std >= MIN_GREY_STD
                and _dominant_pixel_fraction(img) <= MAX_DOMINANT_PIXEL_FRAC)

    def ivp_gt_extra(self, vm: ViewManipulator) -> Dict:
        return {"unity_pose": vm.get_pose_thor()}

    def close(self) -> None:
        try:
            self.controller.stop()
        except Exception:
            pass  # Unity teardown often BrokenPipes; harmless


def open_scene(scene_id: str, info: Dict, gpu: int) -> ThorScene:
    return ThorScene(scene_id, info, gpu)
