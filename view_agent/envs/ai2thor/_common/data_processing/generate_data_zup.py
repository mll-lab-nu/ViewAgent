"""AI2-THOR scenes for the shared view-pair generator, in the right-handed Z-up world (``zup``).

    python -m view_agent.envs._common.data_processing.generate_view_pairs --corpus ai2thor_zup \
        --profile paper_ai2thor --scene_split <split.json> --out_root <dir> --workers 16

The corpus half of ``generate_view_pairs`` for this repository's AI2-THOR corpus (``paper_ai2thor``
profile: the paper's App. A.3 recipe, as ScanNet's ``paper``). Differences from the
older ``generate_data`` (Y-up) adapter:

- every camera is an OpenCV c2w in the Z-up world, driven by the ScanNet camera controller, so
  the actions, snapping, pose readout and success test are ScanNet's (the default action space);
- renders go through :class:`thor_backend.ThorRenderer` (agent parked out of view, Vulkan on a
  GPU or lavapipe on the CPU), the same setup the render service uses;
- the top-down reference is a perspective camera straight above the room with the ceiling
  hidden, at the square intrinsics of the ScanNet corpus's top-down (fx = fy = 231.15 px at 256 px),
  high enough that the reachable area plus ``TOP_DOWN_MARGIN_M`` fits.

Walks follow shortest paths on the reachable grid (iTHOR has no capture videos) with the
camera ``EYE_OFFSET_M`` above the agent's reachable-position height, as in the earlier corpus.
"""
from __future__ import annotations

import math
import os
import random
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from view_agent.envs._common.data_processing.view_pairs import Frame, WalkConfig, informativeness, simulate_walk
from view_agent.envs.ai2thor._common.zup import intrinsics_for_fov, unity_pose_from_c2w
from view_agent.envs.scannet._common.manipulator import ViewManipulator

WORLD_UP_AXIS = "Z"
RENDERER = "ai2thor-5.0.0 CloudRendering (Unity 2020.3, Vulkan)"
EYE_OFFSET_M = 0.8
PITCH_LIMIT_DEG = 60.0
STEP_ROTATION_DEG = 30.0
GRID_M = 0.25
WIDTH = HEIGHT = 256
FOV_DEG = 90.0
#: Top-down intrinsics of the ScanNet corpus: fx = fy = 231.148 px at 256 px (fov 57.94 deg).
TOP_DOWN_FOV_DEG = 2.0 * math.degrees(math.atan(128.0 / 231.14824459876542))
TOP_DOWN_MARGIN_M = 1.0
QUALITY = "Ultra"
# Pose gates: the camera stays over the reachable floor and between floor and ceiling.
INSIDE_ROOM_M = 0.4
CAMERA_Z_RANGE = (0.5, 2.5)
# Image gates: the paper's pixel-std filter, and the earlier AI2-THOR corpus's blank-surface
# gates (a wall / floor / ceiling filling the view: one dominant colour, or almost no edges).
MIN_IMAGE_STD: Optional[float] = 10.0
MAX_DOMINANT_PIXEL_FRAC: Optional[float] = 0.8
MIN_EDGE_DENSITY: Optional[float] = 0.04
MAX_VOID_FRAC: Optional[float] = None          # rooms are closed; no depth pass


def _dominant_pixel_fraction(img: np.ndarray, bits: int = 3) -> float:
    a = (np.asarray(img)[..., :3] >> (8 - bits)).astype(np.int32)
    keys = (a[..., 0] << (2 * bits)) | (a[..., 1] << bits) | a[..., 2]
    return float(np.bincount(keys.ravel()).max()) / keys.size


def _pixel_std(img: np.ndarray) -> float:
    return float(np.asarray(img)[..., :3].astype(np.float32).std())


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
        x, y = cur
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == dy == 0:
                    continue
                nxt = (x + dx, y + dy)
                if nxt in prev or nxt not in cells:
                    continue
                if dx and dy and ((x + dx, y) not in cells or (x, y + dy) not in cells):
                    continue
                prev[nxt] = cur
                queue.append(nxt)
    return None


def _simplify(points: List[np.ndarray]) -> List[np.ndarray]:
    """Keep only the corners of a grid polyline."""
    if len(points) < 3:
        return points
    out = [points[0]]
    for a, b, c in zip(points[:-2], points[1:-1], points[2:]):
        u, v = b - a, c - b
        if abs(u[0] * v[1] - u[1] * v[0]) > 1e-9 or np.dot(u[:2], v[:2]) < 0:
            out.append(b)
    out.append(points[-1])
    return out


class ThorZupScene:
    """One iTHOR FloorPlan for the generator (and the validator): walks, gates, renders."""

    def __init__(self, scene_id: str, info: Dict, gpu: int):
        from view_agent.envs.ai2thor._common.thor_backend import ThorRenderer, backend_from_env

        self.scene_id = scene_id
        self.info = info
        self.step_t = float(info.get("step_translation_m", 0.5))
        self.step_r = STEP_ROTATION_DEG
        self.pitch_limit = PITCH_LIMIT_DEG
        self.width, self.height = int(WIDTH), int(HEIGHT)
        self._K = intrinsics_for_fov(self.width, FOV_DEG)
        self.K = self._K.tolist()
        backend = backend_from_env("lavapipe")
        self.renderer = ThorRenderer(scene_id, self.width, self.height, FOV_DEG, backend=backend,
                                     gpu_device=gpu if backend == "vulkan" else None, quality=QUALITY)
        reach = self.renderer.reachable_world()
        if len(reach) < 4:
            raise RuntimeError(f"{scene_id}: only {len(reach)} reachable positions")
        self.reachable = reach
        self.floor_z = float(np.median(reach[:, 2]))          # the agent's centre height on the floor
        self.cells = {(int(round(x / GRID_M)), int(round(y / GRID_M))) for x, y, _ in reach}
        self.last_void_frac: Optional[float] = None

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
            points = [np.array([x * GRID_M, y * GRID_M, self.floor_z]) for x, y in route]
            frames = simulate_walk(_simplify(points), EYE_OFFSET_M, rng, cfg,
                                   speed_scale=self.step_t / 0.5, up_axis=2)
            if frames:
                out.append(frames)
        return out

    # ---------------------------------------------------------------- cameras
    @staticmethod
    def _pose6(frame: Frame) -> np.ndarray:
        # ScanNet's convention: rx = -90 + pitch, rz = -heading (Frame heading 0 faces +Y, 90 faces +X)
        pitch = float(np.clip(frame.pitch_deg, -PITCH_LIMIT_DEG, PITCH_LIMIT_DEG))
        return np.array([frame.position[0], frame.position[1], frame.position[2],
                         -90.0 + pitch, 0.0, -float(frame.heading_deg)], dtype=np.float64)

    def _vm(self, frame: Optional[Frame] = None, discrete: bool = True) -> ViewManipulator:
        vm = ViewManipulator(step_translation=self.step_t, step_rotation_deg=self.step_r,
                             world_up_axis=WORLD_UP_AXIS, is_discrete=discrete,
                             is_snap_every_step=discrete, image_y_down=True)
        if frame is not None:
            vm.set_se3(self._pose6(frame), degrees=True)
        return vm

    def c2w_of_frame(self, frame: Frame) -> np.ndarray:
        return self._vm(frame, discrete=False).get_pose(mode="c2w")

    def vm_from_frame(self, frame: Frame) -> ViewManipulator:
        return self._vm(frame)

    def vm_from_c2w(self, c2w: np.ndarray) -> ViewManipulator:
        vm = self._vm()
        vm.reset(np.asarray(c2w, dtype=np.float64))
        return vm

    # ---------------------------------------------------------------- gates
    def pose_ok(self, vm: ViewManipulator) -> bool:
        p = np.asarray(vm.get_pose(mode="c2w"))[:3, 3]
        if not (CAMERA_Z_RANGE[0] <= p[2] <= CAMERA_Z_RANGE[1]):
            return False
        d = np.hypot(self.reachable[:, 0] - p[0], self.reachable[:, 1] - p[1])
        return float(d.min()) <= INSIDE_ROOM_M

    def render(self, vm: ViewManipulator) -> np.ndarray:
        return self.render_c2w(vm.get_pose(mode="c2w"))

    def render_c2w(self, c2w: np.ndarray, K: Optional[np.ndarray] = None) -> np.ndarray:
        return self.renderer.render(np.asarray(c2w, dtype=np.float64), self._K if K is None else K)

    def top_down_camera(self) -> Tuple[np.ndarray, np.ndarray]:
        """(c2w, K): straight down over the reachable area's centre, image up = world +Y."""
        lo = self.reachable[:, :2].min(0) - TOP_DOWN_MARGIN_M
        hi = self.reachable[:, :2].max(0) + TOP_DOWN_MARGIN_M
        centre, extent = (lo + hi) / 2.0, float((hi - lo).max())
        floor = self.floor_z - 0.9          # the agent's centre sits ~0.9 m above the floor
        z = floor + 0.5 * extent / math.tan(math.radians(TOP_DOWN_FOV_DEG) / 2.0)
        c2w = np.eye(4)
        c2w[:3, :3] = np.diag([1.0, -1.0, -1.0])
        c2w[:3, 3] = [centre[0], centre[1], z]
        return c2w, intrinsics_for_fov(self.width, TOP_DOWN_FOV_DEG)

    def render_top_down(self) -> tuple:
        c2w, K = self.top_down_camera()
        return self.renderer.render_top_down(c2w, K), c2w, K

    def image_metrics(self, img: np.ndarray) -> Dict[str, float]:
        a = np.asarray(img)
        edge, _ = informativeness(a)
        return {"std": _pixel_std(a), "mean": float(a.mean()), "edge": float(edge),
                "dominant": _dominant_pixel_fraction(a)}

    def image_ok(self, img: np.ndarray) -> bool:
        a = np.asarray(img)
        if MIN_IMAGE_STD is not None and _pixel_std(a) < MIN_IMAGE_STD:
            return False
        if MAX_DOMINANT_PIXEL_FRAC is not None and _dominant_pixel_fraction(a) > MAX_DOMINANT_PIXEL_FRAC:
            return False
        if MIN_EDGE_DENSITY is not None and informativeness(a)[0] < MIN_EDGE_DENSITY:
            return False
        return True

    def ivp_gt_extra(self, vm: ViewManipulator) -> Dict:
        return {"unity_pose": unity_pose_from_c2w(vm.get_pose(mode="c2w"))}

    def ivp_gt_answer(self, vm: ViewManipulator) -> List[float]:
        from view_agent.envs._common.geometry import c2w_extrinsic_to_se3
        return [float(x) for x in c2w_extrinsic_to_se3(vm.get_pose(mode="c2w"), degrees=True)]

    def close(self) -> None:
        self.renderer.close()


def open_scene(scene_id: str, info: Dict, gpu: int) -> ThorZupScene:
    return ThorZupScene(scene_id, info, gpu)
