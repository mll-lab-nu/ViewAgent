"""Habitat-GS corpus generation with gsplat instead of the habitat-gs fork.

The fork's gaussian rasterizer returns black frames on some hosts without raising (see the
2026-09-16 incident: a whole 208-episode run was navigating blind). gsplat rasterizes the
same ``.gs.ply`` and agrees with the fork to corr 0.994-0.998 on matched cameras, so it is
the renderer of record here.

It cannot replace the fork for everything: walks need habitat-sim's navmesh, and habitat-sim
cannot share an interpreter with torch+gsplat. So walks are precomputed once
(``precompute_gs_walks.py`` writes ``data/_gs_walks/<scene>.json``) and this module only
reads them. The navigable points cached alongside them stand in for the pathfinder in
``pose_ok``.
"""
from __future__ import annotations

import json
import os
import random
from typing import Dict, List, Optional

import numpy as np

from view_agent.envs._common.data_processing.view_pairs import Frame, WalkConfig, informativeness
from view_agent.envs.habitat_gs._common.manipulator import HabitatGSViewManipulator
# Re-exported: the pipeline reads these off the corpus module, not off the scene handle.
from view_agent.envs.habitat_gs._common.data_processing.generate_data import (  # noqa: F401
    EYE_HEIGHT_M, FOV_DEG, HEIGHT, MAX_DOMINANT_PIXEL_FRAC, MIN_EDGE_DENSITY, MIN_IMAGE_MEAN,
    MIN_IMAGE_STD, PITCH_LIMIT_DEG, STEP_ROTATION_DEG, WIDTH, WORLD_UP_AXIS,
    _dominant_pixel_fraction,
)
from view_agent.envs.ai2thor._common.pose_utils import intrinsics_from_fov

WALKS_DIR = os.environ.get("HABITAT_GS_WALKS", "data/_gs_walks")


class GSSplatScene:
    """One Habitat-GS scene: precomputed walks, gsplat rendering."""

    def __init__(self, scene_id: str, info: Dict, gpu: int):
        from view_agent.envs.habitat_gs._common.scene_list import default_root, scene_ply
        from view_agent.envs.scannet._common.render.gsplat_render import GaussianSplatRenderer

        self.scene_id = scene_id
        self.step_t = float(info["step_translation_m"])
        self.step_r = STEP_ROTATION_DEG
        self.pitch_limit = PITCH_LIMIT_DEG
        self._K = intrinsics_from_fov(WIDTH, HEIGHT, FOV_DEG)
        self.K = np.asarray(self._K).tolist()
        self.renderer = GaussianSplatRenderer(scene_ply(default_root(), scene_id),
                                              device=f"cuda:{int(gpu)}")
        path = os.path.join(WALKS_DIR, f"{scene_id}.json")
        if not os.path.exists(path):
            raise RuntimeError(f"{scene_id}: no precomputed walks at {path}")
        blob = json.load(open(path))
        self._walks: List[List[Frame]] = [
            [Frame(np.asarray(p, dtype=np.float64), float(h), float(t)) for p, h, t in w]
            for w in blob["walks"]
        ]
        if not self._walks:
            raise RuntimeError(f"{scene_id}: precomputed walks are empty")
        # Every walk position is on or above walkable floor, so they double as the
        # navigability reference the pathfinder used to provide.
        self._nav = np.array([f.position for w in self._walks for f in w], dtype=np.float64)

    # ---------------------------------------------------------------- walks
    def walks(self, rng: random.Random, cfg: WalkConfig, n_walks: int, goals_per_walk: int) -> List[List[Frame]]:
        picks = list(self._walks)
        rng.shuffle(picks)
        return picks[:n_walks] if n_walks < len(picks) else picks

    # ---------------------------------------------------------------- cameras
    def _vm(self, frame: Optional[Frame] = None, discrete: bool = True) -> HabitatGSViewManipulator:
        kwargs = {}
        if frame is not None:
            kwargs = {"position": tuple(map(float, frame.position)), "yaw_deg": frame.heading_deg + 180.0,
                      "pitch_deg": float(np.clip(frame.pitch_deg, -PITCH_LIMIT_DEG, PITCH_LIMIT_DEG))}
        return HabitatGSViewManipulator(step_translation=self.step_t, step_rotation_deg=self.step_r,
                                        pitch_limit_deg=self.pitch_limit, discrete=discrete,
                                        is_snap_every_step=discrete, **kwargs)

    def c2w_of_frame(self, frame: Frame) -> np.ndarray:
        return self._vm(frame, discrete=False).get_c2w()

    def vm_from_frame(self, frame: Frame) -> HabitatGSViewManipulator:
        return self._vm(frame)

    def vm_from_c2w(self, c2w: np.ndarray) -> HabitatGSViewManipulator:
        vm = self._vm()
        vm.reset(np.asarray(c2w, dtype=np.float64))
        return vm

    # ---------------------------------------------------------------- gates
    def pose_ok(self, vm: HabitatGSViewManipulator) -> bool:
        """Within reach of a camera the walk actually occupied.

        The pathfinder's snap_to_navmesh is unavailable here, so the test is nearest
        neighbour against the walk positions, at the same tolerance the fork path used.
        """
        p = np.asarray(vm.pos, dtype=np.float64)
        d = self._nav - p
        horiz = np.hypot(d[:, 0], d[:, 2])
        tol = max(1.0, 2.0 * self.step_t)
        near = horiz <= tol
        return bool(near.any() and np.abs(d[near, 1]).min() <= tol)

    def render(self, vm: HabitatGSViewManipulator) -> np.ndarray:
        return np.asarray(self.renderer.render_image_from_cam_param(self._K, vm.get_c2w(), WIDTH, HEIGHT))

    def image_ok(self, img: np.ndarray) -> bool:
        a = np.asarray(img)
        return (float(a.std()) >= MIN_IMAGE_STD and float(a.mean()) >= MIN_IMAGE_MEAN
                and _dominant_pixel_fraction(a) <= MAX_DOMINANT_PIXEL_FRAC
                and informativeness(a)[0] >= MIN_EDGE_DENSITY)

    def ivp_gt_extra(self, vm: HabitatGSViewManipulator) -> Dict:
        return {"gs_pose": vm.get_state()}

    def close(self) -> None:
        try:
            self.renderer.close()
        except Exception:
            pass


def open_scene(scene_id: str, info: Dict, gpu: int) -> GSSplatScene:
    return GSSplatScene(scene_id, info, gpu)
