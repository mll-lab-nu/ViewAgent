"""Habitat-GS scenes for the shared view-pair generator.

    VIEWAGENT_ROOT=$PWD HABITAT_GS_ROOT=data/gs_scenes ~/miniconda3/envs/habitat-gs/bin/python \
      -m view_agent.envs._common.data_processing.generate_view_pairs --corpus habitat_gs \
      --src_root data/viewagent15k_habitat_gs_old \
      --out_root data/viewagent15k_habitat_gs --gpus 0,1,2,3 --workers 16

This module is the corpus half of that generator (see ``_common/data_processing/
view_pairs.py`` for the construction): an in-process Habitat-GS renderer per scene, walks
along navmesh shortest paths, the camera controller the IVP env drives, pose and image
gates. Three things this corpus forces, kept from the earlier generator:

- **Poses stay near the navmesh.** A 3DGS reconstruction is only faithful near the views it
  was trained on; a camera inside a wall renders fog rather than failing. Cameras are at
  eye height over walkable space and pitch is limited.
- **The translation step is per scene** (a room and a 500 m plaza differ by 10x). It is
  taken from the source corpus row, so the new rows quote the same step, and the walking
  speed scales with it so the view distance in steps is comparable across scenes.
- **Every render passes an image gate**: flat, dark or single-colour frames are rejected.
"""
from __future__ import annotations

import random
from typing import Dict, List

import numpy as np

from view_agent.envs._common.data_processing.view_pairs import Frame, WalkConfig, informativeness, simulate_walk
from view_agent.envs.habitat_gs._common.manipulator import HabitatGSViewManipulator
from view_agent.envs.habitat_gs._common.pose_utils import intrinsics_from_fov

WORLD_UP_AXIS = "Y"
EYE_HEIGHT_M = 1.5
PITCH_LIMIT_DEG = 60.0
STEP_ROTATION_DEG = 30.0
WIDTH = HEIGHT = 512
FOV_DEG = 90.0
MIN_IMAGE_STD = 8.0
MIN_IMAGE_MEAN = 12.0
MAX_DOMINANT_PIXEL_FRAC = 0.8
# Edge-density floor against 3DGS smear (a camera inside or against geometry), fog, sky and
# blank walls; see view_pairs.informativeness. Splat renders carry more edges than AI2-THOR's
# clean shading, so the floor is higher: views below ~0.06 were still smeared in a review of
# an ungated run, and the earlier (VLM-filtered) corpus's 1st percentile is 0.055.
MIN_EDGE_DENSITY = 0.07


def _dominant_pixel_fraction(img: np.ndarray, bits: int = 3) -> float:
    q = (np.asarray(img)[:, :, :3] >> (8 - bits)).astype(np.uint32)
    keys = (q[:, :, 0] << (2 * bits)) | (q[:, :, 1] << bits) | q[:, :, 2]
    return float(np.bincount(keys.ravel()).max()) / float(keys.size)


class GSScene:
    """Everything the generator needs from one Habitat-GS scene."""

    def __init__(self, scene_id: str, info: Dict, gpu: int):
        from view_agent.envs.habitat_gs._common.render import HabitatGSRenderer
        from view_agent.envs.habitat_gs._common.scene_list import default_root, scene_navmesh, scene_ply

        root = default_root()
        self.scene_id = scene_id
        self.step_t = float(info["step_translation_m"])
        self.step_r = STEP_ROTATION_DEG
        self.pitch_limit = PITCH_LIMIT_DEG
        self._K = intrinsics_from_fov(WIDTH, HEIGHT, FOV_DEG)
        self.K = np.asarray(self._K).tolist()
        self.renderer = HabitatGSRenderer(scene_ply(root, scene_id), gpu_device_id=gpu, width=WIDTH,
                                          height=HEIGHT, navmesh_path=scene_navmesh(root, scene_id))
        pf = self.renderer.pathfinder
        if pf is None or not pf.is_loaded:
            raise RuntimeError(f"{scene_id}: no navmesh")

    # ---------------------------------------------------------------- walks
    def walks(self, rng: random.Random, cfg: WalkConfig, n_walks: int, goals_per_walk: int) -> List[List[Frame]]:
        import habitat_sim

        pf = self.renderer.pathfinder
        # The navmesh sampler has its own RNG; seed it so a scene's walks are reproducible.
        pf.seed(rng.randrange(2**31))
        out: List[List[Frame]] = []
        for _ in range(n_walks):
            cur = np.asarray(pf.get_random_navigable_point())
            points = [cur]
            for _ in range(goals_per_walk):
                path = habitat_sim.ShortestPath()
                path.requested_start = cur
                path.requested_end = np.asarray(pf.get_random_navigable_point_near(cur, 40.0 * self.step_t))
                if not pf.find_path(path) or len(path.points) < 2 or not np.isfinite(path.geodesic_distance):
                    continue
                points += [np.asarray(p, dtype=np.float64) for p in path.points[1:]]
                cur = np.asarray(path.points[-1])
            out.append(simulate_walk(points, EYE_HEIGHT_M, rng, cfg, speed_scale=self.step_t / 0.5, up_axis=1))
        return out

    # ---------------------------------------------------------------- cameras
    def _vm(self, frame: Frame = None, discrete: bool = True) -> HabitatGSViewManipulator:
        # Habitat forward is R_y(yaw) @ (0, 0, -1) = (-sin yaw, -cos yaw) in (x, z), so Frame's
        # heading (facing (sin h, cos h)) is yaw = h + 180.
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
        """The camera's floor point must be within max(1 m, 2 steps) of walkable space,
        measured horizontally (the camera itself is above the floor, never navigable)."""
        ground = np.array([vm.pos[0], vm.pos[1] - EYE_HEIGHT_M, vm.pos[2]])
        snapped = self.renderer.snap_to_navmesh(ground)
        if snapped is None:
            return False
        tol = max(1.0, 2.0 * self.step_t)
        return float(np.hypot(snapped[0] - ground[0], snapped[2] - ground[2])) <= tol \
            and abs(float(snapped[1] - ground[1])) <= tol

    def render(self, vm: HabitatGSViewManipulator) -> np.ndarray:
        return self.renderer.render_image_from_cam_param(self._K, vm.get_c2w(), WIDTH, HEIGHT)

    def image_ok(self, img: np.ndarray) -> bool:
        a = np.asarray(img)
        return (float(a.std()) >= MIN_IMAGE_STD and float(a.mean()) >= MIN_IMAGE_MEAN
                and _dominant_pixel_fraction(a) <= MAX_DOMINANT_PIXEL_FRAC
                and informativeness(a)[0] >= MIN_EDGE_DENSITY)

    def ivp_gt_extra(self, vm: HabitatGSViewManipulator) -> Dict:
        return {"gs_pose": vm.get_state()}

    def close(self) -> None:
        self.renderer.close()


def open_scene(scene_id: str, info: Dict, gpu: int) -> GSScene:
    return GSScene(scene_id, info, gpu)
