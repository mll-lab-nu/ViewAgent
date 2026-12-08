"""ScanNet corpus generation with the same view-pair construction as the other corpora.

ScanNet differs from AI2-THOR and Habitat-GS in two ways that this adapter has to bridge.

Walkable space: habitat-sim cannot build a Detour navmesh from a ScanNet scan (tried at four
agent/cell settings; the mesh has holes and no clean floor), so the walk path is built from
the camera positions the released corpus already uses. Those are real, verified positions
inside the scene, and consecutive ones are close enough that the straight segments between
them stay indoors. The geometry and the rendering are the real scan; only the trajectory is
simulated, which is worth stating wherever the long bands are reported -- the released
ScanNet pairs come from genuine handheld trajectories.

Pose convention: ScanNet is Z-up, and its stored 6-DoF poses are intrinsic XYZ Euler with
rx = -90 + pitch, ry = 0 (no roll), rz = heading.

Camera: square ``WIDTH`` x ``HEIGHT`` renders (``--render_size``). With ``K_MODE =
"calibration"`` (the ``paper`` profile) every view uses the ScanNet calibration
constant the IVP env renders with under ``fix_intrinsics`` (``pose_utils.default_intrinsics``,
defined for 512 pixels) scaled by ``WIDTH / 512``: same field of view at any size, and the
stored target is exactly what the env renders at that pose. ``"source"`` (legacy default)
uses the source corpus row's K, scaled the same way. Top-down references are re-rendered
from the source corpus's top-down camera with its K scaled likewise.

Walks: ``WALK_MODE = "points"`` (legacy) hops between released camera positions with the
camera heading along the walk; ``"poses"`` (``paper``) eases between the released
cameras' own headings and pitches, so frames look into the room as the capture did.

View quality (``image_ok``): the paper's frame filters (App. D, graph nodes) -- void
fraction > ``MAX_VOID_FRAC`` (pixels that hit no geometry, from a depth sensor) or pixel
std < ``MIN_IMAGE_STD`` reject a view. The older colour gates (``MIN_IMAGE_MEAN``,
``MAX_DOMINANT_PIXEL_FRAC``, ``MIN_EDGE_DENSITY``) apply when set; ``None`` turns a gate off.
"""
from __future__ import annotations

import json
import math
import os
import random
from typing import Dict, List, Optional

import numpy as np

from view_agent.envs._common.data_processing.view_pairs import Frame, WalkConfig, informativeness
from view_agent.envs.scannet._common.manipulator import ViewManipulator

WORLD_UP_AXIS = "Z"
EYE_HEIGHT_M = 1.4
PITCH_LIMIT_DEG = 60.0
STEP_ROTATION_DEG = 30.0
WIDTH = HEIGHT = 512
FOV_DEG = 90.0
#: Size the source corpus's intrinsics (and the calibration constant) are defined for.
SOURCE_SIZE = 512
#: "calibration": pose_utils.default_intrinsics() scaled to WIDTH (what the env renders with
#: under fix_intrinsics); "source": the source row's K scaled to WIDTH (legacy default).
K_MODE = "source"
#: "p5": walk at the scene's 5th-percentile camera height (legacy); "real": follow the
#: released camera heights along the path; "real_clipped": the same, clipped to the scene's
#: 10th-90th percentile camera height (the point set also holds distractor-option poses,
#: some well above or below any handheld camera).
WALK_HEIGHT_MODE = "p5"
#: "points": walk along hops between released camera positions, heading with the walk
#: (legacy); "poses": hop between the released initial/target cameras and ease the view
#: from one camera's heading and pitch to the next (simulate_pose_walk), so frames look
#: where the capture looked.
WALK_MODE = "points"
#: Pose walks: keyframes from the released "init_target" cameras, or "all_views" (also
#: every MCQ option camera, a few lattice steps from a real one).
WALK_KEYFRAMES = "init_target"
#: Truncate each simulated video to this many frames (None: as long as its path). A
#: ScanNet capture averages ~1,650 frames (2.5M frames / 1,513 scans), and the paper's
#: frame span is the whole video.
WALK_MAX_FRAMES: Optional[int] = None
#: Frame filters; the paper's (App. D) are void fraction > 0.7 and pixel std < 10, which
#: the paper profile sets. Legacy defaults: no void gate, std 8.
MAX_VOID_FRAC: Optional[float] = None
MIN_IMAGE_STD: Optional[float] = 8.0
#: Legacy colour gates; None disables one.
MIN_IMAGE_MEAN: Optional[float] = 12.0
MAX_DOMINANT_PIXEL_FRAC: Optional[float] = 0.8
MIN_EDGE_DENSITY: Optional[float] = 0.05
#: Camera positions of the released corpus, used as the walkable set.
POINTS_DIR = os.environ.get("SCANNET_WALK_POINTS", "data/_scannet_points")
SCANS_ROOT = os.environ.get("SCANNET_SCANS", "data/viewagent_scannet/scans")


def _dominant_pixel_fraction(img: np.ndarray, bits: int = 3) -> float:
    a = (np.asarray(img)[..., :3] >> (8 - bits)).astype(np.int32)
    keys = (a[..., 0] << (2 * bits)) | (a[..., 1] << bits) | a[..., 2]
    return float(np.bincount(keys.ravel()).max()) / keys.size


def _pixel_std(img: np.ndarray) -> float:
    """Standard deviation over all RGB values (the paper's "pixel standard deviation")."""
    return float(np.asarray(img)[..., :3].astype(np.float32).std())


def _scaled_K(K, scale: float) -> np.ndarray:
    K = np.asarray(K, dtype=np.float64)[:3, :3].copy()
    K[:2, :] *= scale
    K[2, :] = (0.0, 0.0, 1.0)
    return K


def camera_K(info: Optional[Dict] = None) -> np.ndarray:
    """3x3 K of the perspective views at ``WIDTH`` pixels (see ``K_MODE``)."""
    scale = WIDTH / float(SOURCE_SIZE)
    if K_MODE == "calibration":
        from view_agent.envs.scannet._common.pose_utils import default_intrinsics
        return _scaled_K(default_intrinsics(), scale)
    if K_MODE == "source" and info is not None and info.get("K") is not None:
        return _scaled_K(info["K"], scale)
    if K_MODE not in ("calibration", "source"):
        raise ValueError(f"K_MODE must be 'calibration' or 'source', got {K_MODE!r}")
    from view_agent.envs._common.geometry import intrinsics_from_fov
    return np.asarray(intrinsics_from_fov(WIDTH, HEIGHT, FOV_DEG), dtype=np.float64)[:3, :3]


class ScanNetScene:
    """One ScanNet scene: walks from released camera positions, Habitat mesh rendering."""

    def __init__(self, scene_id: str, info: Dict, gpu: int):
        from view_agent.envs.scannet._common.render.habitat_render import HabitatRenderer

        self.scene_id = scene_id
        self.info = info
        self.step_t = float(info.get("step_translation_m", 0.5))
        self.step_r = STEP_ROTATION_DEG
        self.pitch_limit = PITCH_LIMIT_DEG
        self.width, self.height = int(WIDTH), int(HEIGHT)
        # Render with the intrinsics the pipeline will RECORD for these rows. Rendering at
        # a different focal length than the row advertises makes the stored target view
        # unreachable: the agent is shown one crop and the environment renders another at
        # the same pose. MCQ tasks never notice -- they only compare stored images with
        # each other -- but IVP becomes unsolvable.
        self._K = camera_K(info)
        self.K = self._K.tolist()
        ply = os.path.join(SCANS_ROOT, scene_id, f"{scene_id}_vh_clean.ply")
        if not os.path.exists(ply):
            raise RuntimeError(f"{scene_id}: mesh not found at {ply}")
        # The first sensor is built for the perspective K's exact geometry (camera_intrinsics=);
        # any other geometry (the square top-down K) gets its own sensor on first use.
        # Seeding it as width x height at the perspective hfov instead let a top-down whose
        # hfov rounds to the same 4-decimal sensor key reuse that sensor (hfov off by
        # ~1e-5 deg): a few edge pixels per top-down differed from a fresh render.
        hfov = float(np.degrees(2.0 * np.arctan(0.5 * self.width / self._K[0, 0])))
        kwargs = {"camera_intrinsics": self._K}
        if MAX_VOID_FRAC is not None:
            kwargs["with_depth"] = True
        try:
            self.renderer = HabitatRenderer(ply, gpu_device_id=gpu, width=self.width, height=self.height,
                                            hfov_deg=hfov, **kwargs)
        except TypeError as exc:
            raise RuntimeError("needs HabitatRenderer(camera_intrinsics=, with_depth=) "
                               f"(scannet/_common/render/habitat_render.py): {exc}") from exc
        pts_path = os.path.join(POINTS_DIR, f"{scene_id}.json")
        if not os.path.exists(pts_path):
            raise RuntimeError(f"{scene_id}: no walkable points at {pts_path}")
        pts = np.asarray(json.load(open(pts_path))["positions"], dtype=np.float64)
        if len(pts) < 4:
            raise RuntimeError(f"{scene_id}: only {len(pts)} walkable points")
        self._cams = pts
        self._floor = float(np.percentile(pts[:, 2], 5)) - EYE_HEIGHT_M
        self.last_void_frac: Optional[float] = None
        # (position, heading, pitch) of the released cameras, roll dropped
        cams = list(info.get("camera_c2w") or [])
        if WALK_KEYFRAMES == "all_views":
            cams += list(info.get("option_c2w") or [])
        elif WALK_KEYFRAMES != "init_target":
            raise ValueError(f"WALK_KEYFRAMES must be 'init_target' or 'all_views', got {WALK_KEYFRAMES!r}")
        self._keys = [self._key_of(np.asarray(c, dtype=np.float64)) for c in cams]

    @staticmethod
    def _key_of(c2w: np.ndarray):
        """Real camera -> (position, Frame heading, pitch): roll is projected out."""
        f = c2w[:3, 2] / max(np.linalg.norm(c2w[:3, 2]), 1e-12)
        pitch = float(np.degrees(np.arcsin(np.clip(f[2], -1.0, 1.0))))
        if np.hypot(f[0], f[1]) < 1e-6:          # straight up/down: heading from camera-down
            f = -c2w[:3, 1] * np.sign(f[2])
        heading = float(np.degrees(np.arctan2(f[0], f[1])))   # 0 faces +y, 90 faces +x
        return c2w[:3, 3].copy(), heading, pitch

    # ---------------------------------------------------------------- walks
    def walks(self, rng: random.Random, cfg: WalkConfig, n_walks: int, goals_per_walk: int) -> List[List[Frame]]:
        if WALK_MODE == "poses":
            return self._pose_walks(rng, cfg, n_walks, goals_per_walk)
        if WALK_MODE != "points":
            raise ValueError(f"WALK_MODE must be 'points' or 'poses', got {WALK_MODE!r}")
        from view_agent.envs._common.data_processing.view_pairs import simulate_walk

        out: List[List[Frame]] = []
        if WALK_HEIGHT_MODE == "real":
            ground_z = self._cams[:, 2] - EYE_HEIGHT_M
        elif WALK_HEIGHT_MODE == "real_clipped":
            lo, hi = np.percentile(self._cams[:, 2], [10, 90])
            ground_z = np.clip(self._cams[:, 2], lo, hi) - EYE_HEIGHT_M
        elif WALK_HEIGHT_MODE == "p5":
            ground_z = np.full(len(self._cams), self._floor)
        else:
            raise ValueError(f"WALK_HEIGHT_MODE must be 'p5', 'real' or 'real_clipped', got {WALK_HEIGHT_MODE!r}")
        ground = np.column_stack([self._cams[:, 0], self._cams[:, 1], ground_z])
        for _ in range(n_walks):
            i = rng.randrange(len(ground))
            path = [ground[i]]
            for _ in range(goals_per_walk):
                # hop to a nearby camera position: short segments stay inside the room
                d = np.linalg.norm(ground[:, :2] - path[-1][:2], axis=1)
                near = np.where((d > 0.2) & (d < max(2.0, 6.0 * self.step_t)))[0]
                if not len(near):
                    near = np.argsort(d)[1:6]
                path.append(ground[rng.choice(list(near))])
            frames = simulate_walk(path, EYE_HEIGHT_M, rng, cfg,
                                   speed_scale=self.step_t / 0.5, up_axis=2)
            if WALK_MAX_FRAMES:
                frames = frames[:int(WALK_MAX_FRAMES)]
            if frames:
                out.append(frames)
        return out

    def _pose_walks(self, rng: random.Random, cfg: WalkConfig, n_walks: int,
                    goals_per_walk: int) -> List[List[Frame]]:
        from view_agent.envs._common.data_processing.view_pairs import simulate_pose_walk

        if len(self._keys) < 2:
            raise RuntimeError(f"{self.scene_id}: {len(self._keys)} source cameras, need 2 for a pose walk")
        pos = np.asarray([k[0] for k in self._keys])
        out: List[List[Frame]] = []
        for _ in range(n_walks):
            i = rng.randrange(len(self._keys))
            seq = [i]
            for _ in range(goals_per_walk):
                d = np.linalg.norm(pos[:, :2] - pos[seq[-1], :2], axis=1)
                near = [j for j in np.where(d < max(2.0, 6.0 * self.step_t))[0] if j != seq[-1]]
                if not near:
                    near = [j for j in np.argsort(d) if j != seq[-1]][:5]
                seq.append(int(rng.choice(near)))
            frames = simulate_pose_walk([self._keys[j] for j in seq], rng, cfg,
                                        speed_scale=self.step_t / 0.5, up_axis=2)
            if WALK_MAX_FRAMES:
                frames = frames[:int(WALK_MAX_FRAMES)]
            if frames:
                out.append(frames)
        return out

    # ---------------------------------------------------------------- cameras
    @staticmethod
    def _pose6(frame: Frame) -> np.ndarray:
        # rx = -90 + pitch, rz = -heading: Rz(rz) Rx(-90) looks along (-sin rz, cos rz, 0),
        # so a Frame heading h (0 faces +y, 90 faces +x) is rz = -h. (Before 2026-11 this
        # used rz = +h, mirroring every walk camera's heading about the y axis.)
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
        """Near a camera position the released corpus actually used."""
        p = np.asarray(vm.get_pose(mode="c2w"))[:3, 3]
        d = self._cams - p
        horiz = np.hypot(d[:, 0], d[:, 1])
        tol = max(1.0, 2.0 * self.step_t)
        near = horiz <= tol
        return bool(near.any() and np.abs(d[near, 2]).min() <= tol)

    def render(self, vm: ViewManipulator) -> np.ndarray:
        return self.render_c2w(vm.get_pose(mode="c2w"))

    def render_c2w(self, c2w: np.ndarray, K: Optional[np.ndarray] = None) -> np.ndarray:
        img = self.renderer.render_image_from_cam_param(self._K if K is None else K, np.asarray(c2w),
                                                        self.width, self.height)
        depth = getattr(self.renderer, "last_depth", None)
        self.last_void_frac = None if depth is None else float((np.asarray(depth) <= 0).mean())
        return np.asarray(img)[..., :3]

    def render_top_down(self) -> tuple:
        """(image, c2w, K) of the source corpus's top-down camera re-rendered at WIDTH."""
        c2w = np.asarray(self.info["top_down_c2w"], dtype=np.float64)
        K_src = self.info.get("top_down_K")
        if K_src is None:
            raise RuntimeError(f"{self.scene_id}: source corpus has no top-down intrinsics")
        K = _scaled_K(K_src, self.width / float(SOURCE_SIZE))
        return self.render_c2w(c2w, K), c2w, K

    def image_metrics(self, img: np.ndarray) -> Dict[str, float]:
        a = np.asarray(img)
        out = {"std": _pixel_std(a), "mean": float(a.mean())}
        if self.last_void_frac is not None:
            out["void"] = self.last_void_frac
        return out

    def image_ok(self, img: np.ndarray) -> bool:
        """Call right after rendering ``img`` (the void fraction is the last render's)."""
        a = np.asarray(img)
        if MAX_VOID_FRAC is not None:
            if self.last_void_frac is None or self.last_void_frac > MAX_VOID_FRAC:
                return False
        if MIN_IMAGE_STD is not None and _pixel_std(a) < MIN_IMAGE_STD:
            return False
        if MIN_IMAGE_MEAN is not None and float(a.mean()) < MIN_IMAGE_MEAN:
            return False
        if MAX_DOMINANT_PIXEL_FRAC is not None and _dominant_pixel_fraction(a) > MAX_DOMINANT_PIXEL_FRAC:
            return False
        if MIN_EDGE_DENSITY is not None and informativeness(a)[0] < MIN_EDGE_DENSITY:
            return False
        return True

    def ivp_gt_extra(self, vm: ViewManipulator) -> Dict:
        return {}

    def ivp_gt_answer(self, vm: ViewManipulator) -> List[float]:
        """ViewSuite's IVP answer: the target's ``[tx, ty, tz, rx, ry, rz]`` (Euler XYZ, deg)."""
        from view_agent.envs._common.geometry import c2w_extrinsic_to_se3
        return [float(x) for x in c2w_extrinsic_to_se3(vm.get_pose(mode="c2w"), degrees=True)]

    def close(self) -> None:
        try:
            self.renderer.close()
        except Exception:
            pass


def open_scene(scene_id: str, info: Dict, gpu: int) -> ScanNetScene:
    return ScanNetScene(scene_id, info, gpu)
