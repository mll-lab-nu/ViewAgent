"""Pose distances used by the graph (merge rule), the replay check and the auxiliary tasks.

Poses are the model-facing 6-DoF vectors the environment prints and grades:
``[tx, ty, tz, rx, ry, rz]`` -- camera centre in metres, rotation as SciPy ``'xyz'`` Euler
angles in degrees (``view_agent.envs._common.geometry.c2w_extrinsic_to_se3``).

- position distance: Euclidean distance of the camera centres (m);
- rotation distance: geodesic angle between the two rotations (deg), the benchmark's
  ``geodesic_angle_deg``;
- unified view distance (App. B.6): ``sqrt((d_pos / 0.5)^2 + (d_rot / 30)^2)`` in steps.
"""
from __future__ import annotations

import json
from typing import Dict, Iterable, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

STEP_T = 0.5     # metres per translation step
STEP_R = 30.0    # degrees per rotation step


def rotation_matrix(pose6: Sequence[float]) -> np.ndarray:
    """3x3 c2w rotation of a pose (same Euler convention as the environment)."""
    return Rotation.from_euler("xyz", np.asarray(pose6, dtype=np.float64)[3:6], degrees=True).as_matrix()


def angle_between(Ra: np.ndarray, Rb: np.ndarray) -> float:
    """Geodesic angle (deg, in [0, 180]) between two rotation matrices."""
    c = (float(np.trace(Ra @ Rb.T)) - 1.0) * 0.5
    return float(np.degrees(np.arccos(min(1.0, max(-1.0, c)))))


def pos_dist(a: Sequence[float], b: Sequence[float]) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a[:3] - b[:3]))


def rot_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return angle_between(rotation_matrix(a), rotation_matrix(b))


def unified_distance(a: Sequence[float], b: Sequence[float], step_t: float = STEP_T, step_r: float = STEP_R) -> float:
    return float(np.hypot(pos_dist(a, b) / step_t, rot_dist(a, b) / step_r))


def pose_close(a: Sequence[float], b: Sequence[float], pos_tol: float, rot_tol: float, strict: bool = True) -> bool:
    """Both errors below (``strict``) or at most (``not strict``) the tolerances."""
    dp, dr = pos_dist(a, b), rot_dist(a, b)
    if strict:
        return dp < pos_tol and dr < rot_tol
    return dp <= pos_tol and dr <= rot_tol


# The replay check's notion of "exact" (App. C.5): position error below 1 mm and rotation
# error below 0.5 degrees.
EXACT_POS_M = 1e-3
EXACT_ROT_DEG = 0.5


def exact_match(a: Sequence[float], b: Sequence[float]) -> bool:
    return pose_close(a, b, EXACT_POS_M, EXACT_ROT_DEG, strict=True)


def within_success(a: Sequence[float], b: Sequence[float], pos_thr: float = 0.5, rot_thr: float = 30.0) -> bool:
    """The task's (inclusive) success region."""
    return pose_close(a, b, pos_thr, rot_thr, strict=False)


def scene_steps_from_jsonls(paths: Iterable[str]) -> Dict[str, float]:
    """``scene_id -> meta.step_translation_m`` of the dataset rows (Habitat-GS: one translation
    step per scene, from 0.25 m in a room to 8 m in a plaza). Scenes whose rows carry no step
    (ScanNet, AI2-THOR) are absent, i.e. use ``STEP_T``. Raises if a scene has two steps."""
    out: Dict[str, float] = {}
    for p in paths:
        if not p:
            continue
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                st = (row.get("meta") or {}).get("step_translation_m")
                if st is None:
                    continue
                sid = str(row.get("scene_id"))
                if sid in out and abs(out[sid] - float(st)) > 1e-9:
                    raise ValueError(f"scene {sid} has two translation steps: {out[sid]} and {st}")
                out[sid] = float(st)
    return out


__all__ = [
    "EXACT_POS_M", "EXACT_ROT_DEG", "STEP_R", "STEP_T", "angle_between", "exact_match", "pos_dist",
    "pose_close", "rot_dist", "rotation_matrix", "scene_steps_from_jsonls", "unified_distance", "within_success",
]
