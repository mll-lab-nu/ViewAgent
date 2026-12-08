"""AI2-THOR as a right-handed Z-up world: the frame of the ScanNet corpus and its actions.

Unity is a LEFT-handed, Y-up world: +x east, +y up, +z north, and a camera with Euler
rotation (0, 0, 0) looks along +z with +x to its right and +y up. A rotation of coordinates
cannot turn that into a right-handed frame; a reflection can. This module uses

    world (right-handed, Z-up) = (x_unity, z_unity, y_unity)          # swap y and z

so +X east, +Y north, +Z up, and every camera becomes an ordinary OpenCV camera-to-world
matrix (columns: right, down, forward; det +1). In this frame the ScanNet camera controller
(``scannet/_common/manipulator.py``, world_up_axis="Z") applies unchanged: the same
horizontal moves, yaw about +Z (turn_left is counter-clockwise seen from above, +30 deg of
rz), pitch clamp, 30-degree snapping of the intrinsic XYZ Euler angles, the same pose
readout and the same success test. Only the renderer speaks Unity, through
:func:`unity_pose_from_c2w` / :func:`c2w_from_unity_pose`.

Unity Euler convention (``transform.eulerAngles``, degrees): R = Ry(ry) Rx(rx) Rz(rz) acting
on Unity coordinates; ry > 0 turns right (towards +x), rx > 0 looks DOWN, rz rolls.
"""
from __future__ import annotations

import math
from typing import Dict, Mapping, Sequence

import numpy as np

#: Unity coordinates <-> right-handed Z-up world coordinates (an involution, det -1).
UNITY_TO_ZUP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64)


def unity_point_to_world(p: Mapping[str, float]) -> np.ndarray:
    return np.array([float(p["x"]), float(p["z"]), float(p["y"])], dtype=np.float64)


def world_point_to_unity(P: Sequence[float]) -> Dict[str, float]:
    return {"x": float(P[0]), "y": float(P[2]), "z": float(P[1])}


def unity_rotation_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Unity Euler angles -> 3x3 matrix whose columns are the camera's right, up, forward (Unity coords)."""
    x, y, z = (math.radians(float(a)) for a in (rx_deg, ry_deg, rz_deg))
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return Ry @ Rx @ Rz


def unity_euler_from_matrix(R: np.ndarray) -> Dict[str, float]:
    """Inverse of :func:`unity_rotation_matrix` (degrees, rx in [-90, 90], ry and rz in (-180, 180])."""
    R = np.asarray(R, dtype=np.float64)
    sx = float(np.clip(-R[1, 2], -1.0, 1.0))
    rx = math.asin(sx)
    if abs(sx) < 1.0 - 1e-9:
        ry = math.atan2(R[0, 2], R[2, 2])
        rz = math.atan2(R[1, 0], R[1, 1])
    else:  # looking straight up/down: yaw and roll share one axis; put it all in yaw
        rz = 0.0
        ry = math.atan2(-R[2, 0], R[0, 0])
    return {"x": math.degrees(rx), "y": math.degrees(ry), "z": math.degrees(rz)}


def c2w_from_unity_pose(pose: Mapping[str, Mapping[str, float]]) -> np.ndarray:
    """Unity ``{"position", "rotation"}`` -> 4x4 OpenCV camera-to-world in the Z-up world."""
    rot = pose["rotation"]
    Ru = unity_rotation_matrix(rot["x"], rot["y"], rot["z"])
    S = UNITY_TO_ZUP
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = S @ Ru[:, 0]          # right
    c2w[:3, 1] = -(S @ Ru[:, 1])       # down
    c2w[:3, 2] = S @ Ru[:, 2]          # forward
    c2w[:3, 3] = unity_point_to_world(pose["position"])
    return c2w


def unity_pose_from_c2w(c2w: np.ndarray) -> Dict[str, Dict[str, float]]:
    """4x4 OpenCV camera-to-world in the Z-up world -> Unity ``{"position", "rotation"}``."""
    c2w = np.asarray(c2w, dtype=np.float64)
    S = UNITY_TO_ZUP
    Ru = np.column_stack([S @ c2w[:3, 0], -(S @ c2w[:3, 1]), S @ c2w[:3, 2]])
    return {"position": world_point_to_unity(c2w[:3, 3]), "rotation": unity_euler_from_matrix(Ru)}


def vertical_fov_deg(K: np.ndarray, height: int) -> float:
    """Unity's Camera.fieldOfView is vertical: 2 atan(h / 2 fy)."""
    K = np.asarray(K, dtype=np.float64)
    return float(math.degrees(2.0 * math.atan(0.5 * float(height) / float(K[1, 1]))))


def build_render_task(c2w: np.ndarray, K: np.ndarray, width: int, height: int) -> Dict:
    """``{pose, width, height, fov}`` for the AI2-THOR render service, from a Z-up c2w and K.

    Unity renders square pixels with the principal point at the image centre, so K must have
    fx == fy and (cx, cy) at the centre; anything else cannot be honoured and raises.
    """
    K = np.asarray(K, dtype=np.float64)
    if abs(K[0, 0] - K[1, 1]) > 1e-3 * K[0, 0]:
        raise ValueError(f"AI2-THOR renders square pixels; got fx={K[0, 0]} fy={K[1, 1]}")
    if abs(K[0, 2] - 0.5 * width) > 1.0 or abs(K[1, 2] - 0.5 * height) > 1.0:
        raise ValueError(f"AI2-THOR's principal point is the image centre; got cx={K[0, 2]} cy={K[1, 2]}")
    return {"pose": unity_pose_from_c2w(c2w), "width": int(width), "height": int(height),
            "fov": vertical_fov_deg(K, int(height))}


def intrinsics_for_fov(size: int, fov_deg: float) -> np.ndarray:
    """Square-pixel K for a ``size`` x ``size`` image with the given (vertical = horizontal) fov."""
    f = 0.5 * float(size) / math.tan(math.radians(float(fov_deg)) / 2.0)
    return np.array([[f, 0.0, 0.5 * size], [0.0, f, 0.5 * size], [0.0, 0.0, 1.0]], dtype=np.float64)


__all__ = [
    "UNITY_TO_ZUP", "build_render_task", "c2w_from_unity_pose", "intrinsics_for_fov", "unity_euler_from_matrix",
    "unity_point_to_world", "unity_pose_from_c2w", "unity_rotation_matrix", "vertical_fov_deg",
    "world_point_to_unity",
]
