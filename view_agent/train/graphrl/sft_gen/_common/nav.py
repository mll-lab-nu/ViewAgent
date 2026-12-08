"""Navigation distance between two camera poses under the ScanNet default action space.

``nav_distance(a, b)`` is the length of the corpus planner's plan (``greedy_plan``, paper
Alg. 2) from pose ``a`` to pose ``b``: the same quantity that defines a datapoint's
``gt_action_seq`` and its plan-length band. It is an upper bound on the true shortest
path, but it is the bound every band and every threshold in the corpus is built on, so
it is the oracle the regret score uses.

The oracle scores; it never emits actions for a demonstration.
"""
from __future__ import annotations

from functools import lru_cache
from typing import List, Sequence, Tuple

import numpy as np

from view_agent.envs._common.data_processing.view_pairs import PLAN_AXES, greedy_plan, view_distance
from view_agent.envs._common.geometry import c2w_se3_to_extrinsic
from view_agent.envs._common.manipulator import ACTION_NAMES, KEYMAP
from view_agent.envs.scannet._common.manipulator import ViewManipulator

STEP_T, STEP_R = 0.5, 30.0
PoseKey = Tuple[float, float, float, float, float, float]


def pose_key(pose: Sequence[float]) -> PoseKey:
    """Round a 6-DoF pose onto the lattice so float drift does not split a node.

    Positions are sums of 0.5 m steps along 30-degree headings (exact up to ~1e-12);
    angles are snapped to the 30-degree grid by the manipulator. 1e-3 m / 0.1 degree is
    far below one step and far above the drift.
    """
    p = [float(x) for x in pose]
    ang = [((a + 180.0) % 360.0) - 180.0 for a in p[3:]]
    ang = [180.0 if abs(a + 180.0) < 0.05 else a for a in ang]
    return (round(p[0], 3), round(p[1], 3), round(p[2], 3), round(ang[0], 1), round(ang[1], 1), round(ang[2], 1))


def make_manipulator() -> ViewManipulator:
    return ViewManipulator(step_translation=STEP_T, step_rotation_deg=STEP_R, world_up_axis="Z",
                           is_discrete=True, is_snap_every_step=True, image_y_down=True)


def to_c2w(pose: Sequence[float]) -> np.ndarray:
    return c2w_se3_to_extrinsic(np.asarray(pose, dtype=np.float64), degrees=True)


def apply_actions(pose: Sequence[float], actions: Sequence[str]) -> List[float]:
    """Pose after the named actions (``move_forward`` ... or letters), via the manipulator."""
    vm = make_manipulator()
    vm.reset(to_c2w(pose))
    for a in actions:
        vm.step(KEYMAP.get(a, a))
    return [float(x) for x in vm.get_world_se3(degrees=True)] if hasattr(vm, "get_world_se3") else \
        [float(x) for x in _c2w_to_se3(vm.get_pose(mode="c2w"))]


def _c2w_to_se3(c2w: np.ndarray) -> np.ndarray:
    from view_agent.envs._common.geometry import c2w_extrinsic_to_se3
    return c2w_extrinsic_to_se3(c2w, degrees=True)


@lru_cache(maxsize=1_000_000)
def _plan_cached(a: PoseKey, b: PoseKey) -> Tuple[str, ...]:
    if a == b:
        return ()
    vm = make_manipulator()
    vm.reset(to_c2w(a))
    return tuple(greedy_plan(vm, to_c2w(b), STEP_T, STEP_R, PLAN_AXES))


def nav_plan(a: Sequence[float], b: Sequence[float]) -> List[str]:
    """The planner's action letters from ``a`` to ``b`` (may not reach ``b`` exactly)."""
    return list(_plan_cached(pose_key(a), pose_key(b)))


def nav_distance(a: Sequence[float], b: Sequence[float]) -> int:
    return len(_plan_cached(pose_key(a), pose_key(b)))


def unified_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """The corpus' geometric view distance sqrt((pos/step)^2 + (rot/30deg)^2)."""
    return view_distance(to_c2w(a), to_c2w(b), STEP_T, STEP_R)[0]


def poses_close(a: Sequence[float], b: Sequence[float], pos_tol: float = 5e-3, ang_tol: float = 0.5) -> bool:
    """Same lattice pose up to float drift (well below one 0.5 m / 30 degree step)."""
    ka, kb = pose_key(a), pose_key(b)
    return all(abs(x - y) <= pos_tol for x, y in zip(ka[:3], kb[:3])) and \
        all(abs(((x - y + 180.0) % 360.0) - 180.0) <= ang_tol for x, y in zip(ka[3:], kb[3:]))


def within_threshold(a: Sequence[float], b: Sequence[float], pos_thr: float = 0.5, ang_thr: float = 30.0) -> bool:
    _, dpos, drot = view_distance(to_c2w(a), to_c2w(b), 1.0)
    return dpos < pos_thr - 1e-6 and drot < ang_thr - 1e-6   # strict, same rule as the env


def action_names(letters: Sequence[str]) -> List[str]:
    return [ACTION_NAMES.get(l, l) for l in letters]


__all__ = [
    "PoseKey", "action_names", "apply_actions", "make_manipulator", "nav_distance", "nav_plan",
    "pose_key", "poses_close", "unified_distance", "within_threshold",
]
