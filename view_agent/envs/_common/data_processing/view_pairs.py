"""View pairs built the way the ScanNet corpus builds them, for simulators without capture videos.

ScanNet pairs (paper Alg. 1/2) come from two frames of a real capture video: the initial
camera is snapped to the rotation grid, a greedy rotation-first action plan is searched
toward the target frame, and the target is re-derived by executing that plan, so every
target is exactly reachable. A question's MCQ options are *other questions'* ground-truth
plans replayed from its own initial view (76% of ScanNet distractors are verbatim GT plans
of another question), which draws distractors from the same distribution as answers: a
model cannot pick the answer by its length, its shape, or its overlap with the other
options.

AI2-THOR and Habitat-GS have no capture videos. This module simulates one -- a camera
carried along shortest paths through walkable space, heading with the walk and glancing
around -- and does everything after frame sampling as ScanNet does. Corpus generators
supply the walkable space, the camera controller and the renderer.

numpy / PIL only: the AI2-THOR and Habitat-GS generators run in different Python
environments and both import this.
"""
from __future__ import annotations

import copy
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

OPTION_LETTERS = ("A", "B", "C", "D")
TASK_FILES = {"p2v": "path_to_view", "v2p": "view_to_path", "ivp": "interactive_view_planning"}
LETTER_NAMES = {
    "w": "move_forward", "s": "move_backward", "a": "move_left", "d": "move_right",
    "y": "move_up", "h": "move_down", "q": "turn_left", "e": "turn_right",
    "r": "look_up", "f": "look_down",
}
#: Greedy plan axes in paper order (yaw, pitch, forward, right, up), as (positive, negative)
#: letters with the largest step count tried on each. Legacy caps (6 rotation steps); kept
#: for the planners that measure navigation distance with them (graphrl ``nav``).
PLAN_AXES: Tuple[Tuple[str, str, int], ...] = (
    ("e", "q", 6), ("r", "f", 6), ("w", "s", 10), ("d", "a", 10), ("y", "h", 10),
)
#: Paper App. A.3 / Table 9 target snapping: rotation axes first (yaw, pitch), then forward,
#: right, up; at most 12 rotation and 10 translation steps per axis. The default action space has no
#: roll axis, so the paper's (yaw, pitch, roll, forward, right, up) loses its third entry.
PAPER_PLAN_AXES: Tuple[Tuple[str, str, int], ...] = (
    ("e", "q", 12), ("r", "f", 12), ("w", "s", 10), ("d", "a", 10), ("y", "h", 10),
)
TRANSLATION_LETTERS: Tuple[str, ...] = ("w", "s", "a", "d", "y", "h")
ROTATION_LETTERS: Tuple[str, ...] = ("q", "e", "r", "f")
PITCH_LETTERS: Tuple[str, ...] = ("r", "f")

#: ScanNet corpus, all splits (4,038 pairs; measured 2026-09-15). d is the
#: unified view distance sqrt((pos/step)^2 + (rot/30deg)^2).
SCANNET_REFERENCE = {
    "n": 4038, "d_mean": 3.83, "d_median": 3.87, "frac_d_lt_2": 0.140, "frac_d_lt_3": 0.323,
    "d_hist_edges": [0, 1, 2, 3, 4, 5, 6, 7, 9],
    "d_hist": [0.0, 0.14, 0.183, 0.195, 0.197, 0.202, 0.079, 0.004],
    "pos_steps_mean": 2.03, "rot_deg_mean": 85.6,
    "plan_len_hist": {2: 387, 3: 428, 4: 468, 5: 547, 6: 525, 7: 484, 8: 535, 9: 367, 10: 297},
}

MOVEMENT_PROMPT = (
    "Movement mode = ground_plane_v1: forward/backward follow the yaw-only heading on the "
    "horizontal world XY plane; left/right strafe perpendicular to that heading; up/down move "
    "along world +Z/-Z; look up/down changes pitch only and never changes the direction of a "
    "later horizontal move."
)


# =============================================================================
# Simulated capture video
# =============================================================================
@dataclass
class WalkConfig:
    fps: float = 30.0
    #: Walking speed for a 0.5 m translation step; corpora with other steps scale it.
    speed_mps: float = 0.35
    max_turn_rate_dps: float = 120.0
    #: Head glances about the walking direction: two sinusoids with these amplitudes/periods.
    glance_yaw_amp_deg: Tuple[float, float] = (30.0, 15.0)
    glance_period_s: Tuple[float, float] = (7.0, 2.9)
    pitch_center_deg: float = -10.0
    pitch_amp_deg: Tuple[float, float] = (15.0, 8.0)
    pitch_period_s: Tuple[float, float] = (6.1, 2.3)
    pitch_clip_deg: Tuple[float, float] = (-50.0, 35.0)
    #: At each path corner, with this probability, stand and look around for a while.
    pause_prob: float = 0.35
    pause_s: Tuple[float, float] = (1.0, 4.0)
    pause_sweep_deg: Tuple[float, float] = (45.0, 120.0)
    #: Eye height varies as the carrier walks: two slow sinusoids (metres, seconds), plus
    #: an occasional crouch or reach at a pause. Without this the whole corpus sits on one
    #: plane -- which is what the AI2-THOR and Habitat-GS releases before 2026-09-17 did,
    #: giving them zero height difference in every pair while ScanNet, sampled from real
    #: handheld trajectories, has 39% of pairs a step or more apart in height. Height
    #: difference is the strongest single predictor of IVP difficulty we have measured
    #: (Spearman -0.32 against success on ScanNet), so a flat corpus is a much easier one.
    height_amp_m: Tuple[float, float] = (0.22, 0.09)
    height_period_s: Tuple[float, float] = (11.0, 4.3)
    crouch_prob: float = 0.35
    crouch_offset_m: Tuple[float, float] = (-0.55, 0.45)


@dataclass
class Frame:
    """One camera of the simulated video. ``heading_deg`` is the view direction in the
    horizontal plane: 0 faces world +h2 and 90 faces +h1, where (h1, h2) are the corpus's
    horizontal axes -- (x, z) for the Y-up corpora here."""

    position: np.ndarray
    heading_deg: float
    pitch_deg: float


def _wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def simulate_walk(ground_path: Sequence[np.ndarray], eye_height: float, rng: random.Random,
                  cfg: WalkConfig, speed_scale: float = 1.0, up_axis: int = 1) -> List[Frame]:
    """Carry a camera along a floor polyline (world points; ``up_axis`` indexes world up).

    The body turns toward each segment at a bounded rate, the head glances around it and
    tilts slowly, and at corners the carrier sometimes stops to look around -- enough
    rotation that, as in a handheld scan, many frame pairs differ mostly in orientation.
    """
    h1, h2 = [i for i in range(3) if i != up_axis]
    pts = [np.asarray(p, dtype=np.float64) for p in ground_path]
    if len(pts) < 2:
        return []
    dt = 1.0 / cfg.fps
    step_len = cfg.speed_mps * speed_scale * dt
    max_turn = cfg.max_turn_rate_dps * dt
    phases = [rng.uniform(0, 2 * math.pi) for _ in range(6)]
    up = np.zeros(3)
    up[up_axis] = eye_height
    crouch = 0.0

    frames: List[Frame] = []
    t = 0.0
    seg0 = pts[1] - pts[0]
    body = math.degrees(math.atan2(seg0[h1], seg0[h2]))
    pause_offset = 0.0

    def emit(pos: np.ndarray) -> None:
        glance = (cfg.glance_yaw_amp_deg[0] * math.sin(2 * math.pi * t / cfg.glance_period_s[0] + phases[0])
                  + cfg.glance_yaw_amp_deg[1] * math.sin(2 * math.pi * t / cfg.glance_period_s[1] + phases[1]))
        pitch = (cfg.pitch_center_deg
                 + cfg.pitch_amp_deg[0] * math.sin(2 * math.pi * t / cfg.pitch_period_s[0] + phases[2])
                 + cfg.pitch_amp_deg[1] * math.sin(2 * math.pi * t / cfg.pitch_period_s[1] + phases[3]))
        pitch = float(np.clip(pitch, *cfg.pitch_clip_deg))
        rise = (cfg.height_amp_m[0] * math.sin(2 * math.pi * t / cfg.height_period_s[0] + phases[4])
                + cfg.height_amp_m[1] * math.sin(2 * math.pi * t / cfg.height_period_s[1] + phases[5]))
        eye = np.zeros(3)
        # Keep the camera above the floor whatever the oscillation and crouch add up to.
        eye[up_axis] = max(0.25, eye_height + rise + crouch)
        frames.append(Frame(pos + eye, _wrap(body + glance + pause_offset), pitch))

    for a, b in zip(pts[:-1], pts[1:]):
        seg = b - a
        length = float(np.hypot(seg[h1], seg[h2]))
        if length < 1e-6:
            continue
        target = math.degrees(math.atan2(seg[h1], seg[h2]))
        if frames and rng.random() < cfg.pause_prob:
            n_pause = int(rng.uniform(*cfg.pause_s) * cfg.fps)
            sweep = rng.choice((-1, 1)) * rng.uniform(*cfg.pause_sweep_deg)
            # Standing still is also when a person crouches to look under something or
            # reaches up over it; the offset eases in and out over the pause.
            dip = rng.uniform(*cfg.crouch_offset_m) if rng.random() < cfg.crouch_prob else 0.0
            for i in range(n_pause):
                pause_offset = sweep * math.sin(math.pi * (i + 1) / n_pause)
                crouch = dip * math.sin(math.pi * (i + 1) / n_pause)
                body += float(np.clip(_wrap(target - body), -max_turn, max_turn))
                emit(a.copy())
                t += dt
            pause_offset = 0.0
            crouch = 0.0
        n = max(1, int(length / step_len))
        for i in range(n):
            body += float(np.clip(_wrap(target - body), -max_turn, max_turn))
            emit(a + seg * (i / n))
            t += dt
    return frames


def simulate_pose_walk(keys: Sequence[Tuple[np.ndarray, float, float]], rng: random.Random,
                       cfg: WalkConfig, speed_scale: float = 1.0, up_axis: int = 1) -> List[Frame]:
    """Carry a camera through a sequence of real camera poses ``(position, heading, pitch)``.

    The capture-video counterpart of :func:`simulate_walk` for corpora whose real camera
    poses are known but whose videos are not (ScanNet without its ``.sens`` streams): the
    camera moves between consecutive keyframe positions at walking speed while its heading
    and pitch ease from one keyframe's to the next (bounded turn rate), with the walk's
    glance, pitch and height sways on top and, at a keyframe, an occasional look around.
    Views therefore point where a person scanning the room pointed the camera -- into the
    room -- rather than along the walking direction. Positions keep their own height.
    Headings use :class:`Frame`'s convention.
    """
    pts = [(np.asarray(p, dtype=np.float64), float(h), float(q)) for p, h, q in keys]
    if len(pts) < 2:
        return []
    dt = 1.0 / cfg.fps
    step_len = cfg.speed_mps * speed_scale * dt
    max_turn = cfg.max_turn_rate_dps * dt
    phases = [rng.uniform(0, 2 * math.pi) for _ in range(6)]
    frames: List[Frame] = []
    t = 0.0

    def emit(pos: np.ndarray, heading: float, pitch: float, extra_yaw: float = 0.0) -> None:
        glance = (cfg.glance_yaw_amp_deg[0] * math.sin(2 * math.pi * t / cfg.glance_period_s[0] + phases[0])
                  + cfg.glance_yaw_amp_deg[1] * math.sin(2 * math.pi * t / cfg.glance_period_s[1] + phases[1]))
        sway = (cfg.pitch_amp_deg[0] * math.sin(2 * math.pi * t / cfg.pitch_period_s[0] + phases[2])
                + cfg.pitch_amp_deg[1] * math.sin(2 * math.pi * t / cfg.pitch_period_s[1] + phases[3]))
        rise = (cfg.height_amp_m[0] * math.sin(2 * math.pi * t / cfg.height_period_s[0] + phases[4])
                + cfg.height_amp_m[1] * math.sin(2 * math.pi * t / cfg.height_period_s[1] + phases[5]))
        p = pos.copy()
        p[up_axis] += rise
        frames.append(Frame(p, _wrap(heading + glance + extra_yaw),
                            float(np.clip(pitch + sway, *cfg.pitch_clip_deg))))

    for (pa, ha, qa), (pb, hb, qb) in zip(pts[:-1], pts[1:]):
        dh, dq = _wrap(hb - ha), qb - qa
        n = max(1, int(np.linalg.norm(pb - pa) / step_len), int(abs(dh) / max_turn), int(abs(dq) / max_turn))
        for i in range(n):
            s = i / n
            w = s * s * (3.0 - 2.0 * s)          # ease in and out of each keyframe
            emit(pa + (pb - pa) * s, ha + dh * w, qa + dq * w)
            t += dt
        if rng.random() < cfg.pause_prob:
            n_pause = max(1, int(rng.uniform(*cfg.pause_s) * cfg.fps))
            sweep = rng.choice((-1, 1)) * rng.uniform(*cfg.pause_sweep_deg)
            for i in range(n_pause):
                emit(pb, hb, qb, extra_yaw=sweep * math.sin(math.pi * (i + 1) / n_pause))
                t += dt
    emit(pts[-1][0], pts[-1][1], pts[-1][2])
    return frames


def sample_frame_pair(rng: random.Random, n_frames: int, gap_scale: float = 1.0,
                      complement: bool = False) -> Optional[Tuple[int, int]]:
    """(f_init, f_target) with ScanNet's temporal-gap mixture (paper Table 9): 50-99 frames
    with weight 0.3, 100-300 with 0.5, and the rest with 0.2. ``gap_scale`` stretches the
    first two ranges to calibrate a simulated video against ScanNet's view distances.

    ``complement=False`` (legacy) draws the 0.2 branch from every gap; ``complement=True``
    draws it from the gaps outside both ranges, as the paper's "complement" reads.
    """
    if n_frames < 2:
        return None
    u = rng.random()
    if u < 0.3:
        gap = int(rng.randint(50, 99) * gap_scale)
    elif u < 0.8:
        gap = int(rng.randint(100, 300) * gap_scale)
    elif complement:
        # uniform over {1..n-1} minus the gaps the first two branches cover
        lo, hi = int(50 * gap_scale), min(int(300 * gap_scale), n_frames - 1)
        excluded = max(0, hi - lo + 1)
        rest = (n_frames - 1) - excluded
        if rest <= 0:
            return None
        gap = rng.randint(1, rest)
        if gap >= lo:
            gap += excluded
    else:
        gap = rng.randint(1, n_frames - 1)
    gap = max(1, gap)
    if gap >= n_frames:
        return None
    f0 = rng.randrange(0, n_frames - gap)
    return (f0, f0 + gap) if rng.random() < 0.5 else (f0 + gap, f0)


# =============================================================================
# Geometry, planning, images
# =============================================================================
def view_distance(c2w_a: np.ndarray, c2w_b: np.ndarray, step_t: float,
                  step_r: float = 30.0) -> Tuple[float, float, float]:
    """(unified distance d, position metres, rotation degrees)."""
    a = np.asarray(c2w_a, dtype=np.float64)
    b = np.asarray(c2w_b, dtype=np.float64)
    dpos = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
    cos = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1.0) / 2.0
    drot = float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
    return float(math.hypot(dpos / step_t, drot / step_r)), dpos, drot


def within(c2w_a: np.ndarray, c2w_b: np.ndarray, pos_thr: float, rot_thr: float) -> bool:
    _, dpos, drot = view_distance(c2w_a, c2w_b, 1.0)
    return dpos < pos_thr - 1e-6 and drot < rot_thr - 1e-6   # strict, same rule as the env


def greedy_plan(vm: Any, target_c2w: np.ndarray, step_t: float, step_r: float = 30.0,
                axes: Sequence[Tuple[str, str, int]] = PLAN_AXES) -> List[str]:
    """Paper Alg. 2 on a manipulator: per axis in order, try k in [-kmax, kmax] steps and
    keep the one that most reduces the view distance (0.01|k| breaks ties toward fewer
    steps), committing it only if it improves on not moving. ``vm`` is left untouched."""
    cur = copy.deepcopy(vm)
    plan: List[str] = []
    for pos_letter, neg_letter, kmax in axes:
        e0 = view_distance(cur.get_pose(mode="c2w"), target_c2w, step_t, step_r)[0]
        best_k, best_cost, best_vm = 0, e0, None
        for k in range(-kmax, kmax + 1):
            if k == 0:
                continue
            trial = copy.deepcopy(cur)
            letter = pos_letter if k > 0 else neg_letter
            for _ in range(abs(k)):
                trial.step(letter)
            cost = view_distance(trial.get_pose(mode="c2w"), target_c2w, step_t, step_r)[0]
            if cost + 0.01 * abs(k) < best_cost + 0.01 * abs(best_k) and cost < e0:
                best_k, best_cost, best_vm = k, cost, trial
        if best_vm is not None:
            plan.extend([pos_letter if best_k > 0 else neg_letter] * abs(best_k))
            cur = best_vm
    return plan


def camera_pitch_deg(c2w: np.ndarray, up_axis: int = 2) -> float:
    """Elevation of the OpenCV camera's forward (+Z) axis above the horizontal plane."""
    f = np.asarray(c2w, dtype=np.float64)[:3, 2]
    return float(np.degrees(np.arcsin(np.clip(f[up_axis] / max(np.linalg.norm(f), 1e-12), -1.0, 1.0))))


def snap_plan(vm: Any, target_c2w: np.ndarray, step_t: float, step_r: float = 30.0,
              axes: Sequence[Tuple[str, str, int]] = PAPER_PLAN_AXES,
              pitch_limit_deg: Optional[float] = None,
              up_axis: int = 2) -> Tuple[List[str], List[int], bool]:
    """Paper App. A.3 target snapping on the lattice anchored at ``vm``'s (initial) pose.

    Axes are processed in the given order (rotation first). On each axis every step count
    k in [-kmax, kmax] is tried, executing the actions with the manipulator itself, and the
    count minimising the unified view distance d to ``target_c2w`` is kept before moving
    on (k = 0 included; ties go to the smaller |k|, so a full turn never beats standing
    still, and between +k and -k to the negative letter -- a 180-degree turn is six
    turn_left -- as the released corpus's planner, which scans k from -kmax up, does).
    Look up/down counts that would take the camera past ``pitch_limit_deg`` are
    not tried, so every plan replays identically with or without the env's pitch clamp.

    Returns ``(plan letters, signed count per axis, at_limit)``; ``at_limit`` is True when
    an axis wanted its full ``kmax`` steps, i.e. the target lies at or beyond what the
    per-axis maxima allow (the paper discards those pairs). ``vm`` is left untouched.
    """
    cur = copy.deepcopy(vm)
    plan: List[str] = []
    counts: List[int] = []
    at_limit = False
    for pos_letter, neg_letter, kmax in axes:
        best_k = 0
        best_d = view_distance(cur.get_pose(mode="c2w"), target_c2w, step_t, step_r)[0]
        best_vm = cur
        for sign, letter in ((-1, neg_letter), (+1, pos_letter)):
            trial = copy.deepcopy(cur)
            for n in range(1, int(kmax) + 1):
                trial.step(letter)
                c2w = trial.get_pose(mode="c2w")
                if (pitch_limit_deg is not None and letter in PITCH_LETTERS
                        and abs(camera_pitch_deg(c2w, up_axis)) > pitch_limit_deg + 1e-6):
                    break
                d = view_distance(c2w, target_c2w, step_t, step_r)[0]
                if d < best_d - 1e-9 or (abs(d - best_d) <= 1e-9 and n < abs(best_k)):
                    best_k, best_d, best_vm = sign * n, d, copy.deepcopy(trial)
        if best_k:
            plan.extend([pos_letter if best_k > 0 else neg_letter] * abs(best_k))
            cur = best_vm
            at_limit = at_limit or abs(best_k) >= int(kmax)
        counts.append(best_k)
    return plan, counts, at_limit


def pitch_path_ok(vm: Any, letters: Iterable[str], pitch_limit_deg: float, up_axis: int = 2) -> bool:
    """True if executing ``letters`` from ``vm`` never pitches the camera past the limit.

    The env clamps pitch at the limit, so a sequence that crosses it would replay to a
    different pose there than in an unclamped manipulator; such sequences are rejected.
    """
    trial = copy.deepcopy(vm)
    for a in letters:
        trial.step(a)
        if a in PITCH_LETTERS and abs(camera_pitch_deg(trial.get_pose(mode="c2w"), up_axis)) > pitch_limit_deg + 1e-6:
            return False
    return True


def replay(vm: Any, letters: Iterable[str]) -> Any:
    out = copy.deepcopy(vm)
    for a in letters:
        out.step(a)
    return out


def image_difference(a: np.ndarray, b: np.ndarray, size: int = 64) -> float:
    """Mean absolute pixel difference in [0, 1] at a small resolution (legacy tau test)."""
    def small(x: np.ndarray) -> np.ndarray:
        return np.asarray(Image.fromarray(np.asarray(x)[..., :3]).resize((size, size), Image.BILINEAR),
                          dtype=np.float32) / 255.0
    return float(np.abs(small(a) - small(b)).mean())


def mean_pixel_difference(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute RGB difference in [0, 1] at the rendered resolution (paper's tau test)."""
    x = np.asarray(a)[..., :3].astype(np.int16)
    y = np.asarray(b)[..., :3].astype(np.int16)
    return float(np.abs(x - y).mean()) / 255.0


def informativeness(img: np.ndarray, size: int = 128) -> Tuple[float, float]:
    """(edge density, grey std) of a view at a small resolution.

    Edge density is the fraction of pixels whose grey-level gradient exceeds 12. A blank
    wall, a ceiling corner or a floor close-up has almost none even when its shading spans
    many colours, which is what lets such views past a colour-dominance test.
    """
    a = np.asarray(Image.fromarray(np.asarray(img)[..., :3]).convert("L").resize((size, size)),
                   dtype=np.float32)
    g = np.hypot(np.abs(np.diff(a, axis=1))[:-1, :], np.abs(np.diff(a, axis=0))[:, :-1])
    return float((g > 12).mean()), float(a.std())


# =============================================================================
# Distractors
# =============================================================================
def pick_distractors(gt_seq: Sequence[str], pool: Sequence[Tuple[str, Sequence[str]]],
                     try_candidate: Callable[[Sequence[str]], Optional[Any]], rng: random.Random,
                     k: int = 3, max_tries: int = 120) -> List[Tuple[str, List[str], Any]]:
    """Up to ``k`` distractors drawn from other questions' GT plans.

    ``pool`` holds ``(source_sample_id, plan)``; ``try_candidate(plan)`` replays the plan from
    this question's initial view and returns an option, or None when the pose is invalid,
    too close to an existing option, or renders unusably. Returns
    ``(source_sample_id, plan, option)`` triples; fewer than ``k`` means the question fails.
    """
    order = list(range(len(pool)))
    rng.shuffle(order)
    seen = {tuple(gt_seq)}
    chosen: List[Tuple[str, List[str], Any]] = []
    tries = 0
    for i in order:
        if len(chosen) >= k or tries >= max_tries:
            break
        source, seq = pool[i]
        if tuple(seq) in seen:
            continue
        seen.add(tuple(seq))
        tries += 1
        option = try_candidate(seq)
        if option is not None:
            chosen.append((source, list(seq), option))
    return chosen


def perturb_actions(seq: Sequence[str], rng: random.Random, *, ratio: float = 0.3,
                    op_probs: Tuple[float, float, float] = (0.6, 0.2, 0.2),
                    same_category_prob: float = 0.7,
                    translation: Sequence[str] = TRANSLATION_LETTERS,
                    rotation: Sequence[str] = ROTATION_LETTERS) -> Tuple[List[str], List[Tuple]]:
    """One perturbation of an action sequence (paper App. A.3 distractor generation).

    At ceil(ratio * len) distinct positions apply replace / remove / insert with
    ``op_probs``. A replacement stays in the action's motion category (translation or
    rotation) with ``same_category_prob`` and otherwise comes from the other category; an
    insertion is any action. Returns ``(new sequence, [(op, position, ...), ...])``.
    """
    out = list(seq)
    n = len(out)
    if n == 0:
        return out, []
    # round() first: 0.3 * 10 is 3.0000000000000004 in floating point
    n_ops = min(n, max(1, math.ceil(round(ratio * n, 9))))
    vocab = list(translation) + list(rotation)
    ops: List[Tuple] = []
    # descending positions, so an edit never shifts a position that is still to come
    for p in sorted(rng.sample(range(n), n_ops), reverse=True):
        u = rng.random()
        if u < op_probs[0]:
            cur = out[p]
            same, other = (translation, rotation) if cur in translation else (rotation, translation)
            pool = [a for a in same if a != cur] if rng.random() < same_category_prob else list(other)
            new = rng.choice(pool)
            out[p] = new
            ops.append(("replace", p, cur, new))
        elif u < op_probs[0] + op_probs[1]:
            ops.append(("remove", p, out[p]))
            del out[p]
        else:
            new = rng.choice(vocab)
            q = p + rng.randint(0, 1)          # before or after the chosen action
            out.insert(q, new)
            ops.append(("insert", q, new))
    return out, ops


def perturbation_distractors(gt_seq: Sequence[str], rng: random.Random,
                             try_candidate: Callable[[Sequence[str]], Optional[Any]], *,
                             k: int = 3, attempts_per_distractor: int = 20, ratio: float = 0.3,
                             op_probs: Tuple[float, float, float] = (0.6, 0.2, 0.2),
                             same_category_prob: float = 0.7) -> List[Tuple[List[str], List[Tuple], Any]]:
    """Up to ``k`` distractors, each the first of ``attempts_per_distractor`` perturbations
    of ``gt_seq`` that ``try_candidate`` accepts (it executes and renders the sequence and
    applies the pixel-uniqueness test against the options so far, returning None to
    reject). Empty sequences and sequences equal to an existing option are skipped without
    rendering. Returns ``(sequence, ops, option)``; fewer than ``k`` means the pair fails.
    """
    seen = {tuple(gt_seq)}
    chosen: List[Tuple[List[str], List[Tuple], Any]] = []
    for _ in range(k):
        for _attempt in range(attempts_per_distractor):
            seq, ops = perturb_actions(gt_seq, rng, ratio=ratio, op_probs=op_probs,
                                       same_category_prob=same_category_prob)
            if not seq or tuple(seq) in seen:
                continue
            option = try_candidate(seq)
            if option is None:
                continue
            seen.add(tuple(seq))
            chosen.append((seq, ops, option))
            break
        else:
            return chosen
    return chosen


# =============================================================================
# Canonical, exchangeable distractors (the paper's perturbation on ground-truth plans)
# =============================================================================
# Ground-truth plans are canonical (snap_plan: yaw, pitch, forward, right, up; one direction
# per axis, counts merged), so options written in any other shape give the answer away by
# their text, and options that are each one perturbation of the answer make the answer the
# centre of the four. Every option is therefore a canonical plan, and the distractors are
# drawn so that the answer and its distractors are exchangeable: no function of the four
# option texts (length, turns, first action, n-gram typicality, centrality, ...) picks the
# answer more often than chance.
#
# ExchangeableDistractors. States are the canonical ground-truth plans of the corpus, kept
# apart by pool (a split, or train vs held-out, so that "is a training answer" says nothing)
# and by initial-pitch class (what the pitch limit allows depends on it). Plans x != y are
# neighbours with weight s(x, y) = Q(y | x) + Q(x | y), Q the paper's perturbation
# (PerturbationKernel: ceil(0.3 l) positions, replace / remove / insert 0.6 / 0.2 / 0.2, same
# motion category 0.7, then canonicalized). A step from x goes to y with probability
# pi(y) s(x, y) / N(x) (heat bath; never stays), reversible with stationary mu = pi N. A
# question draws a hidden centre c one step from its answer g and its k distractors one step
# from c, independently; a tuple that repeats a plan, or that the caller rejects (renders,
# pixel uniqueness), is redrawn whole. Given c the answer and the distractors are i.i.d.; the
# redraws weight answer g by Z(g), the chance that a tuple drawn from it is all distinct, so
# pi is solved (damped multiplicative fixed point) for mu(g) Z(g) proportional to count(g),
# the number of questions answered by g. Then the four options are exchangeable over the
# pool. (pi stays within a factor e^3 of the answer frequencies; the few states whose
# neighbourhood cannot meet their share stay pinned there, and the solver reports them.)

#: (positive, negative) letters of each canonical axis, in snap_plan's emission order.
CANONICAL_AXES: Tuple[Tuple[str, str], ...] = (("e", "q"), ("r", "f"), ("w", "s"), ("d", "a"), ("y", "h"))
_LETTER_AXIS = {L: (i, +1 if j == 0 else -1) for i, pair in enumerate(CANONICAL_AXES)
                for j, L in enumerate(pair)}


def canonical_counts(letters: Iterable[str], full_turn: int = 12) -> Tuple[int, ...]:
    """Signed steps per canonical axis (yaw, pitch, forward, right, up). Opposite actions
    cancel; yaw is taken modulo a full turn into [-full_turn/2, full_turn/2 - 1], so a half
    turn is six turn_left, the tie snap_plan breaks the same way."""
    c = [0] * len(CANONICAL_AXES)
    for a in letters:
        i, s = _LETTER_AXIS[a]
        c[i] += s
    half = full_turn // 2
    c[0] = ((c[0] + half) % full_turn) - half
    return tuple(c)


def canonical_sequence(counts: Sequence[int]) -> List[str]:
    """Letters of a count vector in canonical order (zero axes dropped)."""
    out: List[str] = []
    for (pos, neg), k in zip(CANONICAL_AXES, counts):
        out += [pos if k > 0 else neg] * abs(int(k))
    return out


def canonicalize(letters: Iterable[str], full_turn: int = 12) -> List[str]:
    """Group into the fixed axis order, merge counts, cancel opposites, drop zero axes."""
    return canonical_sequence(canonical_counts(letters, full_turn))


class PerturbationKernel:
    """Exact distribution of ``canonical_counts(perturb_actions(canonical_sequence(c)))``.

    The edit positions are a uniform k-subset of the sequence, so the letters they hold are
    multivariate-hypergeometric; each edited position changes the counts independently by
    its letter's edit distribution (replace in / out of category, remove, insert -- where an
    insertion lands does not change the counts). Convolving those gives the outcome
    distribution exactly; results are cached per count vector.
    """

    def __init__(self, ratio: float = 0.3, op_probs: Tuple[float, float, float] = (0.6, 0.2, 0.2),
                 same_category_prob: float = 0.7, full_turn: int = 12):
        self.ratio, self.op_probs, self.same, self.full_turn = ratio, tuple(op_probs), same_category_prob, full_turn
        dim = len(CANONICAL_AXES)
        self._zero = (0,) * dim

        def unit(L: str) -> Tuple[int, ...]:
            i, s = _LETTER_AXIS[L]
            v = [0] * dim
            v[i] = s
            return tuple(v)

        vocab = TRANSLATION_LETTERS + ROTATION_LETTERS
        self._effect: Dict[str, Dict[Tuple[int, ...], float]] = {}
        for L in vocab:
            d: Dict[Tuple[int, ...], float] = {}
            neg = tuple(-x for x in unit(L))
            same, other = ((TRANSLATION_LETTERS, ROTATION_LETTERS) if L in TRANSLATION_LETTERS
                           else (ROTATION_LETTERS, TRANSLATION_LETTERS))
            others = [a for a in same if a != L]
            for group, p in ((others, op_probs[0] * same_category_prob), (other, op_probs[0] * (1 - same_category_prob))):
                for a in group:
                    key = self._add(neg, unit(a))
                    d[key] = d.get(key, 0.0) + p / len(group)
            d[neg] = d.get(neg, 0.0) + op_probs[1]
            for a in vocab:
                d[unit(a)] = d.get(unit(a), 0.0) + op_probs[2] / len(vocab)
            self._effect[L] = d
        self._pow: Dict[Tuple[str, int], Dict[Tuple[int, ...], float]] = {}
        self._cache: Dict[Tuple[int, ...], Dict[Tuple[int, ...], float]] = {}

    @staticmethod
    def _add(a: Sequence[int], b: Sequence[int]) -> Tuple[int, ...]:
        return tuple(x + y for x, y in zip(a, b))

    def _conv(self, a: Dict, b: Dict) -> Dict:
        out: Dict[Tuple[int, ...], float] = {}
        for k1, p1 in a.items():
            for k2, p2 in b.items():
                k = self._add(k1, k2)
                out[k] = out.get(k, 0.0) + p1 * p2
        return out

    def _power(self, L: str, m: int) -> Dict:
        if (L, m) not in self._pow:
            self._pow[(L, m)] = {self._zero: 1.0} if m == 0 else self._conv(self._power(L, m - 1), self._effect[L])
        return self._pow[(L, m)]

    def _norm(self, c: Sequence[int]) -> Tuple[int, ...]:
        half = self.full_turn // 2
        return (((c[0] + half) % self.full_turn) - half,) + tuple(c[1:])

    def distribution(self, c: Tuple[int, ...]) -> Dict[Tuple[int, ...], float]:
        c = tuple(int(x) for x in c)
        if c in self._cache:
            return self._cache[c]
        seq = canonical_sequence(c)
        n = len(seq)
        if n == 0:
            self._cache[c] = {c: 1.0}
            return self._cache[c]
        k = min(n, max(1, math.ceil(round(self.ratio * n, 9))))
        comp: Dict[str, int] = {}
        for a in seq:
            comp[a] = comp.get(a, 0) + 1
        letters = sorted(comp)
        total = math.comb(n, k)
        out: Dict[Tuple[int, ...], float] = {}

        def rec(i: int, left: int, picks: List[int]) -> None:
            if i == len(letters):
                if left:
                    return
                p = 1.0
                for L, m in zip(letters, picks):
                    p *= math.comb(comp[L], m)
                p /= total
                dist = {self._zero: 1.0}
                for L, m in zip(letters, picks):
                    if m:
                        dist = self._conv(dist, self._power(L, m))
                for delta, q in dist.items():
                    y = self._norm(self._add(c, delta))
                    out[y] = out.get(y, 0.0) + p * q
                return
            for m in range(min(comp[letters[i]], left) + 1):
                rec(i + 1, left - m, picks + [m])

        rec(0, k, [])
        self._cache[c] = out
        return out


def _distinct_draw_prob(p: Sequence[np.ndarray], k: int) -> np.ndarray:
    """P(k i.i.d. draws are pairwise distinct) from power sums p[j-1] = sum_i q_i^j of the
    allowed outcomes: k! e_k, e_k by Newton's identities."""
    e = [np.ones_like(p[0])]
    for m in range(1, k + 1):
        acc = np.zeros_like(p[0])
        for i in range(1, m + 1):
            acc = acc + ((-1) ** (i - 1)) * e[m - i] * p[i - 1]
        e.append(acc / m)
    return math.factorial(k) * e[k]


class _PlanChain:
    """Heat-bath step on one pool's ground-truth plans (see the section note)."""

    def __init__(self, plans: Sequence[Tuple[int, ...]], kernel: PerturbationKernel, k: int):
        cnt: Dict[Tuple[int, ...], int] = {}
        for c in plans:
            cnt[c] = cnt.get(c, 0) + 1
        self.states: List[Tuple[int, ...]] = sorted(cnt)
        self.index = {c: i for i, c in enumerate(self.states)}
        self.count = np.array([cnt[c] for c in self.states], dtype=np.float64)
        self.k = k
        n = len(self.states)
        sym: Dict[Tuple[int, int], float] = {}
        for i, x in enumerate(self.states):
            for y, p in kernel.distribution(x).items():
                j = self.index.get(y)
                if j is None or j == i or p <= 0.0:
                    continue
                sym[(i, j)] = sym.get((i, j), 0.0) + p
                sym[(j, i)] = sym.get((j, i), 0.0) + p
        edges = sorted(sym)
        self.row = np.array([e[0] for e in edges], dtype=np.int64)
        self.col = np.array([e[1] for e in edges], dtype=np.int64)
        self.s = np.array([sym[e] for e in edges], dtype=np.float64)
        pos = {e: t for t, e in enumerate(edges)}
        self.rev = np.array([pos[(j, i)] for i, j in edges], dtype=np.int64)
        self.indptr = np.searchsorted(self.row, np.arange(n + 1))
        self.degree = np.diff(self.indptr)

    def _kernel(self, pi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n = len(self.states)
        w = pi[self.col] * self.s
        N = np.bincount(self.row, weights=w, minlength=n)
        return w / np.where(N[self.row] > 0, N[self.row], 1.0), N

    def _distinct(self, K: np.ndarray) -> np.ndarray:
        """Z(g): one tuple drawn from g has k distractors distinct from each other and g."""
        n = len(self.states)
        sums = [np.bincount(self.row, weights=K ** j, minlength=n) for j in range(1, self.k + 1)]
        x = K[self.rev]                     # K(g | c) for the edge g -> c
        c = self.col
        p = [sums[j - 1][c] - x ** j for j in range(1, self.k + 1)]
        return np.bincount(self.row, weights=K * _distinct_draw_prob(p, self.k), minlength=n)

    def solve(self, iters: int = 1000, tol: float = 2e-3, damping: float = 0.25, step_clip: float = 0.5,
              bound: float = 3.0) -> Dict[str, Any]:
        """Damped multiplicative fixed point for mu(g) Z(g) proportional to count(g), with
        log(pi / pi0) kept within +-``bound`` of the answer frequencies pi0. Unbounded, the
        iteration runs into degenerate solutions (a few hub plans with pi e^50 times their
        share and Z near 0, i.e. their own questions never draw a distinct tuple); a state
        whose neighbourhood cannot meet its share stays pinned at the bound instead."""
        n = len(self.states)
        pi0 = self.count / max(self.count.sum(), 1.0)
        lp = np.zeros(n)
        dev, it, pinned, logr = 0.0, 0, np.zeros(n, dtype=bool), np.zeros(n)

        def evaluate(lp: np.ndarray):
            pi = pi0 * np.exp(lp)
            pi /= pi.sum()
            K, N = self._kernel(pi)
            Z = self._distinct(K)
            mu = pi * N
            ok = (self.degree > 0) & (mu * Z > 1e-300)
            logr = np.zeros(n)
            if ok.any():
                logr[ok] = np.log(self.count[ok]) - np.log(mu[ok] * Z[ok])
                logr[ok] -= np.average(logr[ok], weights=self.count[ok])
            return pi, K, Z, ok, logr

        for it in range(1, iters + 1):
            pi, K, Z, ok, logr = evaluate(lp)
            pinned = ((lp >= bound - 1e-9) & (logr > 0)) | ((lp <= -bound + 1e-9) & (logr < 0))
            free = ok & ~pinned
            dev = float(np.abs(logr[free]).max()) if free.any() else 0.0
            if dev < tol:
                break
            lp = lp + damping * np.clip(logr, -step_clip, step_clip)
            lp = np.clip(lp - np.average(lp, weights=self.count), -bound, bound)
        pi, K, Z, ok, logr = evaluate(lp)
        self.pi, self.K, self.Z = pi, K, Z
        self.cum = np.zeros_like(K)
        for i in range(n):
            a, b = self.indptr[i], self.indptr[i + 1]
            self.cum[a:b] = np.cumsum(K[a:b])
        w = self.count / self.count.sum()
        off = ~ok | (np.abs(logr) > 0.1)
        return {"questions": int(self.count.sum()), "states": n, "edges": int(len(self.s)),
                "isolated_states": int((self.degree == 0).sum()), "iterations": it,
                "max_abs_log_residual_free": round(dev, 4), "pinned_states": int(pinned.sum()),
                "questions_off_target": int(self.count[off].sum()),
                "log_weight_range": [round(float(lp.min()), 3), round(float(lp.max()), 3)],
                "distinct_tuple_prob_mean": round(float((w * Z).sum()), 4)}

    def step(self, i: int, rng: random.Random) -> int:
        a, b = self.indptr[i], self.indptr[i + 1]
        if a == b:
            return i
        u = rng.random() * self.cum[b - 1]
        t = a + int(np.searchsorted(self.cum[a:b], u, side="left"))
        return int(self.col[min(t, b - 1)])


class ExchangeableDistractors:
    """Distractor plans exchangeable with the answer, from the paper's perturbation (see the
    section note). ``plans`` are ``(canonical counts, initial pitch in degrees, pool)``, one
    per question; pitch classes are multiples of ``step_r``, and a class with fewer than
    ``min_class`` questions in its pool joins the nearest larger one (a distractor must then
    also keep the question's own pitch within the limit)."""

    def __init__(self, plans: Sequence[Tuple[Sequence[int], float, str]], kernel: PerturbationKernel, *,
                 k: int = 3, min_class: int = 100, pitch_limit_deg: float = 60.0, step_r: float = 30.0,
                 iters: int = 1000, tol: float = 2e-3, bound: float = 3.0):
        self.k, self.pitch_limit, self.step_r = k, pitch_limit_deg, step_r
        rows = [(tuple(int(x) for x in c), self.pitch_class(p0), str(pool)) for c, p0, pool in plans]
        sizes: Dict[Tuple[str, int], int] = {}
        for _, pc, pool in rows:
            sizes[(pool, pc)] = sizes.get((pool, pc), 0) + 1
        self.class_map: Dict[Tuple[str, int], int] = {}
        for pool in sorted({p for p, _ in sizes}):
            here = {pc: n for (p, pc), n in sizes.items() if p == pool}
            big = [pc for pc, n in here.items() if n >= min_class] or [max(here, key=here.get)]
            for pc in here:
                self.class_map[(pool, pc)] = pc if pc in big else min(big, key=lambda b: (abs(b - pc), abs(b)))
        self.chains: Dict[Tuple[str, int], _PlanChain] = {}
        self.report: Dict[str, Any] = {}
        for key in sorted(set((pool, pc) for (pool, _), pc in self.class_map.items())):
            pool, pc = key
            members = [c for c, q, p in rows if p == pool and self.class_map[(p, q)] == pc]
            chain = _PlanChain(members, kernel, k)
            self.report[f"{pool}:{pc:+d}"] = chain.solve(iters=iters, tol=tol, bound=bound)
            self.chains[key] = chain

    def pitch_class(self, p0: float) -> int:
        return int(round(float(p0) / self.step_r) * self.step_r)

    def pitch_ok(self, c: Sequence[int], p0: float) -> bool:
        return abs(self.pitch_class(p0) + self.step_r * c[1]) <= self.pitch_limit + 1e-6

    def sample(self, gt: Sequence[int], p0: float, pool: str, rng: random.Random, *, max_tuples: int = 300,
               accept: Optional[Callable[[List[Tuple[int, ...]]], Optional[Any]]] = None):
        """Draw ``(centre, distractors, accept(distractors), tuples_tried)``, or None when the
        answer is not a state or ``max_tuples`` tuples were all rejected."""
        gt = tuple(int(x) for x in gt)
        key = (str(pool), self.class_map.get((str(pool), self.pitch_class(p0))))
        chain = self.chains.get(key)
        if chain is None or gt not in chain.index or chain.degree[chain.index[gt]] == 0:
            return None
        g = chain.index[gt]
        for t in range(1, max_tuples + 1):
            c = chain.step(g, rng)
            ds = [chain.states[chain.step(c, rng)] for _ in range(self.k)]
            if len({gt, *ds}) != self.k + 1 or not all(self.pitch_ok(d, p0) for d in ds):
                continue
            out = accept(ds) if accept is not None else ds
            if out is not None:
                return chain.states[c], ds, out, t
        return None

    def neighbours(self, gt: Sequence[int], p0: float, pool: str) -> List[Tuple[int, ...]]:
        """The answer's pool states by decreasing perturbation weight s(answer, .) (fallback)."""
        gt = tuple(int(x) for x in gt)
        chain = self.chains.get((str(pool), self.class_map.get((str(pool), self.pitch_class(p0)))))
        if chain is None:
            return []
        if gt not in chain.index:
            return [c for c in chain.states if c != gt and self.pitch_ok(c, p0)]
        g = chain.index[gt]
        a, b = chain.indptr[g], chain.indptr[g + 1]
        near = [chain.states[j] for _, j in sorted(zip(-chain.s[a:b], chain.col[a:b]))]
        seen = set(near) | {gt}
        rest = [c for c in chain.states if c not in seen]
        return [c for c in near + rest if self.pitch_ok(c, p0)]


# =============================================================================
# Rows (ScanNet row schema; poses stay in the corpus's world frame)
# =============================================================================
def _names(letters: Sequence[str]) -> List[str]:
    return [LETTER_NAMES[a] for a in letters]


def _step_text(x: float) -> str:
    return str(round(float(x), 2))


def p2v_prompt(step_t: float, step_r: float, letters: Sequence[str]) -> str:
    return (
        "Given the initial view <image> and a top-down reference <image>, after you execute the "
        f"following action sequence (translation step = {_step_text(step_t)} m; rotation step = "
        f"{float(step_r)} degrees per step):\n{MOVEMENT_PROMPT}\n[{', '.join(_names(letters))}]\n"
        "which of the following images corresponds to the result?\n"
        "A. <image>\nB. <image>\nC. <image>\nD. <image>\n"
    )


def v2p_prompt(step_t: float, step_r: float, option_letters: Dict[str, Sequence[str]]) -> str:
    lines = [
        "Given the initial view <image> and a top-down reference <image>, which action sequence "
        "will reach the target view <image>?",
        f"(Action semantics: translation step = {_step_text(step_t)} m; rotation step = "
        f"{float(step_r)} degrees per step.)",
        MOVEMENT_PROMPT,
    ]
    lines += [f"{L}. [{', '.join(_names(option_letters[L]))}]" for L in OPTION_LETTERS]
    return "\n".join(lines) + "\n"


def ivp_prompt() -> str:
    return ("Given the initial view <image> and a top-down reference <image>, estimate the target "
            "view's 6-DoF pose relative to the world. " + MOVEMENT_PROMPT)


def build_rows(*, scene_id: str, sample_id: str, init_path: str, top_down: Dict[str, Any],
               option_paths: Sequence[str], option_c2w: Sequence[np.ndarray],
               option_letters: Dict[str, Sequence[str]], gt_letter: str, init_c2w: np.ndarray,
               K: Sequence[Sequence[float]], meta: Dict[str, Any],
               ivp_gt_extra: Dict[str, Any],
               ivp_gt_answer: Optional[Any] = None) -> Dict[str, Dict[str, Any]]:
    """One P2V, V2P and IVP row for a question, matching the ScanNet rows.

    ``ivp_gt_answer`` replaces the default ``{"pose_c2w": ..., **ivp_gt_extra}`` IVP answer
    (the ViewSuite ScanNet rows carry the 6-DoF ``[tx, ty, tz, rx, ry, rz]`` list).
    """
    gi = OPTION_LETTERS.index(gt_letter)
    K = [list(map(float, r)) for r in K]

    def detail(path: str, c2w: np.ndarray) -> Dict[str, Any]:
        return {"path": path, "c2w_extrinsics": np.asarray(c2w).tolist(), "c2w_intrinsics": K}

    init = detail(init_path, init_c2w)
    target = detail(option_paths[gi], option_c2w[gi])
    td = dict(top_down)
    gt_letters = list(option_letters[gt_letter])
    base_meta = {
        **meta,
        "gt_label": gt_letter,
        "gt_action_seq_letters": gt_letters,
        "gt_action_seq_names": _names(gt_letters),
        "option_action_seq_letters": {L: list(option_letters[L]) for L in OPTION_LETTERS},
        "option_action_seq_names": {L: _names(option_letters[L]) for L in OPTION_LETTERS},
    }
    step_t, step_r = meta["step_translation_m"], meta["step_rotation_deg"]
    p2v = {
        "scene_id": scene_id, "sample_id": sample_id,
        "prompt": p2v_prompt(step_t, step_r, gt_letters),
        "image_path": [init_path, td["path"], *option_paths],
        "image_detail": {"init_view": init, "top_down_view": td,
                         **{f"view_{i}": detail(option_paths[i], option_c2w[i]) for i in range(4)},
                         "target_view": target},
        "gt_answer": gt_letter, "meta": base_meta,
    }
    v2p = {
        "scene_id": scene_id, "sample_id": sample_id,
        "prompt": v2p_prompt(step_t, step_r, option_letters),
        "image_path": [init_path, td["path"], option_paths[gi]],
        "image_detail": {"init_view": init, "top_down_view": td, "target_view": target},
        "gt_answer": gt_letter, "meta": base_meta,
    }
    ivp = {
        "scene_id": scene_id, "sample_id": sample_id,
        "prompt": ivp_prompt(),
        "image_path": [init_path, td["path"], option_paths[gi]],
        "image_detail": {"init_view": init, "top_down_view": td, "target_view": target},
        "gt_answer": (ivp_gt_answer if ivp_gt_answer is not None
                      else {"pose_c2w": np.asarray(option_c2w[gi]).tolist(), **ivp_gt_extra}),
        "meta": {k: v for k, v in base_meta.items()
                 if not k.startswith("option_") and k != "gt_label"},
        "gt_action_seq": gt_letters,
    }
    return {"p2v": p2v, "v2p": v2p, "ivp": ivp}


# =============================================================================
# Splits, top-downs and summaries from an existing corpus
# =============================================================================
def read_source_corpus(src_root: str | Path, splits: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """Per scene of an existing corpus: its split, top-down detail and row meta.

    The new corpus keeps the source corpus's scene split (so train/test stay disjoint the
    way they were), its reviewed top-down images, and each scene's translation step;
    ``camera_c2w`` lists the scene's initial and target cameras and ``option_c2w`` its
    P2V option cameras (pose-keyframe walks).
    """
    src_root = Path(src_root)
    scenes: Dict[str, Dict[str, Any]] = {}
    for split in splits:
        path = src_root / f"{TASK_FILES['ivp']}_{split}.jsonl"
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            sid = row["scene_id"]
            if sid in scenes:
                scenes[sid]["camera_c2w"] += [row["image_detail"][k]["c2w_extrinsics"]
                                              for k in ("init_view", "target_view")
                                              if k in row["image_detail"]]
                continue
            td = row["image_detail"]["top_down_view"]
            scenes[sid] = {
                "split": split,
                "top_down_src": str((src_root / td["path"]).resolve()),
                "top_down_c2w": td["c2w_extrinsics"],
                "top_down_K": td.get("c2w_intrinsics"),
                "K": row["image_detail"]["init_view"].get("c2w_intrinsics"),
                "step_translation_m": float((row.get("meta") or {}).get("step_translation_m", 0.5)),
                # initial and target cameras of every row: real capture poses (initial) and
                # poses a few lattice steps from real ones (target)
                "camera_c2w": [row["image_detail"][k]["c2w_extrinsics"]
                               for k in ("init_view", "target_view") if k in row["image_detail"]],
                "option_c2w": [],
            }
        # every MCQ option camera too (P2V rows list all four)
        p2v = src_root / f"{TASK_FILES['p2v']}_{split}.jsonl"
        if p2v.exists():
            for line in open(p2v, encoding="utf-8"):
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["scene_id"] in scenes:
                    det = row["image_detail"]
                    scenes[row["scene_id"]]["option_c2w"] += [det[k]["c2w_extrinsics"] for k in sorted(det)
                                                              if k.startswith("view_")]
    return scenes


def read_source_samples(src_root: str | Path, scene: str, split: str) -> Dict[str, Any]:
    """:func:`read_source_corpus`'s per-scene record for a scene whose sample directories the
    released corpus ships but which no split file lists, read from the samples' ``meta.json``
    (initial camera, the four option cameras with ``gt_index`` marking the target, top-down
    camera and intrinsics). For a listed scene the two readers give the same cameras.

    Raises ``ValueError`` when the scene has no sample (nothing to walk between).
    """
    scene_dir = Path(src_root) / scene
    cams: List[Any] = []
    opts: List[Any] = []
    top_down: Optional[Dict[str, Any]] = None
    K, step_t = None, 0.5
    for meta_path in sorted(scene_dir.glob("sample_*/meta.json")):
        m = json.loads(meta_path.read_text(encoding="utf-8"))
        options = m["options"]
        cams += [m["initial"]["pose_c2w"], options[int(m["gt_index"])]["pose_c2w"]]
        opts += [o["pose_c2w"] for o in options]
        top_down = top_down or m["top_down"]
        K = K if K is not None else m["initial"].get("intrinsics")
        step_t = float((m.get("vm_kwargs") or {}).get("step_translation", step_t))
    if not cams or top_down is None:
        raise ValueError(f"{scene}: no released sample under {scene_dir}")
    return {
        "split": split,
        "top_down_src": str((scene_dir / "top_down_view.png").resolve()),
        "top_down_c2w": top_down["pose_c2w"],
        "top_down_K": top_down.get("intrinsics"),
        "K": K,
        "step_translation_m": step_t,
        "camera_c2w": cams,
        "option_c2w": opts,
    }


def summarize_pairs(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Distance statistics of generated pairs, in the shape of :data:`SCANNET_REFERENCE`."""
    if not records:
        return {"n": 0}
    d = np.array([r["d"] for r in records])
    edges = SCANNET_REFERENCE["d_hist_edges"]
    lens: Dict[int, int] = {}
    for r in records:
        lens[len(r["gt_seq"])] = lens.get(len(r["gt_seq"]), 0) + 1
    return {
        "n": len(records), "d_mean": round(float(d.mean()), 2), "d_median": round(float(np.median(d)), 2),
        "frac_d_lt_2": round(float((d < 2).mean()), 3), "frac_d_lt_3": round(float((d < 3).mean()), 3),
        "d_hist_edges": edges, "d_hist": (np.histogram(d, bins=edges)[0] / len(d)).round(3).tolist(),
        "pos_steps_mean": round(float(np.mean([r["pos_steps"] for r in records])), 2),
        "rot_deg_mean": round(float(np.mean([r["rot_deg"] for r in records])), 1),
        "plan_len_hist": dict(sorted(lens.items())),
    }


def ivp_rows_stats(rows: Sequence[Dict[str, Any]], step_t: float = 0.5, step_r: float = 30.0,
                   short_long_cut: float = 3.0) -> Dict[str, Any]:
    """Paper App. A.5-style statistics of one split, from its IVP rows (any corpus).

    d is the unified view distance between the initial and target c2w; Short is d < 3,
    Long d >= 3. "Solvable by submitting the initial pose" uses the inclusive success
    rule (<= 0.5 m and <= 30 deg) with a 1e-6 guard, and, as ``..._exact``, bare float
    comparisons (the paper's 12/530 count is of this kind: half of the on-boundary pairs
    land a rounding error outside).
    """
    if not rows:
        return {"n": 0}
    d, pos, rot, dz, lens = [], [], [], [], {}
    acts: Dict[str, int] = {}
    solv = solv_exact = 0
    scenes = set()
    for r in rows:
        det = r["image_detail"]
        a = np.asarray(det["init_view"]["c2w_extrinsics"], dtype=np.float64)
        b = np.asarray(det["target_view"]["c2w_extrinsics"], dtype=np.float64)
        dd, dp, dr = view_distance(a, b, step_t, step_r)
        d.append(dd), pos.append(dp), rot.append(dr), dz.append(abs(a[2, 3] - b[2, 3]))
        solv += int(dp <= step_t + 1e-6 and dr <= step_r + 1e-6)
        solv_exact += int(dp <= step_t and dr <= step_r)
        seq = r.get("gt_action_seq") or (r.get("meta") or {}).get("gt_action_seq_letters") or []
        lens[len(seq)] = lens.get(len(seq), 0) + 1
        for x in seq:
            acts[x] = acts.get(x, 0) + 1
        scenes.add(r["scene_id"])
    d, pos, rot, dz = map(np.asarray, (d, pos, rot, dz))
    n = len(rows)
    edges = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10]
    total_acts = max(1, sum(acts.values()))
    names = dict(LETTER_NAMES, t="rotate_ccw", g="rotate_cw")
    return {
        "n": n, "scenes": len(scenes),
        "d_mean": round(float(d.mean()), 3), "d_median": round(float(np.median(d)), 3),
        "d_min": round(float(d.min()), 3), "d_max": round(float(d.max()), 3),
        "short_d_lt_3": int((d < short_long_cut).sum()), "long_d_ge_3": int((d >= short_long_cut).sum()),
        "d_hist_edges": edges, "d_hist": np.histogram(d, bins=edges)[0].tolist(),
        "pos_m_mean": round(float(pos.mean()), 3), "rot_deg_mean": round(float(rot.mean()), 2),
        "gt_len_mean": round(float(sum(k * v for k, v in lens.items()) / n), 3),
        "gt_len_hist": {int(k): v for k, v in sorted(lens.items())},
        "action_freq": {names.get(k, k): v for k, v in sorted(acts.items(), key=lambda kv: -kv[1])},
        "action_share": {names.get(k, k): round(v / total_acts, 4)
                         for k, v in sorted(acts.items(), key=lambda kv: -kv[1])},
        "height_diff_ge_0.25m_share": round(float((dz >= 0.25).mean()), 4),
        "height_diff_mean_m": round(float(dz.mean()), 3),
        "solvable_by_init_inclusive": solv, "solvable_by_init_inclusive_frac": round(solv / n, 4),
        "solvable_by_init_exact": solv_exact, "solvable_by_init_exact_frac": round(solv_exact / n, 4),
    }
