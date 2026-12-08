"""Generate a corpus with ScanNet's view-pair construction (AI2-THOR, Habitat-GS, ScanNet).

    python -m view_agent.envs._common.data_processing.generate_view_pairs --corpus ai2thor \
        --src_root data/viewagent15k_ai2thor_old \
        --out_root data/viewagent15k_ai2thor --gpus 0,1,2,3 --workers 16

    # ViewSuite-5K rebuilt to the paper's App. A.3 recipe at 256 px in the default action space:
    python -m view_agent.envs._common.data_processing.generate_view_pairs --corpus scannet \
        --profile paper --src_root <viewsuite15k-habitat> --out_root <out dir> \
        --gpus 0,1,2,3 --workers 12
    # then canonical, exchangeable P2V / V2P distractors for it (same pairs and IVP rows):
    ... --profile paper --src_root <viewsuite15k-habitat> --out_root <out dir> \
        --stage reoptions --gpus 0,1,2,3 --workers 8

    # A larger corpus on the same recipe (examples/build_data_scannet/run_50k.sh): per-scene
    # splits and pair counts from a scene plan, other walks (seed, walks per scene), and no
    # pair identical to one of the benchmark's:
    ... --profile paper --src_root <viewsuite15k-habitat> --scene_plan <plan.json> \
        --exclude_corpus <benchmark> --seed 1 --walks_per_scene 20 --out_root <out dir> ...

Run it in the corpus's own Python environment (the AI2-THOR one for ``ai2thor``, the
``habitat-gs`` one for ``habitat_gs``, the ``habitat`` one for ``scannet``). ``--src_root``
is the corpus being replaced: its scene split, reviewed top-down views and per-scene
translation steps are kept.

Two recipes, chosen by ``--profile`` (or the individual flags):

legacy (default)
    Greedy plan with a 0.01-per-step penalty, at most 6 rotation steps per axis;
    distractors are *other questions'* ground-truth plans replayed from this question's
    initial view (stages ``pairs`` -> ``options`` -> ``merge``).
``paper`` (``paper_ai2thor``: the same recipe for AI2-THOR)
    Paper App. A.3 / Table 9: gap mixture 0.3 / 0.5 / 0.2 (the 0.2 branch over the
    complement), target snapping on the lattice anchored at the initial pose with rotation
    axes first and at most 12 rotation / 10 translation steps per axis, the exact
    minimiser of the unified distance on each axis; pairs whose snapped target equals the
    initial pose, lies strictly inside the 0.5 m / 30 deg success threshold, or needs a
    full axis maximum are discarded; plan length 2..10 (what the released ViewSuite-5K
    has: min d = 1.41, max length 10); K = 3 distractors per pair by perturbing the
    ground-truth sequence at ceil(0.3 l) positions (replace / remove / insert 0.6 / 0.2 /
    0.2, same motion category 0.7), each rendered and rejected when its mean pixel
    difference from any existing option is below 0.02, 20 attempts per distractor, 20
    sampling attempts per pair. 256 px renders with the env's calibration K scaled by 0.5;
    paper frame filters (void > 0.7, pixel std < 10). Per-scene counts follow the source
    corpus. Stages ``scenes`` -> ``merge`` (one pass per scene: pairs, distractors, rows).

Stages (``--stage all`` runs every stage of the recipe; each scene shard is written once,
so an interrupted run resumes where it stopped):

``calibrate``
    No rendering. Samples pairs on a few scenes for several ``--gap_scales`` and prints
    their view-distance statistics next to the source corpus's, to choose ``--gap_scale``.
``pairs`` (legacy)
    Per scene: simulate walks, sample frame pairs with ScanNet's gap mixture, snap the
    initial camera, plan toward the target frame, execute the plan, gate poses and renders.
    Writes the initial and target images and ``_shards/pairs/<scene>.json``.
``options`` (legacy)
    Per scene: three distractors per question from other questions' plans in the same
    split, replayed from its initial view; option images; P2V / V2P / IVP rows.
``scenes`` (perturb recipe)
    Per scene: top-down re-render, walks, pairs, perturbation distractors and rows in one
    pass, until the scene's target count (plus a small surplus) is reached.
``merge``
    Rows -> ``<task>_<split>.jsonl``. The perturb recipe trims each scene to its target
    count, fills a split's shortfall from other scenes' surplus, deletes unused sample
    directories, and writes ``dataset_manifest.json`` with the configuration, rejection
    counters and per-split statistics next to the source corpus's. With
    ``--exclude_corpus`` a generated pair whose initial and target cameras both equal one
    of that corpus's pairs (same scene, 1e-6) is skipped before the trim and counted.
``reoptions`` (perturb recipe, after ``merge``)
    Redraws the three distractors of every P2V / V2P question so that options cannot be
    told apart by their text: every option is a canonical plan and the answer is
    exchangeable with its distractors (view_pairs.ExchangeableDistractors -- the paper's
    perturbation, symmetrized, over the corpus's ground-truth plans, through a hidden
    centre). Pairs, answers, answer slots, IVP rows (byte-identical) and the initial /
    target / top-down images stay; only distractor images, option poses, option texts and
    the V2P prompt change. Per-scene records go to ``_shards/reoptions/``, the shared
    sampler to ``_shards/reoptions_sampler.pkl``; the stage then rewrites the P2V / V2P
    files and the manifest. Files are replaced through a rename, never truncated in place.
"""
from __future__ import annotations

import argparse
import collections
import importlib
import json
import math
import multiprocessing as mp
import os
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from view_agent.envs._common.corpus_schema import ACTION_SPACE_VERSION_KEY, DEFAULT_ACTION_SPACE_VERSION, MOVEMENT_FLAG_KEY
from view_agent.envs._common.data_processing.view_pairs import (
    LETTER_NAMES, OPTION_LETTERS, SCANNET_REFERENCE, TASK_FILES, ExchangeableDistractors, PerturbationKernel,
    WalkConfig, build_rows, camera_pitch_deg, canonical_counts, canonical_sequence, greedy_plan,
    image_difference, ivp_rows_stats, mean_pixel_difference, perturbation_distractors, pick_distractors,
    pitch_path_ok, read_source_corpus, read_source_samples, replay, sample_frame_pair, snap_plan,
    summarize_pairs, v2p_prompt, view_distance, within,
)

CORPUS_MODULES = {
    "ai2thor": "view_agent.envs.ai2thor._common.data_processing.generate_data",
    "habitat_gs": "view_agent.envs.habitat_gs._common.data_processing.generate_data",
    # Same corpus, rasterized by gsplat from precomputed walks: the fork's renderer returns
    # black frames on some hosts without erroring.
    "habitat_gs_splat": "view_agent.envs.habitat_gs._common.data_processing.generate_data_gsplat",
    # ScanNet: real mesh and real rendering, walk path built from the released corpus's own
    # camera positions because a Detour navmesh cannot be built from the scans.
    "scannet": "view_agent.envs.scannet._common.data_processing.generate_data",
    # AI2-THOR in the right-handed Z-up world of the ScanNet corpus (paper_ai2thor profile).
    "ai2thor_zup": "view_agent.envs.ai2thor._common.data_processing.generate_data_zup",
}
SPLITS = {"ai2thor": ("train", "eval", "test"), "habitat_gs": ("train", "eval", "test"),
          "habitat_gs_splat": ("train", "eval", "test"),
          "scannet": ("train", "dev", "test"), "ai2thor_zup": ("train", "dev", "test")}
AXIS_NAMES = ("yaw", "pitch", "forward", "right", "up")


@dataclass
class GenConfig:
    corpus: str
    src_root: str
    out_root: str
    profile: str = "legacy"
    samples_per_scene: int = 15
    gap_scale: float = 1.0
    #: Draw the gap mixture's 0.2 branch from the gaps outside [50, 300] (paper's
    #: "complement") instead of from every gap.
    gap_complement: bool = False
    walks_per_scene: int = 4
    goals_per_walk: int = 6
    plan_len_min: int = 2
    plan_len_max: int = 10
    #: "greedy": legacy greedy_plan (0.01-per-step penalty, commit only on improvement);
    #: "paper": snap_plan (exact per-axis argmin, pitch clamp respected, beyond-limit flag).
    planner: str = "greedy"
    #: Per-axis step caps handed to the planner. The legacy defaults reproduce PLAN_AXES;
    #: the paper uses 12 rotation / 10 translation. A long-horizon variant raises the
    #: translation cap, since 10 steps is only 5 m and a ProcTHOR house is 15-20 m across.
    plan_max_rot_steps: int = 6
    plan_max_trans_steps: int = 10
    #: Paper planner: drop pairs where an axis wanted its full step cap (target at or past
    #: what the per-axis maxima allow).
    drop_beyond_limit: bool = True
    #: Pairs strictly inside the IVP success threshold (1 step, 30 degrees) are questions
    #: answered by not moving and are dropped; pairs exactly on it are kept (paper App. A.3,
    #: A.5: "no pair starts strictly inside the success threshold").
    degenerate_pos_steps: float = 1.0
    degenerate_rot_deg: float = 30.0
    #: Legacy pool distractors: two options this close would both be correct.
    option_pos_steps: float = 1.0
    option_rot_deg: float = 30.0
    pixel_tau: float = 0.02
    #: "small": legacy 64x64 bilinear thumbnail difference; "full": rendered resolution.
    pixel_tau_mode: str = "small"
    num_distractors: int = 3
    #: "pool": other questions' GT plans (legacy); "perturb": paper's perturbations of the
    #: question's own GT plan.
    distractor_mode: str = "pool"
    perturb_ratio: float = 0.3
    perturb_op_probs: Tuple[float, float, float] = (0.6, 0.2, 0.2)
    same_category_prob: float = 0.7
    attempts_per_distractor: int = 20
    #: Perturb recipe, stage ``reoptions``: "exchangeable_canonical" redraws the three P2V /
    #: V2P distractors of every question as canonical plans exchangeable with the answer
    #: (view_pairs.ExchangeableDistractors: the paper's perturbation, symmetrized, over the
    #: corpus's ground-truth plans; hidden centre; tuples rejected whole), keeping the pairs,
    #: answers, IVP rows and the initial / target / top-down images. "raw_perturb": the
    #: scenes stage's perturbations as drawn (not canonical).
    options_method: str = "raw_perturb"
    #: Where distractor plans come from: "train_heldout" -- training questions from training
    #: answers, dev and test questions from dev + test answers (so being a training answer
    #: says nothing); "split" -- each split from its own answers.
    option_pools: str = "train_heldout"
    #: Initial-pitch classes with fewer questions than this join the nearest larger class.
    option_min_class: int = 100
    #: Option tuples tried per question before the nearest-neighbour fallback.
    max_tuples: int = 300
    #: Legacy: the scene's attempt budget is samples_per_scene * attempts_per_sample.
    attempts_per_sample: int = 40
    #: Perturb recipe: frame-pair draws per pair slot (paper "sampling attempts per pair");
    #: a slot that exhausts them is abandoned, and at most max_slots_factor * goal slots
    #: are opened per scene.
    attempts_per_pair: int = 20
    max_slots_factor: float = 3.0
    #: Perturb recipe: per-scene target counts (from the source corpus) and the surplus
    #: generated on top so a split can be filled when some scene falls short.
    scene_targets: Dict[str, int] = field(default_factory=dict)
    #: Perturb recipe, stage ``merge``: a corpus whose pairs this one must not repeat (a
    #: generated pair with both cameras equal to one of its pairs is skipped).
    exclude_corpus: str = ""
    surplus_frac: float = 0.15
    surplus_min: int = 2
    min_init_separation_frames: int = 30
    seed: int = 0
    generator_tag: str = "view_pairs_v2"
    walk: WalkConfig = field(default_factory=WalkConfig)
    #: Corpus-module constants to override, e.g. {"FOV_DEG": 60.0, "EYE_HEIGHT_M": 1.2}.
    #: Workers are spawned, so the parent cannot reach them by mutating the module; the
    #: overrides travel inside this config and are applied when the worker imports it.
    corpus_overrides: Dict[str, Any] = field(default_factory=dict)


#: ``--profile`` presets: GenConfig fields, plus ``corpus_overrides`` for the corpus module.
PROFILES: Dict[str, Dict[str, Any]] = {
    "legacy": {},
    "paper": {
        "planner": "paper", "plan_max_rot_steps": 12, "plan_max_trans_steps": 10,
        "plan_len_min": 2, "plan_len_max": 10, "drop_beyond_limit": True,
        "gap_complement": True, "distractor_mode": "perturb", "num_distractors": 3,
        "perturb_ratio": 0.3, "perturb_op_probs": (0.6, 0.2, 0.2), "same_category_prob": 0.7,
        "pixel_tau": 0.02, "pixel_tau_mode": "full", "attempts_per_distractor": 20,
        "attempts_per_pair": 20, "generator_tag": "viewsuite_paper",
        "options_method": "exchangeable_canonical", "option_pools": "train_heldout",
        "option_min_class": 100, "max_tuples": 300,
        # Simulated capture: two ~1,650-frame videos per scene (a ScanNet capture's mean
        # length) easing between the released corpus's cameras (every initial, target and
        # option view of the scene, roll dropped), so views look where the capture looked.
        # Calibrated (stage calibrate, 24 scenes x 40 pairs) against the released
        # ViewSuite-5K: d mean 3.64 (released 3.83 all / 3.71 test), d < 3 36.2% (32.3% /
        # 35.3%), rotation 84 deg (85.6), |dz| >= 0.25 m 23.5% (24.6-26.8%).
        "gap_scale": 3.0, "walks_per_scene": 2, "goals_per_walk": 30,
        "walk": {"glance_yaw_amp_deg": (20.0, 10.0), "pitch_amp_deg": (12.0, 6.0),
                 "pitch_clip_deg": (-60.0, 45.0), "height_amp_m": (0.1, 0.05),
                 "pause_sweep_deg": (30.0, 90.0), "max_turn_rate_dps": 90.0},
        "corpus_overrides": {
            "WIDTH": 256, "HEIGHT": 256, "K_MODE": "calibration", "PITCH_LIMIT_DEG": 60.0,
            "MAX_VOID_FRAC": 0.7, "MIN_IMAGE_STD": 10.0, "MIN_IMAGE_MEAN": None,
            "MAX_DOMINANT_PIXEL_FRAC": None, "MIN_EDGE_DENSITY": None,
            "WALK_MODE": "poses", "WALK_KEYFRAMES": "all_views", "WALK_MAX_FRAMES": 1650,
        },
    },
}
# AI2-THOR (paper App. F.1) on the same recipe: 120 iTHOR scenes, 84 / 18 / 18 scene-disjoint
# splits from --scene_split, walks on the reachable grid (no capture videos), the earlier AI2-THOR
# corpus's blank-surface image gates next to the paper's pixel-std gate, no depth/void gate.
PROFILES["paper_ai2thor"] = {
    **{k: v for k, v in PROFILES["paper"].items() if k not in ("corpus_overrides", "generator_tag")},
    "generator_tag": "viewsuite_paper_ai2thor",
    "walks_per_scene": 4, "goals_per_walk": 12,
    # Plan length calibrated to the paper's AI2-THOR test (Table 31: mean 4.25 actions, Short = <= 2):
    # iTHOR rooms are small, and ScanNet's 2..10 band with its frame gap gave far longer plans.
    "plan_len_max": 6, "gap_scale": 0.75,
    # Grid walks keep the camera at one eye height, so the walk itself supplies the vertical
    # variety (WalkConfig's default sway, not the reduced one of ScanNet's pose walks).
    "walk": {**PROFILES["paper"]["walk"], "height_amp_m": (0.22, 0.09)},
    "corpus_overrides": {"WIDTH": 256, "HEIGHT": 256, "PITCH_LIMIT_DEG": 60.0},
}
#: Split totals the paper profile matches (paper App. A.1: 3,419 / 378 / 530 pairs).
PAPER_SPLIT_TOTALS = {"train": 3419, "dev": 378, "test": 530}


# ----------------------------------------------------------------------------- paths

def _plan_axes(cfg: "GenConfig") -> Tuple[Tuple[str, str, int], ...]:
    """Planner axes with this run's per-axis caps: (yaw, pitch, forward, strafe, vertical)."""
    r, t = int(cfg.plan_max_rot_steps), int(cfg.plan_max_trans_steps)
    return (("e", "q", r), ("r", "f", r), ("w", "s", t), ("d", "a", t), ("y", "h", t))


def _shard(cfg: GenConfig, stage: str, scene: str) -> Path:
    return Path(cfg.out_root) / "_shards" / stage / f"{scene}.json"


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def _corpus(cfg: GenConfig):
    mod = importlib.import_module(CORPUS_MODULES[cfg.corpus])
    for name, value in (cfg.corpus_overrides or {}).items():
        if not hasattr(mod, name):
            raise KeyError(f"{CORPUS_MODULES[cfg.corpus]} has no constant {name!r}; "
                           f"known: {sorted(k for k in vars(mod) if k.isupper())}")
        setattr(mod, name, value)
    if "WIDTH" in (cfg.corpus_overrides or {}) and "HEIGHT" not in cfg.corpus_overrides:
        setattr(mod, "HEIGHT", cfg.corpus_overrides["WIDTH"])
    return mod


def _save_png(img: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(img)[..., :3].astype(np.uint8)).save(path)


# ----------------------------------------------------------------------------- pairs
def _draw_pair(handle: Any, cfg: GenConfig, rng: random.Random, walks: List[list],
               used: List[Tuple[int, int]], counts: Dict[str, int]) -> Optional[Dict[str, Any]]:
    """One frame-pair draw through every geometric filter, or None (reason counted).

    Paper planner order: snapped target equal to the initial pose, beyond the per-axis
    maxima, strictly inside the success threshold; then the plan-length band and the
    corpus's pose gate.
    """
    counts["attempts"] += 1
    wi = rng.randrange(len(walks))
    walk = walks[wi]
    pair = sample_frame_pair(rng, len(walk), cfg.gap_scale, complement=cfg.gap_complement)
    if pair is None:
        counts["no_pair"] += 1
        return None
    fi, ft = pair
    if any(w == wi and abs(f - fi) < cfg.min_init_separation_frames for w, f in used):
        counts["no_pair"] += 1
        return None
    init = handle.vm_from_frame(walk[fi])
    if not handle.pose_ok(init):
        counts["init_pose"] += 1
        return None
    goal_c2w = handle.c2w_of_frame(walk[ft])
    axis_steps: Optional[List[int]] = None
    if cfg.planner == "paper":
        plan, axis_steps, at_limit = snap_plan(init, goal_c2w, handle.step_t, handle.step_r,
                                               axes=_plan_axes(cfg),
                                               pitch_limit_deg=getattr(handle, "pitch_limit", None))
        if not plan:
            counts["identity"] += 1
            return None
        if at_limit and cfg.drop_beyond_limit:
            counts["beyond_limit"] += 1
            return None
    elif cfg.planner == "greedy":
        plan = greedy_plan(init, goal_c2w, handle.step_t, handle.step_r, axes=_plan_axes(cfg))
    else:
        raise ValueError(f"unknown planner {cfg.planner!r}")
    target = replay(init, plan)
    init_c2w, target_c2w = init.get_pose(mode="c2w"), target.get_pose(mode="c2w")
    if within(init_c2w, target_c2w, cfg.degenerate_pos_steps * handle.step_t, cfg.degenerate_rot_deg):
        counts["degenerate"] += 1
        return None
    if not (cfg.plan_len_min <= len(plan) <= cfg.plan_len_max):
        counts["plan_len"] += 1
        return None
    if not handle.pose_ok(target):
        counts["target_pose"] += 1
        return None
    d, dpos, drot = view_distance(init_c2w, target_c2w, handle.step_t, handle.step_r)
    world_up = getattr(sys.modules.get(type(handle).__module__), "WORLD_UP_AXIS", "Z")
    up = 2 if str(world_up).upper() == "Z" else 1
    rec = {"walk": wi, "frames": [fi, ft], "frame_gap": abs(ft - fi), "gt_seq": plan,
           "init_c2w": init_c2w.tolist(), "target_c2w": target_c2w.tolist(),
           "d": d, "pos_m": dpos, "pos_steps": dpos / handle.step_t, "rot_deg": drot,
           "dz": abs(float(init_c2w[up, 3] - target_c2w[up, 3]))}
    if axis_steps is not None:
        rec["axis_steps"] = dict(zip(AXIS_NAMES, axis_steps))
    return {"rec": rec, "init": init, "target": target}


_PAIR_COUNTERS = ("attempts", "no_pair", "init_pose", "identity", "beyond_limit", "degenerate",
                  "plan_len", "target_pose", "init_image", "target_image", "distractors", "kept")


def _sample_pairs(handle: Any, cfg: GenConfig, rng: random.Random, walks: List[list], n: int,
                  gap_scale: float, render: bool, out_dir: Optional[Path] = None,
                  scene: str = "") -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    counts = {k: 0 for k in _PAIR_COUNTERS}
    records: List[Dict[str, Any]] = []
    used: List[Tuple[int, int]] = []
    walks = [w for w in walks if len(w) >= 2]
    if not walks:
        return records, counts
    if gap_scale != cfg.gap_scale:
        cfg = replace(cfg, gap_scale=gap_scale)
    while len(records) < n and counts["attempts"] < n * cfg.attempts_per_sample:
        drawn = _draw_pair(handle, cfg, rng, walks, used, counts)
        if drawn is None:
            continue
        rec, init, target = drawn["rec"], drawn["init"], drawn["target"]
        if render:
            init_img = handle.render(init)
            if not handle.image_ok(init_img):
                counts["init_image"] += 1
                continue
            target_img = handle.render(target)
            if not handle.image_ok(target_img):
                counts["target_image"] += 1
                continue
            k = len(records)
            rec["sample_id"] = f"{scene}_sample_{k}"
            rec["dir"] = f"{scene}/sample_{k:03d}"
            sample_dir = out_dir / rec["dir"]
            _save_png(init_img, sample_dir / "initial_view.png")
            _save_png(target_img, sample_dir / "_target.png")
        used.append((rec["walk"], rec["frames"][0]))
        records.append(rec)
        counts["kept"] += 1
    return records, counts


def _pairs_job(job: Tuple[GenConfig, str, Dict[str, Any], int]) -> Tuple[str, str]:
    cfg, scene, info, gpu = job
    shard = _shard(cfg, "pairs", scene)
    if shard.exists():
        return scene, "skipped"
    t0 = time.time()
    rng = random.Random(f"{cfg.seed}:pairs:{scene}")
    try:
        handle = _corpus(cfg).open_scene(scene, info, gpu)
    except Exception as exc:  # unusable scene (no mesh, too few camera points, ...)
        return scene, f"ERROR {type(exc).__name__}: {exc}"
    try:
        walks = handle.walks(rng, cfg.walk, cfg.walks_per_scene, cfg.goals_per_walk)
        records, counts = _sample_pairs(handle, cfg, rng, walks, cfg.samples_per_scene, cfg.gap_scale,
                                        render=True, out_dir=Path(cfg.out_root), scene=scene)
    except Exception as exc:  # one bad scene must not kill the run
        return scene, f"ERROR {type(exc).__name__}: {exc}"
    finally:
        handle.close()
    _write_json(shard, {"scene_id": scene, "split": info["split"], "step_t": handle.step_t,
                        "step_r": handle.step_r, "pitch_limit": handle.pitch_limit,
                        "K": handle.K, "walk_frames": [len(w) for w in walks],
                        "samples": records, "counts": counts})
    return scene, f"{counts['kept']} pairs / {counts['attempts']} attempts, {time.time() - t0:.0f}s"


def _calibrate_job(job: Tuple[GenConfig, str, Dict[str, Any], int, Sequence[float], int]):
    cfg, scene, info, gpu, gap_scales, n = job
    handle = _corpus(cfg).open_scene(scene, info, gpu)
    try:
        rng = random.Random(f"{cfg.seed}:calibrate:{scene}")
        walks = handle.walks(rng, cfg.walk, cfg.walks_per_scene, cfg.goals_per_walk)
        out = {}
        for gs in gap_scales:
            recs, counts = _sample_pairs(handle, cfg, random.Random(f"{cfg.seed}:{scene}:{gs}"),
                                         walks, n, gs, render=False)
            out[gs] = (recs, counts)
        return scene, out
    finally:
        handle.close()


# ----------------------------------------------------------------------------- options (legacy)
def _options_job(job: Tuple[GenConfig, str, Dict[str, Any], int, List[Tuple[str, List[str]]]]) -> Tuple[str, str]:
    cfg, scene, info, gpu, pool = job
    shard = _shard(cfg, "options", scene)
    if shard.exists():
        return scene, "skipped"
    pairs = json.loads(_shard(cfg, "pairs", scene).read_text())
    out_root = Path(cfg.out_root)
    t0 = time.time()
    rng = random.Random(f"{cfg.seed}:options:{scene}")

    td_rel = f"{scene}/top_down_view.png"
    (out_root / scene).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(info["top_down_src"], out_root / td_rel)
    top_down = {"path": td_rel, "c2w_extrinsics": info["top_down_c2w"],
                "c2w_intrinsics": info["top_down_K"] or pairs["K"]}
    K = info["K"] or pairs["K"]

    corpus = _corpus(cfg)
    try:
        handle = corpus.open_scene(scene, info, gpu)
    except Exception as exc:  # unusable scene (no mesh, too few camera points, ...)
        return scene, f"ERROR {type(exc).__name__}: {exc}"
    rows: List[Dict[str, Any]] = []
    kept: List[Dict[str, Any]] = []
    dropped = 0
    try:
        for s in pairs["samples"]:
            sample_dir = out_root / s["dir"]
            init = handle.vm_from_c2w(np.asarray(s["init_c2w"]))
            gt_vm = replay(init, s["gt_seq"])
            gt_img = np.asarray(Image.open(sample_dir / "_target.png").convert("RGB"))
            options: List[Tuple[Any, np.ndarray]] = [(gt_vm, gt_img)]

            def try_candidate(seq: Sequence[str]) -> Optional[Tuple[Any, np.ndarray]]:
                vm = replay(init, seq)
                if not handle.pose_ok(vm):
                    return None
                c2w = vm.get_pose(mode="c2w")
                if any(within(c2w, o.get_pose(mode="c2w"), cfg.option_pos_steps * handle.step_t,
                              cfg.option_rot_deg) for o, _ in options):
                    return None
                img = handle.render(vm)
                if not handle.image_ok(img):
                    return None
                if min(image_difference(img, oimg) for _, oimg in options) < cfg.pixel_tau:
                    return None
                options.append((vm, img))
                return vm, img

            candidates = [(sid, seq) for sid, seq in pool if sid != s["sample_id"]]
            chosen = pick_distractors(s["gt_seq"], candidates, try_candidate, rng, k=cfg.num_distractors)
            if len(chosen) < cfg.num_distractors:
                dropped += 1
                shutil.rmtree(sample_dir, ignore_errors=True)
                continue

            entries = [(None, list(s["gt_seq"]), gt_vm, gt_img)] + [
                (src, seq, vm, img) for src, seq, (vm, img) in chosen]
            order = list(range(len(entries)))
            rng.shuffle(order)
            gt_letter = OPTION_LETTERS[order.index(0)]
            option_paths, option_c2w, option_letters, sources = [], [], {}, {}
            for slot, idx in enumerate(order):
                src, seq, vm, img = entries[idx]
                rel = f"{s['dir']}/option_{slot:03d}.png"
                _save_png(img, out_root / rel)
                option_paths.append(rel)
                option_c2w.append(vm.get_pose(mode="c2w"))
                option_letters[OPTION_LETTERS[slot]] = seq
                if src is not None:
                    sources[OPTION_LETTERS[slot]] = src
            (sample_dir / "_target.png").unlink(missing_ok=True)

            meta = {
                "step_translation_m": handle.step_t,
                "step_rotation_deg": handle.step_r,
                "pitch_limit_deg": handle.pitch_limit,
                MOVEMENT_FLAG_KEY: True,
                ACTION_SPACE_VERSION_KEY: DEFAULT_ACTION_SPACE_VERSION,
                "world_up_axis": corpus.WORLD_UP_AXIS,
                "generator": cfg.generator_tag,
                "view_pair": {"frame_gap": s["frame_gap"], "unified_distance": round(s["d"], 4),
                              "pos_m": round(s["pos_m"], 4), "rot_deg": round(s["rot_deg"], 3)},
                "distractor_sources": sources,
            }
            rows.append(build_rows(
                scene_id=scene, sample_id=s["sample_id"], init_path=f"{s['dir']}/initial_view.png",
                top_down=top_down, option_paths=option_paths, option_c2w=option_c2w,
                option_letters=option_letters, gt_letter=gt_letter,
                init_c2w=np.asarray(s["init_c2w"]), K=K, meta=meta,
                ivp_gt_extra=handle.ivp_gt_extra(gt_vm),
            ))
            kept.append(s)
    except Exception as exc:
        return scene, f"ERROR {type(exc).__name__}: {exc}"
    finally:
        handle.close()
    _write_json(shard, {"scene_id": scene, "split": info["split"], "rows": rows, "kept": kept,
                        "dropped": dropped})
    return scene, f"{len(rows)} questions ({dropped} dropped), {time.time() - t0:.0f}s"


# ----------------------------------------------------------------------------- scenes (perturb)
def _scene_goal(cfg: GenConfig, target: int) -> int:
    return target + max(cfg.surplus_min, int(math.ceil(cfg.surplus_frac * target)))


def _pixel_diff(cfg: GenConfig, a: np.ndarray, b: np.ndarray) -> float:
    return mean_pixel_difference(a, b) if cfg.pixel_tau_mode == "full" else image_difference(a, b)


def _scene_job(job: Tuple[GenConfig, str, Dict[str, Any], int, int]) -> Tuple[str, str]:
    """Pairs, perturbation distractors and rows for one scene, in one pass."""
    cfg, scene, info, gpu, target = job
    shard = _shard(cfg, "scenes", scene)
    if shard.exists():
        return scene, "skipped"
    goal = _scene_goal(cfg, target)
    t0 = time.time()
    rng = random.Random(f"{cfg.seed}:scene:{scene}")
    out_root = Path(cfg.out_root)
    corpus = _corpus(cfg)
    try:
        handle = corpus.open_scene(scene, info, gpu)
    except Exception as exc:  # unusable scene (no mesh, too few camera points, ...)
        _write_json(shard, {"scene_id": scene, "split": info["split"], "target": target, "goal": goal,
                            "rows": [], "error": f"{type(exc).__name__}: {exc}"})
        return scene, f"ERROR {type(exc).__name__}: {exc}"
    counts = {k: 0 for k in _PAIR_COUNTERS}
    counts.update(slots=0, failed_slots=0)
    rejects = collections.Counter()
    rows: List[Dict[str, Any]] = []
    try:
        td_img, td_c2w, td_K = handle.render_top_down()
        td_rel = f"{scene}/top_down_view.png"
        _save_png(td_img, out_root / td_rel)
        top_down = {"path": td_rel, "c2w_extrinsics": np.asarray(td_c2w).tolist(),
                    "c2w_intrinsics": np.asarray(td_K).tolist()}
        td_metrics = handle.image_metrics(td_img)

        walks = [w for w in handle.walks(rng, cfg.walk, cfg.walks_per_scene, cfg.goals_per_walk) if len(w) >= 2]
        used: List[Tuple[int, int]] = []
        max_slots = int(math.ceil(cfg.max_slots_factor * goal))
        while walks and len(rows) < goal and counts["slots"] < max_slots:
            counts["slots"] += 1
            for _attempt in range(cfg.attempts_per_pair):
                drawn = _draw_pair(handle, cfg, rng, walks, used, counts)
                if drawn is None:
                    continue
                rec, init, gt_vm = drawn["rec"], drawn["init"], drawn["target"]
                init_img = handle.render(init)
                if not handle.image_ok(init_img):
                    counts["init_image"] += 1
                    continue
                init_q = handle.image_metrics(init_img)
                gt_img = handle.render(gt_vm)
                if not handle.image_ok(gt_img):
                    counts["target_image"] += 1
                    continue
                gt_q = handle.image_metrics(gt_img)
                options: List[Tuple[Any, np.ndarray]] = [(gt_vm, gt_img)]

                def try_candidate(seq: Sequence[str]) -> Optional[Tuple[Any, np.ndarray]]:
                    pitch_limit = getattr(handle, "pitch_limit", None)
                    if pitch_limit is not None and not pitch_path_ok(init, seq, pitch_limit):
                        rejects["pitch_limit"] += 1
                        return None
                    vm = replay(init, seq)
                    if not handle.pose_ok(vm):
                        rejects["pose"] += 1
                        return None
                    img = handle.render(vm)
                    if not handle.image_ok(img):
                        rejects["image"] += 1
                        return None
                    if min(_pixel_diff(cfg, img, oimg) for _, oimg in options) < cfg.pixel_tau:
                        rejects["pixel_tau"] += 1
                        return None
                    options.append((vm, img))
                    return vm, img

                chosen = perturbation_distractors(
                    rec["gt_seq"], rng, try_candidate, k=cfg.num_distractors,
                    attempts_per_distractor=cfg.attempts_per_distractor, ratio=cfg.perturb_ratio,
                    op_probs=tuple(cfg.perturb_op_probs), same_category_prob=cfg.same_category_prob)
                if len(chosen) < cfg.num_distractors:
                    counts["distractors"] += 1
                    continue

                k = len(rows)
                sample_dir_rel = f"{scene}/sample_{k:03d}"
                sample_id = f"{scene}_sample_{k:03d}"
                entries = [(list(rec["gt_seq"]), None, gt_vm, gt_img)] + [
                    (seq, ops, vm, img) for seq, ops, (vm, img) in chosen]
                order = list(range(len(entries)))
                rng.shuffle(order)
                gt_letter = OPTION_LETTERS[order.index(0)]
                option_paths, option_c2w, option_letters, option_ops = [], [], {}, {}
                for slot, idx in enumerate(order):
                    seq, ops, vm, img = entries[idx]
                    rel = f"{sample_dir_rel}/option_{slot:03d}.png"
                    _save_png(img, out_root / rel)
                    option_paths.append(rel)
                    option_c2w.append(vm.get_pose(mode="c2w"))
                    option_letters[OPTION_LETTERS[slot]] = seq
                    if ops is not None:
                        option_ops[OPTION_LETTERS[slot]] = [list(o) for o in ops]
                _save_png(init_img, out_root / sample_dir_rel / "initial_view.png")
                meta = {
                    "step_translation_m": handle.step_t,
                    "step_rotation_deg": handle.step_r,
                    "pitch_limit_deg": handle.pitch_limit,
                    MOVEMENT_FLAG_KEY: True,
                    ACTION_SPACE_VERSION_KEY: DEFAULT_ACTION_SPACE_VERSION,
                    "world_up_axis": corpus.WORLD_UP_AXIS,
                    "render_size": [int(getattr(handle, "width", 0)), int(getattr(handle, "height", 0))],
                    "generator": cfg.generator_tag,
                    "view_pair": {"walk": rec["walk"], "frames": rec["frames"], "frame_gap": rec["frame_gap"],
                                  "unified_distance": round(rec["d"], 4), "pos_m": round(rec["pos_m"], 4),
                                  "rot_deg": round(rec["rot_deg"], 3), "axis_steps": rec.get("axis_steps")},
                    "distractor_ops": option_ops,
                    "image_quality": {"init": init_q, "target": gt_q},
                }
                gt_answer = handle.ivp_gt_answer(gt_vm) if hasattr(handle, "ivp_gt_answer") else None
                row = build_rows(
                    scene_id=scene, sample_id=sample_id, init_path=f"{sample_dir_rel}/initial_view.png",
                    top_down=top_down, option_paths=option_paths, option_c2w=option_c2w,
                    option_letters=option_letters, gt_letter=gt_letter,
                    init_c2w=np.asarray(rec["init_c2w"]), K=handle.K, meta=meta,
                    ivp_gt_extra=handle.ivp_gt_extra(gt_vm), ivp_gt_answer=gt_answer)
                for task_row in row.values():
                    task_row[ACTION_SPACE_VERSION_KEY] = DEFAULT_ACTION_SPACE_VERSION
                rec["sample_id"], rec["dir"] = sample_id, sample_dir_rel
                rows.append({"rec": rec, "rows": row})
                used.append((rec["walk"], rec["frames"][0]))
                counts["kept"] += 1
                break
            else:
                counts["failed_slots"] += 1
    except Exception as exc:  # one bad scene must not kill the run
        import traceback
        traceback.print_exc()
        return scene, f"ERROR {type(exc).__name__}: {exc}"
    finally:
        handle.close()
    _write_json(shard, {"scene_id": scene, "split": info["split"], "target": target, "goal": goal,
                        "top_down": top_down, "top_down_quality": td_metrics,
                        "walk_frames": [len(w) for w in walks], "counts": counts,
                        "distractor_rejects": dict(rejects), "rows": rows,
                        "seconds": round(time.time() - t0, 1)})
    return scene, (f"{len(rows)}/{goal} pairs (target {target}), {counts['attempts']} draws, "
                   f"{counts['failed_slots']} failed slots, {time.time() - t0:.0f}s")


# ----------------------------------------------------------------------------- reoptions (perturb)
#: GenConfig fields of the reoptions stage, recorded in the manifest's config.
_OPTION_CONFIG_FIELDS = ("options_method", "option_pools", "option_min_class", "max_tuples",
                         "perturb_ratio", "perturb_op_probs", "same_category_prob", "pixel_tau",
                         "pixel_tau_mode", "num_distractors", "seed")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _atomic_write_text(path: Path, text: str) -> None:
    """Write through a temporary file and rename, so a hard-linked or concurrently read
    file is replaced, never truncated in place."""
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _save_png_atomic(img: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    Image.fromarray(np.asarray(img)[..., :3].astype(np.uint8)).save(tmp, format="PNG")
    os.replace(tmp, path)


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _option_pool(cfg: GenConfig, split: str) -> str:
    if cfg.option_pools == "split":
        return split
    if cfg.option_pools == "train_heldout":
        return "train" if split == "train" else "heldout"
    raise ValueError(f"unknown option_pools {cfg.option_pools!r}")


def _pitch_limit(cfg: GenConfig) -> float:
    return float((cfg.corpus_overrides or {}).get("PITCH_LIMIT_DEG", 60.0))


def _reoption_sample(cfg: GenConfig, handle: Any, sampler: ExchangeableDistractors, split: str,
                     row: Dict[str, Any], out_root: Path, rejects: collections.Counter) -> Dict[str, Any]:
    """New distractors for one P2V row: renders the option images, returns the record."""
    m, det = row["meta"], row["image_detail"]
    gt_label = m["gt_label"]
    gi = OPTION_LETTERS.index(gt_label)
    gt_seq = list(m["gt_action_seq_letters"])
    gt = canonical_counts(gt_seq)
    if canonical_sequence(gt) != gt_seq:
        raise ValueError(f"{row['sample_id']}: answer {gt_seq} is not canonical")
    init_c2w = np.asarray(det["init_view"]["c2w_extrinsics"], dtype=np.float64)
    init_vm = handle.vm_from_c2w(init_c2w)
    p0 = camera_pitch_deg(init_c2w)
    with Image.open(out_root / det[f"view_{gi}"]["path"]) as im:
        gt_img = np.asarray(im.convert("RGB"))
    rng = random.Random(f"{cfg.seed}:reoptions:{row['sample_id']}")
    pool = _option_pool(cfg, split)
    cache: Dict[Tuple[int, ...], Optional[Tuple[Any, np.ndarray]]] = {}

    def render(c: Tuple[int, ...]) -> Optional[Tuple[Any, np.ndarray]]:
        if c not in cache:
            seq, out = canonical_sequence(c), None
            if not pitch_path_ok(init_vm, seq, handle.pitch_limit):
                rejects["pitch_limit"] += 1
            else:
                vm = replay(init_vm, seq)
                if not handle.pose_ok(vm):
                    rejects["pose"] += 1
                else:
                    img = handle.render(vm)
                    if not handle.image_ok(img):  # reads the void fraction of this render
                        rejects["image"] += 1
                    else:
                        out = (vm, img)
            cache[c] = out
        return cache[c]

    def accept(ds: List[Tuple[int, ...]]) -> Optional[List[Tuple[Any, np.ndarray]]]:
        outs = []
        for d in ds:
            o = render(d)
            if o is None:
                rejects["tuple_render"] += 1
                return None
            outs.append(o)
        imgs = [gt_img] + [o[1] for o in outs]
        for i in range(len(imgs)):
            for j in range(i + 1, len(imgs)):
                if _pixel_diff(cfg, imgs[i], imgs[j]) < cfg.pixel_tau:
                    rejects["tuple_pixel_tau"] += 1
                    return None
        return outs

    res = sampler.sample(gt, p0, pool, rng, max_tuples=cfg.max_tuples, accept=accept)
    fallback = None
    if res is not None:
        centre, ds, outs, tries = res
    else:
        # Answer not a state (its class is too thin) or every tuple rejected: nearest pool
        # plans by perturbation weight, accepted one at a time. Counted in the manifest.
        fallback, centre, tries = "nearest_neighbours", None, cfg.max_tuples
        chosen: List[Tuple[Tuple[int, ...], Tuple[Any, np.ndarray]]] = []
        for c in sampler.neighbours(gt, p0, pool):
            o = render(c)
            if o is None or min(_pixel_diff(cfg, o[1], im) for im in [gt_img] + [x[1] for _, x in chosen]) < cfg.pixel_tau:
                continue
            chosen.append((c, o))
            if len(chosen) == cfg.num_distractors:
                break
        if len(chosen) < cfg.num_distractors:
            raise RuntimeError(f"{row['sample_id']}: only {len(chosen)} valid distractors in pool {pool}")
        ds, outs = [c for c, _ in chosen], [o for _, o in chosen]
    slots = [i for i in range(len(OPTION_LETTERS)) if i != gi]
    order = list(range(len(ds)))
    rng.shuffle(order)
    options, c2ws, counts = {gt_label: gt_seq}, {}, {}
    for slot, idx in zip(slots, order):
        L = OPTION_LETTERS[slot]
        vm, img = outs[idx]
        _save_png_atomic(img, out_root / det[f"view_{slot}"]["path"])
        options[L] = canonical_sequence(ds[idx])
        counts[L] = list(ds[idx])
        c2ws[L] = np.asarray(vm.get_pose(mode="c2w")).tolist()
    return {"sample_id": row["sample_id"], "split": split, "pool": pool,
            "options": {L: options[L] for L in OPTION_LETTERS}, "c2w": c2ws, "counts": counts,
            "centre": list(centre) if centre is not None else None,
            "construction": {"method": cfg.options_method, "tuples_tried": int(tries), "fallback": fallback}}


def _reoptions_job(job: Tuple[GenConfig, str, Dict[str, Any], int, List[Tuple[str, Dict[str, Any]]], str]) -> Tuple[str, str]:
    cfg, scene, info, gpu, samples, sampler_path = job
    shard = _shard(cfg, "reoptions", scene)
    if shard.exists():
        return scene, "skipped"
    import pickle
    t0 = time.time()
    with open(sampler_path, "rb") as f:
        sampler = pickle.load(f)
    out_root = Path(cfg.out_root)
    corpus = _corpus(cfg)
    try:
        handle = corpus.open_scene(scene, info, gpu)
    except Exception as exc:
        return scene, f"ERROR {type(exc).__name__}: {exc}"  # no shard: the merge refuses
    records: List[Dict[str, Any]] = []
    rejects: collections.Counter = collections.Counter()
    try:
        for split, row in samples:
            records.append(_reoption_sample(cfg, handle, sampler, split, row, out_root, rejects))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return scene, f"ERROR {type(exc).__name__}: {exc}"
    finally:
        handle.close()
    _write_json(shard, {"scene_id": scene, "records": records, "rejects": dict(rejects),
                        "seconds": round(time.time() - t0, 1)})
    fb = sum(r["construction"]["fallback"] is not None for r in records)
    tries = [r["construction"]["tuples_tried"] for r in records]
    return scene, (f"{len(records)} questions, tuples mean {np.mean(tries):.2f} max {max(tries)}, "
                   f"{fb} fallback, {time.time() - t0:.0f}s")


def _apply_option_record(p2v: Dict[str, Any], v2p: Dict[str, Any], rec: Dict[str, Any]) -> None:
    """Rewrite the option fields of one question's P2V and V2P rows from a reoptions record."""
    if not (p2v["sample_id"] == v2p["sample_id"] == rec["sample_id"]):
        raise ValueError(f"misaligned rows: {p2v['sample_id']} / {v2p['sample_id']} / {rec['sample_id']}")
    letters = {L: list(rec["options"][L]) for L in OPTION_LETTERS}
    gt_label = p2v["meta"]["gt_label"]
    if letters[gt_label] != list(p2v["meta"]["gt_action_seq_letters"]):
        raise ValueError(f"{rec['sample_id']}: record changes the answer")
    for r in (p2v, v2p):
        meta: Dict[str, Any] = {}
        for key, val in r["meta"].items():
            if key in ("distractor_ops", "distractor_construction"):
                meta["distractor_construction"] = dict(rec["construction"])
            elif key == "option_action_seq_letters":
                meta[key] = letters
            elif key == "option_action_seq_names":
                meta[key] = {L: [LETTER_NAMES[a] for a in letters[L]] for L in OPTION_LETTERS}
            else:
                meta[key] = val
        meta.setdefault("distractor_construction", dict(rec["construction"]))
        r["meta"] = meta
    for L, c2w in rec["c2w"].items():
        p2v["image_detail"][f"view_{OPTION_LETTERS.index(L)}"]["c2w_extrinsics"] = c2w
    m = v2p["meta"]
    v2p["prompt"] = v2p_prompt(m["step_translation_m"], m["step_rotation_deg"], letters)


def _reoption_records(cfg: GenConfig) -> Tuple[Dict[str, Dict[str, Any]], collections.Counter, Dict[str, str]]:
    recs: Dict[str, Dict[str, Any]] = {}
    rejects: collections.Counter = collections.Counter()
    errors: Dict[str, str] = {}
    root = Path(cfg.out_root) / "_shards" / "reoptions"
    for path in sorted(root.glob("*.json")) if root.exists() else []:
        data = json.loads(path.read_text())
        if data.get("error"):
            errors[data["scene_id"]] = data["error"]
        rejects.update(data.get("rejects", {}))
        for rec in data.get("records", []):
            recs[rec["sample_id"]] = rec
    return recs, rejects, errors


def _reoptions(cfg: GenConfig, scenes: Dict[str, Dict[str, Any]], splits: Sequence[str],
               gpus: List[int], workers: int) -> None:
    """Stage ``reoptions``: new P2V / V2P distractors for every question of an existing
    perturb-recipe corpus (in place under ``out_root``; files are replaced, never rewritten)."""
    import pickle
    if cfg.options_method != "exchangeable_canonical":
        raise SystemExit(f"reoptions needs options_method=exchangeable_canonical, got {cfg.options_method!r}")
    out_root = Path(cfg.out_root)
    rows = {sp: {t: _read_jsonl(out_root / f"{TASK_FILES[t]}_{sp}.jsonl") for t in ("p2v", "v2p", "ivp")}
            for sp in splits}
    sampler_path = out_root / "_shards" / "reoptions_sampler.pkl"
    if sampler_path.exists():
        with open(sampler_path, "rb") as f:
            sampler = pickle.load(f)
    else:
        plans = [(canonical_counts(r["gt_action_seq"]),
                  camera_pitch_deg(np.asarray(r["image_detail"]["init_view"]["c2w_extrinsics"])),
                  _option_pool(cfg, sp)) for sp in splits for r in rows[sp]["ivp"]]
        kernel = PerturbationKernel(cfg.perturb_ratio, tuple(cfg.perturb_op_probs), cfg.same_category_prob)
        t0 = time.time()
        sampler = ExchangeableDistractors(plans, kernel, k=cfg.num_distractors, min_class=cfg.option_min_class,
                                          pitch_limit_deg=_pitch_limit(cfg))
        print(f"[reoptions] sampler over {len(plans)} answers in {time.time() - t0:.0f}s: "
              f"{json.dumps(sampler.report)}", flush=True)
        sampler_path.parent.mkdir(parents=True, exist_ok=True)
        with open(sampler_path, "wb") as f:
            pickle.dump(sampler, f)
    by_scene: Dict[str, List[Tuple[str, Dict[str, Any]]]] = collections.defaultdict(list)
    for sp in splits:
        for r in rows[sp]["p2v"]:
            by_scene[r["scene_id"]].append((sp, r))
    order = sorted(s for s in by_scene if s in scenes)
    jobs = [(cfg, s, scenes[s], gpus[i % len(gpus)], by_scene[s], str(sampler_path)) for i, s in enumerate(order)]
    _run_pool(_reoptions_job, jobs, workers, "reoptions")
    _merge_reoptions(cfg, splits, sampler.report)


def _merge_reoptions(cfg: GenConfig, splits: Sequence[str], sampler_report: Dict[str, Any]) -> None:
    out_root = Path(cfg.out_root)
    recs, rejects, errors = _reoption_records(cfg)
    ivp_paths = {sp: out_root / f"{TASK_FILES['ivp']}_{sp}.jsonl" for sp in splits}
    ivp_sha = {sp: _sha256(p) for sp, p in ivp_paths.items()}
    new_rows: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for sp in splits:
        p2v = _read_jsonl(out_root / f"{TASK_FILES['p2v']}_{sp}.jsonl")
        v2p = _read_jsonl(out_root / f"{TASK_FILES['v2p']}_{sp}.jsonl")
        missing = [r["sample_id"] for r in p2v if r["sample_id"] not in recs]
        if missing:
            raise SystemExit(f"[reoptions] {len(missing)} {sp} questions have no record "
                             f"(e.g. {missing[:3]}); scene errors: {errors}")
        for rp, rv in zip(p2v, v2p):
            _apply_option_record(rp, rv, recs[rp["sample_id"]])
        new_rows[sp] = {"p2v": p2v, "v2p": v2p}
    manifest_path = out_root / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for sp in splits:
        for t in ("p2v", "v2p"):
            _atomic_write_text(out_root / f"{TASK_FILES[t]}_{sp}.jsonl",
                               "".join(json.dumps(r) + "\n" for r in new_rows[sp][t]))
        sp_recs = [recs[r["sample_id"]] for r in new_rows[sp]["p2v"]]
        tries = np.asarray([r["construction"]["tuples_tried"] for r in sp_recs] or [0])
        manifest["splits"][sp]["p2v"] = _mcq_stats(new_rows[sp]["p2v"])
        manifest["splits"][sp]["options"] = {
            "questions": len(sp_recs),
            "fallback": dict(collections.Counter(r["construction"]["fallback"] for r in sp_recs
                                                 if r["construction"]["fallback"])),
            "tuples_tried_mean": round(float(tries.mean()), 3), "tuples_tried_p95": float(np.percentile(tries, 95)),
            "tuples_tried_max": int(tries.max()),
            "distractor_is_pool_answer": 1.0,
        }
    for name in _OPTION_CONFIG_FIELDS:
        manifest.setdefault("config", {})[name] = getattr(cfg, name)
    manifest["options"] = {
        "method": cfg.options_method,
        "summary": ("every option is a canonical plan (axis order yaw, pitch, forward, right, up; "
                    "counts merged, opposites cancelled, zero axes dropped); distractors are the "
                    "paper's perturbation (ceil(0.3 l) positions, replace/remove/insert 0.6/0.2/0.2, "
                    "same category 0.7), symmetrized, over the pool's ground-truth plans, drawn "
                    "through a hidden centre so that answer and distractors are exchangeable; "
                    "tuples with a repeated plan, an invalid render or two options closer than "
                    "pixel_tau are rejected whole"),
        "pools": cfg.option_pools, "sampler": sampler_report, "render_rejects": dict(rejects),
        "scene_errors": errors, "ivp_sha256_unchanged": ivp_sha,
    }
    _atomic_write_text(manifest_path, json.dumps(manifest, indent=2))
    changed = [sp for sp, p in ivp_paths.items() if _sha256(p) != ivp_sha[sp]]
    if changed:
        raise SystemExit(f"[reoptions] IVP rows changed for {changed}")
    for sp in splits:
        o = manifest["splits"][sp]["options"]
        print(f"[reoptions] {sp}: {o['questions']} questions, tuples mean {o['tuples_tried_mean']}, "
              f"fallback {o['fallback']}", flush=True)


# ----------------------------------------------------------------------------- driver
def _run_pool(fn, jobs: List[tuple], workers: int, label: str) -> None:
    if not jobs:
        return
    ctx = mp.get_context("spawn")  # simulators do not survive fork
    with ctx.Pool(processes=max(1, min(workers, len(jobs))), maxtasksperchild=1) as pool:
        for i, (scene, note) in enumerate(pool.imap_unordered(fn, jobs), 1):
            print(f"[{label} {i}/{len(jobs)}] {scene:28s} {note}", flush=True)


def _merge(cfg: GenConfig, scenes: Dict[str, Dict[str, Any]], splits: Sequence[str]) -> Dict[str, Any]:
    out_root = Path(cfg.out_root)
    manifest: Dict[str, Any] = {"config": asdict(cfg), "scannet_reference": SCANNET_REFERENCE, "splits": {}}
    for split in splits:
        split_scenes = sorted(s for s, info in scenes.items() if info["split"] == split)
        files = {t: open(out_root / f"{base}_{split}.jsonl", "w", encoding="utf-8")
                 for t, base in TASK_FILES.items()}
        kept, missing, dropped = [], [], 0
        try:
            for scene in split_scenes:
                shard = _shard(cfg, "options", scene)
                if not shard.exists():
                    missing.append(scene)
                    continue
                data = json.loads(shard.read_text())
                dropped += data["dropped"]
                kept += data["kept"]
                for row in data["rows"]:
                    for t, f in files.items():
                        f.write(json.dumps(row[t]) + "\n")
        finally:
            for f in files.values():
                f.close()
        manifest["splits"][split] = {"scenes": len(split_scenes) - len(missing), "missing_scenes": missing,
                                     "dropped_for_distractors": dropped, **summarize_pairs(kept)}
        print(f"[merge] {split}: {manifest['splits'][split]}")
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def _mcq_stats(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Option-balance checks for the P2V / V2P rows of one split."""
    letters = collections.Counter(r["gt_answer"] for r in rows)
    gt_len, dis_len, ops = [], [], collections.Counter()
    for r in rows:
        m = r["meta"]
        for L, seq in m["option_action_seq_letters"].items():
            (gt_len if L == m["gt_label"] else dis_len).append(len(seq))
        for op_list in (m.get("distractor_ops") or {}).values():
            ops.update(o[0] for o in op_list)
        method = (m.get("distractor_construction") or {}).get("method")
        if method:
            ops[method] += 1
    return {"gt_letter_counts": dict(sorted(letters.items())),
            "gt_seq_len_mean": round(float(np.mean(gt_len)), 3) if gt_len else None,
            "distractor_seq_len_mean": round(float(np.mean(dis_len)), 3) if dis_len else None,
            "distractor_op_counts": dict(ops)}


def _pair_key(scene: str, init_c2w: Any, target_c2w: Any) -> Tuple[Any, ...]:
    """A pair's identity: scene and both cameras, to 1e-6."""
    def cam(c2w: Any) -> Tuple[float, ...]:
        return tuple(float(x) for x in np.round(np.asarray(c2w, dtype=np.float64)[:3, :4].ravel(), 6) + 0.0)
    return (scene, cam(init_c2w), cam(target_c2w))


def _corpus_pair_keys(root: str, splits: Sequence[str]) -> set:
    """Pair keys of every IVP row of an existing corpus (``--exclude_corpus``)."""
    keys = set()
    for split in splits:
        path = Path(root) / f"{TASK_FILES['ivp']}_{split}.jsonl"
        if not path.exists():
            continue
        for row in _read_jsonl(path):
            det = row["image_detail"]
            keys.add(_pair_key(row["scene_id"], det["init_view"]["c2w_extrinsics"],
                               det["target_view"]["c2w_extrinsics"]))
    if not keys:
        raise SystemExit(f"--exclude_corpus {root}: no IVP rows found")
    return keys


def _merge_scenes(cfg: GenConfig, scenes: Dict[str, Dict[str, Any]], splits: Sequence[str],
                  split_totals: Dict[str, int]) -> Dict[str, Any]:
    """Perturb recipe: trim to per-scene targets, fill shortfalls, write JSONL + manifest."""
    out_root = Path(cfg.out_root)
    corpus_mod = _corpus(cfg)
    exclude = _corpus_pair_keys(cfg.exclude_corpus, splits) if cfg.exclude_corpus else set()
    manifest: Dict[str, Any] = {
        "format_version": 1,
        "corpus": {"paper_ai2thor": "ai2thor"}.get(cfg.profile, cfg.corpus),
        "renderer": getattr(corpus_mod, "RENDERER", "habitat-sim"), "profile": cfg.profile,
        ACTION_SPACE_VERSION_KEY: DEFAULT_ACTION_SPACE_VERSION, "source_corpus": str(cfg.src_root),
        "config": asdict(cfg), "splits": {}, "source_reference": {},
    }
    for split in splits:
        split_scenes = sorted(s for s, info in scenes.items() if info["split"] == split)
        shards: Dict[str, Dict[str, Any]] = {}
        missing: List[str] = []
        for scene in split_scenes:
            path = _shard(cfg, "scenes", scene)
            if path.exists():
                shards[scene] = json.loads(path.read_text())
            else:
                missing.append(scene)
        targets = {s: int(cfg.scene_targets.get(s, cfg.samples_per_scene)) for s in split_scenes}
        # generated rows in order, minus pairs the excluded corpus already has
        pools = {s: [r for r in shards.get(s, {}).get("rows", [])
                     if not exclude or _pair_key(s, r["rec"]["init_c2w"], r["rec"]["target_c2w"]) not in exclude]
                 for s in split_scenes}
        excluded = sum(len(shards.get(s, {}).get("rows", [])) - len(pools[s]) for s in split_scenes)
        selected = {s: list(pools[s][:targets[s]]) for s in split_scenes}
        want = int(split_totals.get(split, sum(targets.values())))
        short = want - sum(len(v) for v in selected.values())
        filled: Dict[str, int] = collections.Counter()
        # fill the shortfall from other scenes' surplus, one sample per scene per round
        while short > 0:
            progressed = False
            for s in split_scenes:
                if short <= 0:
                    break
                pool = pools[s]
                if len(selected[s]) < len(pool):
                    selected[s].append(pool[len(selected[s])])
                    filled[s] += 1
                    short -= 1
                    progressed = True
            if not progressed:
                break
        # delete the directories of generated-but-unused samples
        removed = 0
        for s in split_scenes:
            keep = {r["rec"]["dir"] for r in selected[s]}
            for r in shards.get(s, {}).get("rows", []):
                if r["rec"]["dir"] not in keep and (out_root / r["rec"]["dir"]).exists():
                    shutil.rmtree(out_root / r["rec"]["dir"], ignore_errors=True)
                    removed += 1
        task_rows: Dict[str, List[Dict[str, Any]]] = {t: [] for t in TASK_FILES}
        for s in split_scenes:
            for r in selected[s]:
                for t in TASK_FILES:
                    task_rows[t].append(r["rows"][t])
        recs = _reoption_records(cfg)[0]
        for rp, rv in zip(task_rows["p2v"], task_rows["v2p"]):
            if rp["sample_id"] in recs:  # stage reoptions ran: keep its options
                _apply_option_record(rp, rv, recs[rp["sample_id"]])
        for t, base in TASK_FILES.items():
            _atomic_write_text(out_root / f"{base}_{split}.jsonl",
                               "".join(json.dumps(row) + "\n" for row in task_rows[t]))
        counts = collections.Counter()
        rejects = collections.Counter()
        for sh in shards.values():
            counts.update(sh.get("counts", {}))
            rejects.update(sh.get("distractor_rejects", {}))
        per_scene = {s: {"target": targets[s], "generated": len(shards.get(s, {}).get("rows", [])),
                         "selected": len(selected[s])} for s in split_scenes}
        manifest["splits"][split] = {
            "target_pairs": want, "pairs": len(task_rows["ivp"]),
            "scenes": len(split_scenes), "missing_scenes": missing,
            "scene_errors": {s: sh["error"] for s, sh in shards.items() if sh.get("error")},
            "short_scenes": {s: v for s, v in per_scene.items() if v["selected"] < v["target"]},
            "filled_from_surplus": dict(filled), "unused_sample_dirs_removed": removed,
            "excluded_as_in_exclude_corpus": excluded,
            "pair_counters": dict(counts), "distractor_rejects": dict(rejects),
            "ivp": ivp_rows_stats(task_rows["ivp"]),
            "p2v": _mcq_stats(task_rows["p2v"]),
            "per_scene": per_scene,
        }
        src_path = Path(cfg.src_root) / f"{TASK_FILES['ivp']}_{split}.jsonl"
        if Path(cfg.src_root).is_dir() and src_path.exists():
            src_rows = [json.loads(l) for l in open(src_path, encoding="utf-8") if l.strip()]
            manifest["source_reference"][split] = ivp_rows_stats(src_rows)
        s_ = manifest["splits"][split]
        print(f"[merge] {split}: {s_['pairs']}/{want} pairs, d_mean {s_['ivp'].get('d_mean')}, "
              f"short/long {s_['ivp'].get('short_d_lt_3')}/{s_['ivp'].get('long_d_ge_3')}, "
              f"missing {missing}, short scenes {len(s_['short_scenes'])}", flush=True)
    _atomic_write_text(out_root / "dataset_manifest.json", json.dumps(manifest, indent=2))
    return manifest


def _scene_targets(src_root: str, splits: Sequence[str], totals: Dict[str, int],
                   cap: int = 20) -> Dict[str, int]:
    """Per-scene pair counts of the source corpus, topped up (+1 per scene, scenes under
    ``cap`` first in name order) until each split reaches ``totals[split]``."""
    out: Dict[str, int] = {}
    for split in splits:
        path = Path(src_root) / f"{TASK_FILES['ivp']}_{split}.jsonl"
        c = collections.Counter(json.loads(l)["scene_id"] for l in open(path, encoding="utf-8") if l.strip())
        extra = int(totals.get(split, sum(c.values()))) - sum(c.values())
        names = sorted(c)
        while extra > 0:
            grew = False
            for s in names:
                if extra <= 0:
                    break
                if c[s] < cap:
                    c[s] += 1
                    extra -= 1
                    grew = True
            if not grew:
                cap += 1
        out.update(c)
    return out


def _parse_value(raw: str) -> Any:
    if raw.strip().lower() == "none":
        return None
    try:
        return int(raw) if raw.lstrip("-").isdigit() else float(raw)
    except ValueError:
        return raw


def _overrides(args) -> Dict[str, Any]:
    """CLI camera/quality flags as corpus-module constant overrides."""
    named = {
        "WIDTH": args.render_size,
        "FOV_DEG": args.fov_deg,
        "PITCH_LIMIT_DEG": args.pitch_limit_deg,
        "STEP_ROTATION_DEG": args.step_rotation_deg,
        "MIN_EDGE_DENSITY": args.min_edge_density,
        "MIN_IMAGE_STD": args.min_image_std,
        "MIN_IMAGE_MEAN": args.min_image_mean,
        "MAX_DOMINANT_PIXEL_FRAC": args.max_dominant_pixel_frac,
    }
    out: Dict[str, Any] = {k: v for k, v in named.items() if v is not None}
    if args.render_size is not None:
        out["HEIGHT"] = args.render_size
    if args.eye_height_m is not None:
        # AI2-THOR measures the camera from the agent, the other two from the floor
        out["EYE_HEIGHT_M" if args.corpus != "ai2thor" else "EYE_OFFSET_M"] = args.eye_height_m
    for item in args.set:
        if "=" not in item:
            raise SystemExit(f"--set expects NAME=VALUE, got {item!r}")
        name, _, raw = item.partition("=")
        out[name.strip()] = _parse_value(raw)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, choices=sorted(CORPUS_MODULES))
    ap.add_argument("--profile", default="legacy", choices=sorted(PROFILES),
                    help="recipe preset (see the module docstring); explicit flags override it")
    ap.add_argument("--src_root", default="",
                    help="corpus being replaced (scene split, top-down views, per-scene counts)")
    ap.add_argument("--scene_split", default="",
                    help="instead of --src_root: JSON {\"train\": [scenes], \"dev\": [...], \"test\": [...], "
                         "\"pairs_per_scene\": n, \"step_translation_m\": 0.5}")
    ap.add_argument("--scene_plan", default="",
                    help="with --src_root (perturb recipe): JSON {\"scenes\": {scene: {\"split\": s, \"target\": n}}} "
                         "giving every scene of the run its split and pair count; a scene no split file of the "
                         "source lists is read from its sample directories (examples/build_data_scannet/scene_plan.py)")
    ap.add_argument("--exclude_corpus", default="",
                    help="perturb recipe: skip generated pairs identical to one of this corpus's pairs")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--stage", default="all",
                    choices=("calibrate", "pairs", "options", "scenes", "merge", "all", "reoptions"))
    ap.add_argument("--gpus", default="0",
                    help="comma-separated GPU ids to spread workers over (default: 0)")
    ap.add_argument("--workers", type=int, default=8,
                    help="worker processes; each holds one scene on its GPU, so raise this "
                         "with available VRAM and CPU cores (default 8; 96 across 4 large "
                         "cards is what the released data was built with)")
    ap.add_argument("--scenes", default="", help="comma-separated subset (default: all source scenes)")
    ap.add_argument("--samples_per_scene", type=int, default=None)
    ap.add_argument("--gap_scale", type=float, default=None)
    ap.add_argument("--plan_len_min", type=int, default=None)
    ap.add_argument("--plan_len_max", type=int, default=None,
                    help="pairs whose plan is longer than this are dropped")
    ap.add_argument("--plan_max_rot_steps", type=int, default=None)
    ap.add_argument("--plan_max_trans_steps", type=int, default=None)
    ap.add_argument("--split_totals", default="",
                    help="perturb recipe: e.g. train=3419,dev=378,test=530 (paper default); "
                         "per-scene targets follow the source corpus, topped up to these")
    ap.add_argument("--walks_per_scene", type=int, default=None)
    ap.add_argument("--goals_per_walk", type=int, default=None)
    ap.add_argument("--walk_set", action="append", default=[], metavar="NAME=VALUE",
                    help="override a WalkConfig field, repeatable; tuples comma-separated "
                         "(e.g. --walk_set height_amp_m=0.12,0.05 --walk_set crouch_prob=0.2)")
    ap.add_argument("--gap_scales", default="1.0,1.25,1.5,2.0", help="calibrate: values to compare")
    ap.add_argument("--calibrate_scenes", type=int, default=12)
    ap.add_argument("--calibrate_pairs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)

    # Camera and view-quality settings. Each corpus adapter carries a default for these;
    # passing one here overrides it for that run, so a rebuild does not need a code edit.
    cam = ap.add_argument_group("camera and view quality (per-corpus overrides)")
    cam.add_argument("--render_size", type=int, default=None,
                     help="square render size in pixels (corpus constant WIDTH/HEIGHT)")
    cam.add_argument("--fov_deg", type=float, default=None, help="horizontal field of view")
    cam.add_argument("--eye_height_m", type=float, default=None,
                     help="camera height; AI2-THOR calls this EYE_OFFSET_M")
    cam.add_argument("--pitch_limit_deg", type=float, default=None)
    cam.add_argument("--step_rotation_deg", type=float, default=None)
    cam.add_argument("--min_edge_density", type=float, default=None,
                     help="reject a view with fewer edges than this (a blank wall)")
    cam.add_argument("--min_image_std", type=float, default=None)
    cam.add_argument("--min_image_mean", type=float, default=None)
    cam.add_argument("--max_dominant_pixel_frac", type=float, default=None)
    cam.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                     help="override any other corpus constant, repeatable "
                          "(e.g. --set GRID_M=0.5, --set MIN_EDGE_DENSITY=None)")
    args = ap.parse_args()

    preset = dict(PROFILES[args.profile])
    overrides = dict(preset.pop("corpus_overrides", {}))
    overrides.update(_overrides(args))
    fields = dict(preset)
    for name in ("samples_per_scene", "gap_scale", "plan_len_min", "plan_len_max",
                 "plan_max_rot_steps", "plan_max_trans_steps", "walks_per_scene", "goals_per_walk"):
        if getattr(args, name) is not None:
            fields[name] = getattr(args, name)
    walk_fields = dict(fields.pop("walk", {}) or {})
    for item in args.walk_set:
        name, _, raw = item.partition("=")
        vals = [_parse_value(v) for v in raw.split(",")]
        walk_fields[name.strip()] = tuple(vals) if len(vals) > 1 else vals[0]
    fields["walk"] = WalkConfig(**walk_fields)
    cfg = GenConfig(corpus=args.corpus, src_root=args.src_root, out_root=args.out_root,
                    profile=args.profile, seed=args.seed, corpus_overrides=overrides,
                    exclude_corpus=args.exclude_corpus, **fields)
    splits = SPLITS[args.corpus]
    split_totals: Dict[str, int] = {}
    if args.scene_plan and (args.scene_split or not args.src_root or cfg.distractor_mode != "perturb"):
        raise SystemExit("--scene_plan needs --src_root and the perturb recipe, and replaces --scene_split")
    if args.scene_split:
        # a corpus built from scratch: scene split and per-scene pair counts from a JSON file
        spec = json.loads(Path(args.scene_split).read_text())
        per = int(spec.get("pairs_per_scene", cfg.samples_per_scene))
        step = float(spec.get("step_translation_m", 0.5))
        scenes = {s: {"split": sp, "step_translation_m": step} for sp in splits for s in spec.get(sp, [])}
        cfg.src_root = str(Path(args.scene_split).resolve())
        cfg.scene_targets = {s: per for s in scenes}
        if args.split_totals:
            split_totals = {k: int(v) for k, v in (kv.split("=") for kv in args.split_totals.split(","))}
        else:
            split_totals = {sp: per * sum(1 for v in scenes.values() if v["split"] == sp) for sp in splits}
    else:
        if not args.src_root:
            raise SystemExit("give --src_root or --scene_split")
        scenes = read_source_corpus(args.src_root, splits)
    if args.scene_plan:
        # every scene's split and pair count from the plan; scenes the source's split files do
        # not list come from their sample directories; source scenes the plan omits are dropped
        plan = json.loads(Path(args.scene_plan).read_text())["scenes"]
        planned: Dict[str, Dict[str, Any]] = {}
        for s, p in sorted(plan.items()):
            if p["split"] not in splits:
                raise SystemExit(f"--scene_plan: {s} has split {p['split']!r}, not one of {splits}")
            planned[s] = (dict(scenes[s], split=p["split"]) if s in scenes
                          else read_source_samples(args.src_root, s, p["split"]))
        scenes = planned
        cfg.scene_targets = {s: int(p["target"]) for s, p in plan.items()}
        split_totals = {sp: sum(cfg.scene_targets[s] for s, v in scenes.items() if v["split"] == sp) for sp in splits}
    elif cfg.distractor_mode == "perturb" and not args.scene_split:
        if args.split_totals:
            split_totals = {k: int(v) for k, v in (kv.split("=") for kv in args.split_totals.split(","))}
        elif args.profile == "paper":
            split_totals = dict(PAPER_SPLIT_TOTALS)
        cfg.scene_targets = _scene_targets(args.src_root, splits, split_totals)
    if args.scenes:
        wanted = set(args.scenes.split(","))
        scenes = {s: v for s, v in scenes.items() if s in wanted}
        split_totals = {sp: sum(cfg.scene_targets.get(s, 0) for s, v in scenes.items() if v["split"] == sp)
                        for sp in splits} if cfg.distractor_mode == "perturb" else split_totals
    gpus = [int(g) for g in args.gpus.split(",") if g.strip()]
    order = sorted(scenes)
    Path(cfg.out_root).mkdir(parents=True, exist_ok=True)
    print(f"{cfg.corpus} [{cfg.profile}]: {len(order)} scenes from {args.src_root} -> {cfg.out_root}")

    if args.stage == "calibrate":
        rng = random.Random(cfg.seed)
        chosen = rng.sample(order, min(args.calibrate_scenes, len(order)))
        gap_scales = [float(x) for x in args.gap_scales.split(",")]
        jobs = [(cfg, s, scenes[s], gpus[i % len(gpus)], gap_scales, args.calibrate_pairs)
                for i, s in enumerate(chosen)]
        merged: Dict[float, List[Dict[str, Any]]] = {g: [] for g in gap_scales}
        merged_counts: Dict[float, collections.Counter] = {g: collections.Counter() for g in gap_scales}
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=max(1, min(args.workers, len(jobs))), maxtasksperchild=1) as pool:
            for scene, out in pool.imap_unordered(_calibrate_job, jobs):
                for g, (recs, counts) in out.items():
                    merged[g] += recs
                    merged_counts[g].update(counts)
                print(f"[calibrate] {scene}: " + ", ".join(
                    f"x{g}: {len(r)} kept / {c['attempts']}" for g, (r, c) in out.items()), flush=True)
        ref = {}
        for split in splits:
            path = Path(args.src_root) / f"{TASK_FILES['ivp']}_{split}.jsonl"
            if args.src_root and path.exists():
                st = ivp_rows_stats([json.loads(l) for l in open(path) if l.strip()])
                ref[split] = {k: st[k] for k in ("d_mean", "short_d_lt_3", "long_d_ge_3", "gt_len_mean",
                                                 "height_diff_ge_0.25m_share", "rot_deg_mean", "pos_m_mean")}
        print("source corpus:", json.dumps(ref))
        for g in gap_scales:
            recs = merged[g]
            summ = summarize_pairs(recs)
            if recs:
                dz = [r["dz"] for r in recs if r.get("dz") is not None]
                acts = collections.Counter(a for r in recs for a in r["gt_seq"])
                summ["height_diff_ge_0.25m_share"] = round(float(np.mean(np.asarray(dz) >= 0.25)), 3) if dz else None
                summ["pos_m_mean"] = round(float(np.mean([r["pos_m"] for r in recs])), 3)
                summ["action_share"] = {LETTER_NAMES[a]: round(v / sum(acts.values()), 3)
                                        for a, v in acts.most_common()}
            print(f"gap_scale {g}:", json.dumps(summ))
            print(f"  counters: {dict(merged_counts[g])}")
        return

    if cfg.distractor_mode == "perturb":
        if args.stage == "reoptions":
            _reoptions(cfg, scenes, splits, gpus, args.workers)
            return
        if args.stage in ("scenes", "all"):
            jobs = [(cfg, s, scenes[s], gpus[i % len(gpus)], int(cfg.scene_targets.get(s, cfg.samples_per_scene)))
                    for i, s in enumerate(order)]
            _run_pool(_scene_job, jobs, args.workers, "scenes")
        if args.stage in ("merge", "all"):
            _merge_scenes(cfg, scenes, splits, split_totals)
        if args.stage in ("pairs", "options"):
            raise SystemExit("the perturb recipe runs stages 'scenes' and 'merge'")
        return

    if args.stage in ("pairs", "all"):
        _run_pool(_pairs_job, [(cfg, s, scenes[s], gpus[i % len(gpus)]) for i, s in enumerate(order)],
                  args.workers, "pairs")
    if args.stage in ("options", "all"):
        pools: Dict[str, List[Tuple[str, List[str]]]] = {sp: [] for sp in splits}
        for s in order:
            shard = _shard(cfg, "pairs", s)
            if shard.exists():
                for rec in json.loads(shard.read_text())["samples"]:
                    pools[scenes[s]["split"]].append((rec["sample_id"], rec["gt_seq"]))
        jobs = [(cfg, s, scenes[s], gpus[i % len(gpus)], pools[scenes[s]["split"]])
                for i, s in enumerate(order) if _shard(cfg, "pairs", s).exists()]
        _run_pool(_options_job, jobs, args.workers, "options")
    if args.stage in ("merge", "all"):
        _merge(cfg, scenes, splits)


if __name__ == "__main__":
    main()
