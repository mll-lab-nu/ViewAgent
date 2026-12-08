"""Validate an AI2-THOR (Z-up, profile paper_ai2thor) P2V / V2P / IVP corpus against the env that runs it.

    python -m view_agent.envs.ai2thor._common.data_processing.validate_corpus_zup \
        --root <corpus> --scene_split <corpus>/scene_split.json --canonical_options \
        --render_sample -1 --workers 16 --out <corpus>/validation.json

The ScanNet validator's checks (``scannet/_common/data_processing/validate_corpus.py``) on this
corpus's camera:

- schema: the default action space's meta fields (``corpus_schema``), aligned task files, image files at the declared size, every
  perspective view with K = the fov-90 pinhole at the render size, the top-down with the ScanNet
  corpus's top-down K, ``meta.world_up_axis`` Z;
- replay: every IVP ``gt_action_seq`` and every P2V/V2P option, executed from the stored
  initial c2w with the env's camera (ScanNet ``ViewManipulator``, Z-up, default action space, discrete,
  snapping), ends on the stored target / option c2w; ``gt_answer`` is the target's 6-DoF; no
  sequence pitches past the limit;
- paper filters: plan-length band, nothing strictly inside 0.5 m / 30 deg, option pairs at
  least ``tau`` apart in mean pixel difference; ``--canonical_options`` as for ScanNet;
- splits: scene-disjoint and equal to ``--scene_split``; per room type counts;
- re-render (``--render_sample N``, -1 = every stored image incl. initial and top-down):
  fresh renders of the recorded c2w / K through ``thor_backend.ThorRenderer`` (the backend in
  ``AI2THOR_RENDER_BACKEND``), compared pixel by pixel with the stored PNGs. Unity is
  deterministic inside one process (render order does not matter) but not bit-exact across
  fresh processes: a few edge pixels change. An image passes when its mean |diff| is at most
  ``--render_mean_tol`` (default tau * 255 / 10, a tenth of the option-separation filter) and
  at most ``--render_frac_tol`` of its pixels differ by more than 32 in some channel. Scenes in
  ``KNOWN_NONDETERMINISTIC`` (two mirrors; a clock display) are reported, not failed.

Exits non-zero when a hard check fails.
"""
from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

from view_agent.envs._common.corpus_schema import ACTION_SPACE_VERSION_KEY, DEFAULT_ACTION_SPACE_VERSION, MOVEMENT_FLAG_KEY
from view_agent.envs._common.data_processing.view_pairs import (
    LETTER_NAMES, OPTION_LETTERS, TASK_FILES, camera_pitch_deg, canonical_counts, canonicalize,
    mean_pixel_difference, p2v_prompt, v2p_prompt, view_distance,
)
from view_agent.envs._common.geometry import c2w_extrinsic_to_se3
from view_agent.envs.ai2thor._common.data_processing import generate_data_zup as G
from view_agent.envs.ai2thor._common.zup import intrinsics_for_fov
from view_agent.envs.scannet._common.manipulator import ViewManipulator


def _replay(c2w: np.ndarray, seq: List[str], step_t: float, step_r: float) -> Tuple[np.ndarray, float]:
    vm = ViewManipulator(step_translation=step_t, step_rotation_deg=step_r, world_up_axis="Z",
                         is_discrete=True, is_snap_every_step=True, image_y_down=True)
    vm.reset(np.asarray(c2w, dtype=np.float64))
    max_pitch = abs(camera_pitch_deg(vm.get_pose(mode="c2w")))
    for a in seq:
        vm.step(a)
        max_pitch = max(max_pitch, abs(camera_pitch_deg(vm.get_pose(mode="c2w"))))
    return vm.get_pose(mode="c2w"), max_pitch


def _rows(root: Path, task: str, split: str) -> List[Dict[str, Any]]:
    with open(root / f"{TASK_FILES[task]}_{split}.jsonl", encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


#: a pixel "differs" in the re-render check when its largest channel difference exceeds this
RENDER_PX_THRESH = 32
#: scenes whose renders legitimately depend on more than the camera; their over-tolerance images
#: are reported (``render_check.over_tolerance_known``) but do not fail the check
KNOWN_NONDETERMINISTIC = {
    "FloorPlan423": "two mirrors: the reflection in a third-party view depends on the render history",
    "FloorPlan425": "two mirrors: the reflection in a third-party view depends on the render history",
    "FloorPlan29": "the oven's clock display changes between runs",
}


def _render_scene(job: Tuple[str, List[Dict[str, Any]], str, int]) -> Dict[str, Any]:
    """Re-render one scene's stored images in a fresh controller; per-image difference stats."""
    scene, jobs, root, size = job
    from view_agent.envs.ai2thor._common.thor_backend import ThorRenderer
    out: Dict[str, Any] = {"scene": scene, "images": []}
    r = ThorRenderer(scene, size, size, G.FOV_DEG, quality=G.QUALITY)
    try:
        for j in jobs:
            c2w, K = np.asarray(j["c2w"]), np.asarray(j["K"])
            img = r.render_top_down(c2w, K) if j["top_down"] else r.render(c2w, K)
            ref = np.asarray(Image.open(Path(root) / j["path"]).convert("RGB"))
            diff = np.abs(img.astype(np.int16) - ref.astype(np.int16))
            px = diff.max(axis=-1)
            out["images"].append({"path": j["path"], "max": int(px.max()), "mean": float(diff.mean()),
                                  "frac_gt8": float((px > 8).mean()),
                                  "frac_gt32": float((px > RENDER_PX_THRESH).mean())})
    finally:
        r.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--scene_split", default=None)
    ap.add_argument("--splits", default="train,dev,test")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--plan_len", default="2,6")
    ap.add_argument("--pitch_limit", type=float, default=60.0)
    ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--canonical_options", action="store_true")
    ap.add_argument("--max_translation_steps", type=int, default=9)
    ap.add_argument("--pose_atol", type=float, default=1e-6)
    ap.add_argument("--render_sample", type=int, default=0)
    ap.add_argument("--render_mean_tol", type=float, default=None,
                    help="max mean |diff| (0-255) of a re-render; default tau*255/10")
    ap.add_argument("--render_frac_tol", type=float, default=0.002,
                    help=f"max fraction of pixels whose channel diff exceeds {RENDER_PX_THRESH}")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.root)
    lo, hi = (int(x) for x in args.plan_len.split(","))
    K_expected = intrinsics_for_fov(args.size, G.FOV_DEG)
    K_top_down = intrinsics_for_fov(args.size, G.TOP_DOWN_FOV_DEG)
    spec = json.loads(Path(args.scene_split).read_text()) if args.scene_split else {}
    src_split = {s: sp for sp in args.splits.split(",") for s in spec.get(sp, [])}
    room_of = spec.get("room_of", {})

    summary: Dict[str, Any] = {"root": str(root), "splits": {}}
    hard_fail: collections.Counter = collections.Counter()
    render_jobs: List[Dict[str, Any]] = []
    scene_split: Dict[str, str] = {}
    for split in args.splits.split(","):
        ivp, p2v, v2p = (_rows(root, t, split) for t in ("ivp", "p2v", "v2p"))
        s: collections.Counter = collections.Counter()
        worst: Dict[str, float] = collections.defaultdict(float)
        ids = [r["sample_id"] for r in ivp]
        seen_td = set()
        if ids != [r["sample_id"] for r in p2v] or ids != [r["sample_id"] for r in v2p]:
            hard_fail["task_files_misaligned"] += 1
        if len(set(ids)) != len(ids):
            hard_fail["duplicate_sample_ids"] += 1
        sizes_checked = 0
        for r_ivp, r_p2v, r_v2p in zip(ivp, p2v, v2p):
            scene = r_ivp["scene_id"]
            if scene_split.setdefault(scene, split) != split:
                hard_fail["scene_in_two_splits"] += 1
            if src_split and src_split.get(scene) != split:
                hard_fail["split_differs_from_scene_split"] += 1
            for r in (r_ivp, r_p2v, r_v2p):
                m = r.get("meta") or {}
                s["meta_action_space_flag_missing"] += int(m.get(MOVEMENT_FLAG_KEY) is not True)
                s["meta_action_space_version_missing"] += int(m.get(ACTION_SPACE_VERSION_KEY) != DEFAULT_ACTION_SPACE_VERSION)
                s["meta_world_up_not_z"] += int(m.get("world_up_axis") != "Z")
            m = r_p2v["meta"]
            step_t, step_r = float(m["step_translation_m"]), float(m["step_rotation_deg"])
            det = r_p2v["image_detail"]
            init_c2w = np.asarray(det["init_view"]["c2w_extrinsics"])
            for name, view in det.items():
                K = np.asarray(view["c2w_intrinsics"])[:3, :3]
                ref = K_top_down if name == "top_down_view" else K_expected
                key = "top_down_K_err" if name == "top_down_view" else "K_err"
                worst[key] = max(worst[key], float(np.abs(K - ref).max()))
                p = root / view["path"]
                if not p.exists():
                    s["missing_image"] += 1
                elif sizes_checked < 4000:
                    sizes_checked += 1
                    with Image.open(p) as im:
                        s["wrong_image_size"] += int(im.size != (args.size, args.size))
            seq = list(r_ivp["gt_action_seq"])
            end, max_pitch = _replay(init_c2w, seq, step_t, step_r)
            tgt = np.asarray(r_ivp["image_detail"]["target_view"]["c2w_extrinsics"])
            err = float(np.abs(end - tgt).max())
            worst["ivp_replay_err"] = max(worst["ivp_replay_err"], err)
            s["ivp_replayed"] += 1
            s["ivp_replay_ok"] += int(err <= args.pose_atol)
            s["pitch_over_limit"] += int(max_pitch > args.pitch_limit + 1e-6)
            ans = np.asarray(r_ivp["gt_answer"], dtype=np.float64)
            worst["ivp_gt_answer_err"] = max(worst["ivp_gt_answer_err"],
                                             float(np.abs(ans - c2w_extrinsic_to_se3(tgt, degrees=True)).max()))
            s["plan_len_out_of_band"] += int(not (lo <= len(seq) <= hi))
            _, dpos, drot = view_distance(init_c2w, tgt, step_t, step_r)
            s["strictly_inside_threshold"] += int(dpos < step_t - 1e-6 and drot < step_r - 1e-6)
            letters = m["option_action_seq_letters"]
            gt = m["gt_label"]
            if list(letters[gt]) != seq or r_v2p["meta"]["option_action_seq_letters"] != letters:
                s["gt_sequence_mismatch"] += 1
            if r_p2v["gt_answer"] != gt or r_v2p["gt_answer"] != gt:
                s["gt_label_mismatch"] += 1
            if det["target_view"]["path"] != det[f"view_{OPTION_LETTERS.index(gt)}"]["path"]:
                s["target_not_gt_option"] += 1
            if args.canonical_options:
                vecs = [canonical_counts(letters[L]) for L in OPTION_LETTERS]
                s["option_not_canonical"] += sum(canonicalize(letters[L]) != list(letters[L]) for L in OPTION_LETTERS)
                s["duplicate_options"] += int(len(set(vecs)) < len(vecs))
                s["option_translation_over_limit"] += sum(any(abs(x) > args.max_translation_steps for x in v[2:])
                                                          for v in vecs)
                for r in (r_p2v, r_v2p):
                    names = r["meta"].get("option_action_seq_names") or {}
                    s["option_names_mismatch"] += int(any(names.get(L) != [LETTER_NAMES[a] for a in letters[L]]
                                                          for L in OPTION_LETTERS))
                s["v2p_prompt_mismatch"] += int(r_v2p["prompt"] != v2p_prompt(step_t, step_r, letters))
                s["p2v_prompt_mismatch"] += int(r_p2v["prompt"] != p2v_prompt(step_t, step_r, letters[gt]))
            imgs = []
            for i, L in enumerate(OPTION_LETTERS):
                view = det[f"view_{i}"]
                end, max_pitch = _replay(init_c2w, list(letters[L]), step_t, step_r)
                err = float(np.abs(end - np.asarray(view["c2w_extrinsics"])).max())
                worst["option_replay_err"] = max(worst["option_replay_err"], err)
                s["options_replayed"] += 1
                s["option_replay_ok"] += int(err <= args.pose_atol)
                s["pitch_over_limit"] += int(max_pitch > args.pitch_limit + 1e-6)
                with Image.open(root / view["path"]) as im:
                    imgs.append(np.asarray(im.convert("RGB")))
                render_jobs.append({"scene": scene, "c2w": view["c2w_extrinsics"], "K": view["c2w_intrinsics"],
                                    "path": view["path"], "top_down": False})
            render_jobs.append({"scene": scene, "c2w": det["init_view"]["c2w_extrinsics"],
                                "K": det["init_view"]["c2w_intrinsics"], "path": det["init_view"]["path"],
                                "top_down": False})
            if det["top_down_view"]["path"] not in seen_td:
                seen_td.add(det["top_down_view"]["path"])
                render_jobs.append({"scene": scene, "c2w": det["top_down_view"]["c2w_extrinsics"],
                                    "K": det["top_down_view"]["c2w_intrinsics"], "path": det["top_down_view"]["path"],
                                    "top_down": True})
            diffs = [mean_pixel_difference(imgs[i], imgs[j]) for i in range(4) for j in range(i + 1, 4)]
            worst["min_option_pixel_diff"] = min(worst.get("min_option_pixel_diff", 1.0), min(diffs))
            s["option_pairs_below_tau"] += sum(d < args.tau for d in diffs)
        bad_keys = ("missing_image", "wrong_image_size", "pitch_over_limit", "plan_len_out_of_band",
                    "strictly_inside_threshold", "gt_sequence_mismatch", "gt_label_mismatch",
                    "target_not_gt_option", "option_pairs_below_tau", "meta_action_space_flag_missing",
                    "meta_action_space_version_missing", "meta_world_up_not_z", "option_not_canonical",
                    "duplicate_options", "option_translation_over_limit", "option_names_mismatch",
                    "v2p_prompt_mismatch", "p2v_prompt_mismatch")
        for k in bad_keys:
            if s[k]:
                hard_fail[f"{split}:{k}"] += s[k]
        if s["ivp_replay_ok"] != s["ivp_replayed"]:
            hard_fail[f"{split}:ivp_replay"] += s["ivp_replayed"] - s["ivp_replay_ok"]
        if s["option_replay_ok"] != s["options_replayed"]:
            hard_fail[f"{split}:option_replay"] += s["options_replayed"] - s["option_replay_ok"]
        if worst["K_err"] > 1e-6 or worst["top_down_K_err"] > 1e-6:
            hard_fail[f"{split}:intrinsics"] += 1
        if worst["ivp_gt_answer_err"] > 1e-4:
            hard_fail[f"{split}:ivp_gt_answer"] += 1
        scenes = sorted({r["scene_id"] for r in ivp})
        summary["splits"][split] = {
            "rows": len(ivp), "scenes": len(scenes),
            "rooms": dict(collections.Counter(room_of.get(sc, "?") for sc in scenes)),
            "rows_per_room": dict(collections.Counter(room_of.get(r["scene_id"], "?") for r in ivp)),
            "counts": dict(s), "worst": {k: float(v) for k, v in worst.items()}}
    if src_split:
        for split in args.splits.split(","):
            ours = {sc for sc, sp in scene_split.items() if sp == split}
            want = {sc for sc, sp in src_split.items() if sp == split}
            summary["splits"][split]["scenes_missing_vs_split"] = sorted(want - ours)
            if ours - want:
                hard_fail[f"{split}:scenes_not_in_split"] += len(ours - want)

    if args.render_sample:
        rng = random.Random(args.seed)
        jobs = list(render_jobs) if args.render_sample < 0 else rng.sample(render_jobs, min(args.render_sample, len(render_jobs)))
        by_scene: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for j in jobs:
            by_scene[j["scene"]].append(j)
        tasks = [(sc, js, str(root), args.size) for sc, js in sorted(by_scene.items())]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=max(1, min(args.workers, len(tasks))), maxtasksperchild=1) as pool:
            parts = list(pool.imap_unordered(_render_scene, tasks))
        imgs = [m for p in parts for m in p["images"]]
        # Unity renders deterministically inside one process but not bit-exactly across fresh
        # processes (isolated edge pixels): gate on a tolerance far below the option filter tau.
        mean_tol = args.render_mean_tol if args.render_mean_tol is not None else args.tau * 255.0 / 10.0
        over = [m for m in imgs if m["mean"] > mean_tol or m["frac_gt32"] > args.render_frac_tol]
        known = [m for m in over if m["path"].split("/")[0] in KNOWN_NONDETERMINISTIC]
        bad = [m for m in over if m["path"].split("/")[0] not in KNOWN_NONDETERMINISTIC]
        q = lambda key, pct: float(np.percentile([m[key] for m in imgs], pct)) if imgs else None
        summary["render_check"] = {
            "backend": __import__("os").environ.get("AI2THOR_RENDER_BACKEND", "vulkan"),
            "rendered": len(imgs), "bit_identical": sum(m["max"] == 0 for m in imgs),
            "tolerance": {"mean_abs_diff_max": mean_tol, "frac_px_over_thresh_max": args.render_frac_tol,
                          "px_thresh": RENDER_PX_THRESH},
            "within_tolerance": len(imgs) - len(over),
            "known_nondeterministic_scenes": KNOWN_NONDETERMINISTIC,
            "over_tolerance_known": known[:50],
            "max_abs_diff": max((m["max"] for m in imgs), default=0),
            "mean_abs_diff": float(np.mean([m["mean"] for m in imgs])) if imgs else None,
            "mean_abs_diff_p99": q("mean", 99), "mean_abs_diff_max": q("mean", 100),
            "frac_px_gt8_p99": q("frac_gt8", 99), "frac_px_gt8_max": q("frac_gt8", 100),
            "frac_px_gt32_p99": q("frac_gt32", 99), "frac_px_gt32_max": q("frac_gt32", 100),
            "worst_by_mean": sorted(imgs, key=lambda m: -m["mean"])[:10],
            "worst_by_frac_gt32": sorted(imgs, key=lambda m: -m["frac_gt32"])[:10],
            "over_tolerance": bad[:50]}
        if bad:
            hard_fail["render_over_tolerance"] += len(bad)
    summary["hard_failures"] = dict(hard_fail)
    summary["ok"] = not hard_fail
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0 if not hard_fail else 1


if __name__ == "__main__":
    sys.exit(main())
