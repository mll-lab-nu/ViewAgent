"""Validate a ScanNet P2V / V2P / IVP corpus against the env that will run it.

    python -m view_agent.envs.scannet._common.data_processing.validate_corpus \
        --root <corpus> --src_root <source corpus> --render_sample 300 --gpu 0

Checks, per split (all rows unless noted):

- schema: the default action space's meta fields (``corpus_schema``), the
  three task files list the same samples, image files exist at the declared size, every
  perspective view carries the expected K, the top-down its source K scaled to the size;
- replay: every IVP ``gt_action_seq`` and every P2V/V2P option sequence, executed from the
  stored initial c2w with the env's ``ViewManipulator`` (default action space, discrete,
  snap every step), ends on the stored target / option c2w; the IVP ``gt_answer`` 6-DoF is
  the target's; no sequence pitches past the limit (so the env's clamp never engages);
- paper filters: plan length within bounds, no pair strictly inside the 0.5 m / 30 deg
  success threshold, all option pairs at least ``tau`` apart in mean pixel difference;
- ``--canonical_options``: every option (answer and distractors) is a canonical plan (axis
  order yaw, pitch, forward, right, up; counts merged, opposites cancelled, zero axes
  dropped), the four are distinct, within the plan-length band and the per-axis translation
  limit, and the V2P / P2V prompts and option names are the ones the stored letters give;
- splits: scene-disjoint and equal to the source corpus's scene split (or to ``--scene_plan``'s,
  for a corpus generated from a scene plan);
- re-render (``--render_sample N`` images, or all with -1): stored option, initial and
  top-down PNGs against fresh Habitat renders of their recorded c2w and K; any pixel
  difference fails (rendering is deterministic, so a mismatch means a corrupted frame or a
  renderer/K change).

Prints a JSON summary (also to ``--out``) and exits non-zero when a hard check fails.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

from view_agent.envs._common.data_processing.view_pairs import (
    LETTER_NAMES, OPTION_LETTERS, TASK_FILES, camera_pitch_deg, canonical_counts, canonicalize,
    mean_pixel_difference, p2v_prompt, read_source_samples, v2p_prompt, view_distance,
)
from view_agent.envs._common.corpus_schema import ACTION_SPACE_VERSION_KEY, DEFAULT_ACTION_SPACE_VERSION, MOVEMENT_FLAG_KEY
from view_agent.envs._common.geometry import c2w_extrinsic_to_se3
from view_agent.envs.scannet._common.manipulator import ViewManipulator
from view_agent.envs.scannet._common.pose_utils import default_intrinsics


def _vm(c2w: np.ndarray, step_t: float, step_r: float) -> ViewManipulator:
    vm = ViewManipulator(step_translation=step_t, step_rotation_deg=step_r, world_up_axis="Z",
                         is_discrete=True, is_snap_every_step=True, image_y_down=True)
    vm.reset(np.asarray(c2w, dtype=np.float64))
    return vm


def _replay(c2w: np.ndarray, seq: List[str], step_t: float, step_r: float, pitch_limit: float):
    vm = _vm(c2w, step_t, step_r)
    max_pitch = abs(camera_pitch_deg(vm.get_pose(mode="c2w")))
    for a in seq:
        vm.step(a)
        max_pitch = max(max_pitch, abs(camera_pitch_deg(vm.get_pose(mode="c2w"))))
    return vm.get_pose(mode="c2w"), max_pitch


def _rows(root: Path, task: str, split: str) -> List[Dict[str, Any]]:
    path = root / f"{TASK_FILES[task]}_{split}.jsonl"
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--src_root", default=None, help="source corpus: scene split + top-down K")
    ap.add_argument("--scene_plan", default=None,
                    help="the generator's --scene_plan: expected scene split (instead of the source's); "
                         "top-down K of scenes outside the source's split files from their samples")
    ap.add_argument("--splits", default="train,dev,test")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--plan_len", default="2,10")
    ap.add_argument("--pitch_limit", type=float, default=60.0)
    ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--canonical_options", action="store_true",
                    help="require canonical, distinct, in-limit options and prompts that match them")
    ap.add_argument("--max_translation_steps", type=int, default=9,
                    help="--canonical_options: per-axis translation limit of an option")
    ap.add_argument("--pose_atol", type=float, default=1e-6)
    ap.add_argument("--render_sample", type=int, default=0,
                    help="images to re-render (0: skip, -1: every stored image incl. initial and top-down)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--scans", default=os.environ.get("SCANNET_SCANS", "data/viewagent_scannet/scans"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None,
                    help="write the JSON summary here too (Habitat logs to stdout while rendering)")
    args = ap.parse_args()

    root = Path(args.root)
    lo, hi = (int(x) for x in args.plan_len.split(","))
    scale = args.size / 512.0
    K_expected = default_intrinsics()[:3, :3].copy()
    K_expected[:2, :] *= scale
    src_split, src_td_K = {}, {}
    if args.src_root:
        for split in args.splits.split(","):
            for r in _rows(Path(args.src_root), "ivp", split):
                src_split[r["scene_id"]] = split
                src_td_K[r["scene_id"]] = np.asarray(r["image_detail"]["top_down_view"]["c2w_intrinsics"])
    if args.scene_plan:
        plan = json.loads(Path(args.scene_plan).read_text())["scenes"]
        src_split = {sc: p["split"] for sc, p in plan.items()}
        for sc, p in plan.items():
            if args.src_root and sc not in src_td_K:
                td_K = read_source_samples(args.src_root, sc, p["split"])["top_down_K"]
                if td_K is not None:
                    src_td_K[sc] = np.asarray(td_K)

    summary: Dict[str, Any] = {"root": str(root), "splits": {}}
    hard_fail = collections.Counter()
    render_jobs: List[Dict[str, Any]] = []
    scene_split: Dict[str, str] = {}
    for split in args.splits.split(","):
        ivp, p2v, v2p = (_rows(root, t, split) for t in ("ivp", "p2v", "v2p"))
        s = collections.Counter()
        worst = collections.defaultdict(float)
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
                hard_fail["split_differs_from_source"] += 1
            for r in (r_ivp, r_p2v, r_v2p):
                m = r.get("meta") or {}
                if m.get(MOVEMENT_FLAG_KEY) is not True:
                    s["meta_action_space_flag_missing"] += 1
                if m.get(ACTION_SPACE_VERSION_KEY) != DEFAULT_ACTION_SPACE_VERSION:
                    s["meta_action_space_version_missing"] += 1
            m = r_p2v["meta"]
            step_t, step_r = float(m["step_translation_m"]), float(m["step_rotation_deg"])
            det = r_p2v["image_detail"]
            init_c2w = np.asarray(det["init_view"]["c2w_extrinsics"])
            # K and image files
            for name, view in det.items():
                K = np.asarray(view["c2w_intrinsics"])[:3, :3]
                if name == "top_down_view":
                    if scene in src_td_K:
                        Ktd = src_td_K[scene][:3, :3].copy()
                        Ktd[:2, :] *= scale
                        worst["top_down_K_err"] = max(worst["top_down_K_err"], float(np.abs(K - Ktd).max()))
                else:
                    worst["K_err"] = max(worst["K_err"], float(np.abs(K - K_expected).max()))
                p = root / view["path"]
                if not p.exists():
                    s["missing_image"] += 1
                elif sizes_checked < 4000:
                    sizes_checked += 1
                    with Image.open(p) as im:
                        if im.size != (args.size, args.size):
                            s["wrong_image_size"] += 1
            # IVP replay
            seq = list(r_ivp["gt_action_seq"])
            end, max_pitch = _replay(init_c2w, seq, step_t, step_r, args.pitch_limit)
            tgt = np.asarray(r_ivp["image_detail"]["target_view"]["c2w_extrinsics"])
            err = float(np.abs(end - tgt).max())
            worst["ivp_replay_err"] = max(worst["ivp_replay_err"], err)
            s["ivp_replayed"] += 1
            s["ivp_replay_ok"] += int(err <= args.pose_atol)
            if max_pitch > args.pitch_limit + 1e-6:
                s["pitch_over_limit"] += 1
            ans = np.asarray(r_ivp["gt_answer"], dtype=np.float64)
            pose6 = c2w_extrinsic_to_se3(tgt, degrees=True)
            worst["ivp_gt_answer_err"] = max(worst["ivp_gt_answer_err"], float(np.abs(ans - pose6).max()))
            if not (lo <= len(seq) <= hi):
                s["plan_len_out_of_band"] += 1
            _, dpos, drot = view_distance(init_c2w, tgt, step_t, step_r)
            if dpos < step_t - 1e-6 and drot < step_r - 1e-6:
                s["strictly_inside_threshold"] += 1
            # P2V / V2P options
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
                s["option_len_out_of_band"] += sum(not (lo <= len(letters[L]) <= hi) for L in OPTION_LETTERS)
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
                end, max_pitch = _replay(init_c2w, list(letters[L]), step_t, step_r, args.pitch_limit)
                err = float(np.abs(end - np.asarray(view["c2w_extrinsics"])).max())
                worst["option_replay_err"] = max(worst["option_replay_err"], err)
                s["options_replayed"] += 1
                s["option_replay_ok"] += int(err <= args.pose_atol)
                if max_pitch > args.pitch_limit + 1e-6:
                    s["pitch_over_limit"] += 1
                imgs.append(np.asarray(Image.open(root / view["path"]).convert("RGB")))
                render_jobs.append({"scene": scene, "c2w": view["c2w_extrinsics"],
                                    "K": view["c2w_intrinsics"], "path": view["path"]})
            render_jobs.append({"scene": scene, "c2w": det["init_view"]["c2w_extrinsics"],
                                "K": det["init_view"]["c2w_intrinsics"], "path": det["init_view"]["path"]})
            if det["top_down_view"]["path"] not in seen_td:
                seen_td.add(det["top_down_view"]["path"])
                render_jobs.append({"scene": scene, "c2w": det["top_down_view"]["c2w_extrinsics"],
                                    "K": det["top_down_view"]["c2w_intrinsics"],
                                    "path": det["top_down_view"]["path"]})
            diffs = [mean_pixel_difference(imgs[i], imgs[j]) for i in range(4) for j in range(i + 1, 4)]
            worst["min_option_pixel_diff"] = min(worst.get("min_option_pixel_diff", 1.0), min(diffs))
            s["option_pairs_below_tau"] += sum(d < args.tau for d in diffs)
        bad_keys = ("missing_image", "wrong_image_size", "pitch_over_limit", "plan_len_out_of_band",
                    "strictly_inside_threshold", "gt_sequence_mismatch", "gt_label_mismatch",
                    "target_not_gt_option", "option_pairs_below_tau", "meta_action_space_flag_missing",
                    "meta_action_space_version_missing", "option_not_canonical", "duplicate_options",
                    "option_len_out_of_band", "option_translation_over_limit", "option_names_mismatch",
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
        summary["splits"][split] = {"rows": len(ivp), "scenes": len({r["scene_id"] for r in ivp}),
                                    "counts": dict(s), "worst": {k: float(v) for k, v in worst.items()}}
    if src_split:
        for split in args.splits.split(","):
            ours = {sc for sc, sp in scene_split.items() if sp == split}
            src = {sc for sc, sp in src_split.items() if sp == split}
            summary["splits"][split]["scenes_missing_vs_source"] = sorted(src - ours)
            if ours - src:
                hard_fail[f"{split}:scenes_not_in_source_split"] += len(ours - src)

    if args.render_sample:
        sys_path_ok = True
        try:
            from view_agent.envs.scannet._common.render.habitat_render import HabitatRenderer
        except Exception as exc:  # not the habitat env
            summary["render_check"] = f"skipped: {exc}"
            sys_path_ok = False
        if sys_path_ok:
            rng = random.Random(args.seed)
            jobs = (list(render_jobs) if args.render_sample < 0
                    else rng.sample(render_jobs, min(args.render_sample, len(render_jobs))))
            by_scene = collections.defaultdict(list)
            for j in jobs:
                by_scene[j["scene"]].append(j)
            stats = collections.Counter()
            max_abs, mean_abs, mismatched = 0, [], []
            for scene, js in sorted(by_scene.items()):
                ply = os.path.join(args.scans, scene, f"{scene}_vh_clean.ply")
                r = HabitatRenderer(ply, gpu_device_id=args.gpu, width=args.size, height=args.size)
                try:
                    for j in js:
                        img = np.asarray(r.render_image_from_cam_param(np.asarray(j["K"]), np.asarray(j["c2w"]),
                                                                       args.size, args.size))[..., :3]
                        ref = np.asarray(Image.open(root / j["path"]).convert("RGB"))
                        diff = np.abs(img.astype(np.int16) - ref.astype(np.int16))
                        max_abs = max(max_abs, int(diff.max()))
                        mean_abs.append(float(diff.mean()))
                        stats["rendered"] += 1
                        stats["bit_identical"] += int(diff.max() == 0)
                        if diff.max() > 0 and len(mismatched) < 50:
                            mismatched.append({"path": j["path"], "max_abs_diff": int(diff.max()),
                                               "mean_abs_diff": float(diff.mean())})
                finally:
                    r.close()
            summary["render_check"] = {"rendered": stats["rendered"], "bit_identical": stats["bit_identical"],
                                       "max_abs_diff": max_abs,
                                       "mean_abs_diff": float(np.mean(mean_abs)) if mean_abs else None,
                                       "mismatched_examples": mismatched}
            if stats["rendered"] and stats["bit_identical"] < stats["rendered"]:
                hard_fail["render_mismatch"] += stats["rendered"] - stats["bit_identical"]
    summary["hard_failures"] = dict(hard_fail)
    summary["ok"] = not hard_fail
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0 if not hard_fail else 1


if __name__ == "__main__":
    sys.exit(main())
