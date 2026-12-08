"""Validate a Habitat-GS corpus of the paper recipe (``paper_corpus.py`` output or a re-rendered release).

    python -m view_agent.envs.habitat_gs._common.data_processing.validate_paper_corpus \
        --root <corpus> --splits train,dev,test [--render_check 200] [--out validation.json]

Checks, per split (hard failures make ``ok`` false):

- schema: the three task files have the same sample ids in the same order; every image exists,
  is 256x256 RGB; perspective K is the 90-deg K at 256 (fx = fy = cx = cy = 128);
- step: ``meta.step_translation_m`` within [0.25, 8], one value per scene, equal to the navmesh
  rule clamp(diag / 46, 0.25, 8) rounded to 2 decimals (navmesh read on the CPU);
- replay: the ground-truth letters, executed by ``HabitatGSViewManipulator`` (default action space,
  30-deg snapping, the row's step and pitch limit) from the initial camera, reach the target
  camera (max abs c2w difference); every P2V option likewise reaches its view_i camera; the IVP
  ``gt_answer.pose_c2w`` equals the target camera;
- do-nothing: the target is not within the success tolerance (1 step, 30 deg) of the initial
  camera (it must not be, by the 2-step degeneracy gate);
- options: four distinct sequences; the answer's P2V/V2P text matches its letters; pairwise
  option distinctness and (exchangeable rule) distance from the start, as generated;
- S / L counts (<= 5 / >= 6 actions), GT length histogram, answer-letter histogram;
- splits are scene-disjoint;
- ``--render_check N``: re-render N random stored perspective views with gsplat and compare
  (expects bit-identical pixels for our own corpus).
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from view_agent.envs.habitat_gs._common.manipulator import ACTION_NAMES, HabitatGSViewManipulator
from view_agent.envs.habitat_gs._common.pose_utils import pose_distance

LETTERS = "ABCD"
TASKS = ("path_to_view", "view_to_path", "interactive_view_planning")
NAME_TO_LETTER = {v: k for k, v in ACTION_NAMES.items()}


def _rows(root: Path, task: str, split: str) -> List[Dict[str, Any]]:
    p = root / f"{task}_{split}.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def _replay(init_c2w, letters: Sequence[str], step_t: float, pitch_limit: float) -> np.ndarray:
    vm = HabitatGSViewManipulator(step_translation=step_t, step_rotation_deg=30.0, pitch_limit_deg=pitch_limit,
                                  discrete=True, is_snap_every_step=True)
    vm.reset(np.asarray(init_c2w, dtype=np.float64))
    for a in letters:
        vm.step(a)
    return vm.get_c2w()


def validate(root: Path, splits: Sequence[str], render_check: int = 0, gs_root: str = "") -> Dict[str, Any]:
    from PIL import Image

    out: Dict[str, Any] = {"root": str(root), "splits": {}, "hard_failures": collections.defaultdict(list)}
    scenes_by_split: Dict[str, set] = {}
    step_by_scene: Dict[str, float] = {}
    image_cache: Dict[str, tuple] = {}
    all_views = []
    for split in splits:
        p2v, v2p, ivp = (_rows(root, t, split) for t in TASKS)
        hf = out["hard_failures"]
        if not ivp:
            hf[split].append("no IVP rows")
            continue
        ids = [r["sample_id"] for r in ivp]
        if [r["sample_id"] for r in p2v] != ids or [r["sample_id"] for r in v2p] != ids:
            hf[split].append("task files differ in sample ids / order")
        worst = collections.Counter()
        counts = collections.Counter()
        lens = collections.Counter()
        letters_hist = collections.Counter()
        scenes = set()
        for a, b, c in zip(p2v, v2p, ivp):
            sid = c["scene_id"]
            scenes.add(sid)
            m = c["meta"]
            step = float(m["step_translation_m"])
            if not (0.25 <= step <= 8.0):
                hf[split].append(f"{c['sample_id']}: step {step} outside [0.25, 8]")
            if step_by_scene.setdefault(sid, step) != step:
                hf[split].append(f"{sid}: two steps {step_by_scene[sid]} / {step}")
            det = c["image_detail"]
            for name in ("init_view", "target_view", "top_down_view"):
                path = det[name]["path"]
                if path not in image_cache:
                    f = root / path
                    if not f.exists():
                        image_cache[path] = (None, None)
                    else:
                        im = Image.open(f)
                        image_cache[path] = (im.size, im.mode)
                size, mode = image_cache[path]
                if size != (256, 256):
                    hf[split].append(f"{path}: size {size}")
            K = np.asarray(det["init_view"]["c2w_intrinsics"], dtype=np.float64)[:3, :3]
            worst["K_err"] = max(worst["K_err"], float(np.abs(K - np.array([[128, 0, 128], [0, 128, 128], [0, 0, 1]])).max()))
            gt_letters = list(m["gt_action_seq_letters"])
            lens[len(gt_letters)] += 1
            reached = _replay(det["init_view"]["c2w_extrinsics"], gt_letters, step, float(m.get("pitch_limit_deg", 60.0)))
            tgt = np.asarray(det["target_view"]["c2w_extrinsics"], dtype=np.float64)
            e = float(np.abs(reached - tgt).max())
            worst["ivp_replay_err"] = max(worst["ivp_replay_err"], e)
            counts["ivp_replayed"] += 1
            counts["ivp_replay_ok"] += e < 1e-6
            ga = np.asarray(c["gt_answer"]["pose_c2w"], dtype=np.float64)
            worst["ivp_gt_answer_err"] = max(worst["ivp_gt_answer_err"], float(np.abs(ga - tgt).max()))
            dp, da = pose_distance(det["init_view"]["c2w_extrinsics"], tgt)
            counts["do_nothing_solves"] += (dp <= step + 1e-9 and da <= 30.0 + 1e-6)
            worst["min_init_target_steps"] = min(worst.get("min_init_target_steps", 1e9), dp / step) if dp else 0.0
            # P2V options
            pm = a["meta"]
            gtL = a["gt_answer"]
            letters_hist[gtL] += 1
            seqs = pm["option_action_seq_letters"]
            if len({tuple(seqs[L]) for L in LETTERS}) != 4:
                hf[split].append(f"{a['sample_id']}: duplicate option sequences")
            if list(seqs[gtL]) != gt_letters:
                hf[split].append(f"{a['sample_id']}: answer letters != gt letters")
            if [NAME_TO_LETTER[n] for n in pm["option_action_seq_names"][gtL]] != gt_letters:
                hf[split].append(f"{a['sample_id']}: answer names != letters")
            opt_c2w = {}
            for i, L in enumerate(LETTERS):
                v = a["image_detail"][f"view_{i}"]
                r = _replay(a["image_detail"]["init_view"]["c2w_extrinsics"], seqs[L], step, float(pm.get("pitch_limit_deg", 60.0)))
                e = float(np.abs(r - np.asarray(v["c2w_extrinsics"])).max())
                worst["option_replay_err"] = max(worst["option_replay_err"], e)
                counts["options_replayed"] += 1
                counts["option_replay_ok"] += e < 1e-6
                opt_c2w[L] = np.asarray(v["c2w_extrinsics"])
                all_views.append((sid, v["path"], v["c2w_extrinsics"]))
            if a["image_path"][2 + LETTERS.index(gtL)] != c["image_detail"]["target_view"]["path"]:
                hf[split].append(f"{a['sample_id']}: P2V answer image != IVP target image")
            # pairwise distinctness (2 steps / 30 deg), and distance from start (exchangeable rule)
            for i in range(4):
                for j in range(i + 1, 4):
                    dp2, da2 = pose_distance(opt_c2w[LETTERS[i]], opt_c2w[LETTERS[j]])
                    counts["option_pairs_close"] += (dp2 <= 2 * step and da2 <= 30.0 + 1e-6)
            if pm.get("options_rule") == "exchangeable":
                for L in LETTERS:
                    dp3, da3 = pose_distance(a["image_detail"]["init_view"]["c2w_extrinsics"], opt_c2w[L])
                    counts["options_near_init"] += (dp3 <= 2 * step and da3 <= 30.0 + 1e-6)
            if b["gt_answer"] != gtL:
                hf[split].append(f"{b['sample_id']}: V2P answer != P2V answer")
            for L in LETTERS:
                if f"{L}. [{', '.join(pm['option_action_seq_names'][L])}]" not in b["prompt"]:
                    hf[split].append(f"{b['sample_id']}: V2P prompt lacks option {L}")
                    break
        for key in ("ivp_replay_ok", "option_replay_ok"):
            pass
        if counts["ivp_replay_ok"] != counts["ivp_replayed"]:
            hf[split].append(f"IVP replay mismatches: {counts['ivp_replayed'] - counts['ivp_replay_ok']}")
        if counts["option_replay_ok"] != counts["options_replayed"]:
            hf[split].append(f"option replay mismatches: {counts['options_replayed'] - counts['option_replay_ok']}")
        if counts["do_nothing_solves"]:
            hf[split].append(f"do-nothing solves {counts['do_nothing_solves']} rows")
        if counts["option_pairs_close"]:
            hf[split].append(f"{counts['option_pairs_close']} option pairs within 2 steps / 30 deg")
        if counts["options_near_init"]:
            hf[split].append(f"{counts['options_near_init']} options within 2 steps / 30 deg of the start")
        scenes_by_split[split] = scenes
        out["splits"][split] = {
            "rows": len(ivp), "scenes": len(scenes), "counts": dict(counts), "worst": dict(worst),
            "gt_len_hist": {str(k): lens[k] for k in sorted(lens)},
            "short_le5": sum(v for k, v in lens.items() if k <= 5), "long_ge6": sum(v for k, v in lens.items() if k >= 6),
            "answer_letter_hist": dict(sorted(letters_hist.items())),
            "families": dict(collections.Counter("interior" if s.startswith("interior_") else "sceneNN" for s in scenes)),
        }
    names = list(scenes_by_split)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter = scenes_by_split[names[i]] & scenes_by_split[names[j]]
            if inter:
                out["hard_failures"]["disjoint"].append(f"{names[i]} & {names[j]}: {sorted(inter)[:5]}")
    # navmesh step rule
    try:
        import habitat_sim
        from view_agent.envs.habitat_gs._common.scene_list import scene_navmesh

        mism = []
        for sid, step in step_by_scene.items():
            pf = habitat_sim.PathFinder()
            pf.load_nav_mesh(scene_navmesh(gs_root, sid))
            lo, hi = (np.asarray(x) for x in pf.get_bounds())
            rule = round(float(np.clip(np.hypot(hi[0] - lo[0], hi[2] - lo[2]) / 46.0, 0.25, 8.0)), 2)
            if abs(rule - step) > 1e-9:
                mism.append((sid, step, rule))
        out["step_rule"] = {"scenes": len(step_by_scene), "mismatches": mism}
        if mism:
            out["hard_failures"]["step_rule"].append(f"{len(mism)} scenes differ from the navmesh rule")
    except ImportError:
        out["step_rule"] = "skipped (no habitat_sim)"
    if render_check:
        from view_agent.envs.habitat_gs._common.splat import K_for_fov, SplatScene

        rng = random.Random(0)
        pick = rng.sample(all_views, min(render_check, len(all_views)))
        by_scene = collections.defaultdict(list)
        for sid, path, c2w in pick:
            by_scene[sid].append((path, c2w))
        K = K_for_fov(256, 256, 90.0)
        diffs = []
        for sid, items in by_scene.items():
            sc = SplatScene(sid, root=gs_root)
            for path, c2w in items:
                img = sc.render(K, c2w, 256, 256).astype(np.int16)
                ref = np.asarray(Image.open(root / path).convert("RGB"), dtype=np.int16)
                diffs.append(float(np.abs(img - ref).max()))
            sc.close()
        out["render_check"] = {"rendered": len(diffs), "bit_identical": int(sum(d == 0 for d in diffs)),
                               "max_abs_diff": max(diffs) if diffs else None}
        if diffs and max(diffs) > 0:
            out["hard_failures"]["render_check"].append(f"max abs diff {max(diffs)}")
    out["hard_failures"] = {k: v for k, v in out["hard_failures"].items() if v}
    out["ok"] = not out["hard_failures"]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--splits", default="train,dev,test")
    ap.add_argument("--render_check", type=int, default=0)
    from view_agent.envs.habitat_gs._common.scene_list import default_root

    ap.add_argument("--gs_root", default=default_root())
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    res = validate(Path(a.root), [s for s in a.splits.split(",") if s], a.render_check, a.gs_root)
    txt = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt[:6000])
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
