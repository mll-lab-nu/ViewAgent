"""Demonstration set for the in-trainer SFT phase, from a trajectory pool.

``--algo`` picks the construction (the sft_gen registry names):
  her            random K episodes, goal = the view at turn N-1, submit at turn N
  her_cur        the same, K split across short/medium/long by ``--bands``
  her_cur_graph  half her_cur, half graph (the full method)
  graph                goals another trajectory of the scene reached (union view graph),
                       submitted from the prefix without moving
  nemi            the original target, prefix cut at the closest turn, submit
Goal frames of relabeled goals are rendered at the goal pose through the render service
(the pool from an RL dump has no images), then filtered with the corpus informativeness
check; nearmiss keeps the row's own target.

Output <out>/: demos.jsonl (one synthetic dataset row per demo: the original row with its
target view replaced by the goal, plus ``demo_responses`` = the reply per turn), goals/*.png,
stats.json, and demo.yaml (the env spec for run_rl.sh PHASE=demo).

    python -m view_agent.train.graphrl.rl.demos --algo her_cur_graph --pool exps/pools/rl_iter1.jsonl \
        --jsonl data/viewagent15k_scannet/interactive_view_planning_train.jsonl \
        --k 1024 --bands 10,80,10 --out exps/rl/demos_iter1 --root "$PWD"
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from view_agent.envs._common.data_processing.view_pairs import informativeness
import view_agent.train.graphrl.sft_gen.graph.build as builders
import view_agent.train.graphrl.sft_gen.hindsight.build as her_final
import view_agent.train.graphrl.sft_gen.nearmiss.build as nearmiss
from view_agent.train.graphrl.sft_gen import ALGORITHMS
from view_agent.train.graphrl.sft_gen.graph.build import BAND_NAMES
from view_agent.train.graphrl.sft_gen._common.nav import to_c2w, within_threshold
from view_agent.train.graphrl.sft_gen._common.render import GoalRenderer
from view_agent.train.graphrl.sft_gen._common.pool import Episode, group_by_prompt, group_by_scene, read_pool, set_path_remap
from view_agent.train.graphrl.sft_gen._common.encode import Demo, assistant_text

OVERSAMPLE = 1.6      # draw this many times K before the goal-frame filter


def frame_ok(path: Path, min_edge: float = 0.02, min_std: float = 10.0) -> bool:
    img = np.asarray(Image.open(path).convert("RGB"))
    edge, std = informativeness(img)
    return edge >= min_edge and std >= min_std


# ---------------------------------------------------------------------------- export
def synthetic_row(row: dict, demo: Demo, goal_rel_path: str, kind: str, i: int) -> dict:
    """The dataset row the environment loads for this demo: the original prompt with the
    target view replaced by the relabeled goal; the replies ride along in demo_responses."""
    r = json.loads(json.dumps(row))
    K = row["image_detail"]["init_view"]["c2w_intrinsics"]
    if goal_rel_path:                                   # relabeled goal; nearmiss keeps the row's own target
        r["image_detail"]["target_view"] = {"path": goal_rel_path, "c2w_extrinsics": to_c2w(demo.target_pose).tolist(),
                                            "c2w_intrinsics": K}
    r["image_path"] = [p for p in (row.get("image_path") or [])]
    r["sample_id"] = f"{row['sample_id']}__demo{i}"
    r["original_sample_id"] = row.get("original_sample_id", row["sample_id"])
    r["gt_action_seq"] = []
    r["gt_answer"] = {"pose_c2w": to_c2w(demo.target_pose).tolist()}
    r["demo_responses"] = [assistant_text(t.think, t.answer) for t in demo.turns]
    r["demo_meta"] = {"demo_id": demo.demo_id, "kind": kind, "source_jsonl_idx": demo.jsonl_idx, **demo.meta}
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--k", type=int, default=1024)
    ap.add_argument("--algo", choices=sorted(ALGORITHMS), default="her_cur_graph")
    ap.add_argument("--bands", default="80,10,10", help="short,medium,long weights for the *_cur algorithms")
    ap.add_argument("--graph-share", type=float, default=0.5, help="graph share of K in her_cur_graph")
    ap.add_argument("--group-by", choices=["prompt", "scene"], default="scene",
                    help="sibling goals from the prompt's own rollouts or from every rollout of the scene (default)")
    ap.add_argument("--goal-cap", type=int, default=8, help="random cap of goals per (episode, prefix)")
    ap.add_argument("--no-filter", action="store_true", help="skip the goal-frame informativeness filter")
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default=None, help="repo root as seen by the training box (paths in demos.jsonl)")
    ap.add_argument("--local-root", default=".", help="repo root on this machine")
    ap.add_argument("--client-url-file", default=None)
    ap.add_argument("--render-token", default=None)
    ap.add_argument("--path-remap", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--per-prompt", type=int, default=2)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    local_root = Path(args.local_root).resolve()
    builders.ROOT = her_final.ROOT = nearmiss.ROOT = str(local_root)   # the builders resolve dataset images under it
    box_root = args.root or str(local_root)
    rows = [json.loads(l) for l in open(args.jsonl, encoding="utf-8")]
    episodes = list(read_pool(Path(args.pool)))
    by_id = {e.episode_id: e for e in episodes}
    algo = args.algo
    bands = None
    if algo in ("her_cur", "her_cur_graph", "graph"):
        w = [float(x) for x in args.bands.split(",")]
        bands = {b: x / sum(w) for b, x in zip(BAND_NAMES, w)}
    k_graph = {"her_cur_graph": int(round(args.k * args.graph_share)), "graph": args.k}.get(algo, 0)
    k_near = args.k if algo in ("nemi", "graph_nemi") else 0   # graph_nemi: stitched prefixes need frames; TODO
    k_own = args.k - k_graph - k_near
    set_path_remap(args.path_remap)
    renderer = GoalRenderer(local_root, out / "goals", client_url_file=args.client_url_file, token=args.render_token) if (k_own or k_graph) else None
    templates = her_final.load_templates()
    banks = {kind: builders.load_submit_templates(kind) for kind in ("here", "near")}
    stats: dict = {"algo": algo, "k": args.k, "k_own": k_own, "k_graph": k_graph, "k_near": k_near, "bands": bands,
                   "pool": str(args.pool), "episodes": len(episodes)}
    demos: List[tuple[str, Demo, dict]] = []      # (kind, demo, row)

    # ---- nearmiss (the original target; no relabel, no rendering) ---------------------
    if k_near:
        cands_n = []
        for e in episodes:
            c = nearmiss.cut_point(e, 2.0)
            if c:
                cands_n.append((e, *c))
        rng.shuffle(cands_n)
        cands_n.sort(key=lambda x: 0 if x[2] == "reach" else 1)
        seen_n, per_n = set(), Counter()
        for e, T, kind, d in cands_n:
            key = f"{e.jsonl_idx}|{'|'.join(a for t in e.turns[:T] for a in t.actions)}"
            if key in seen_n or per_n[e.jsonl_idx] >= args.per_prompt:
                continue
            seen_n.add(key); per_n[e.jsonl_idx] += 1
            dm = nearmiss.make_demo(e, T, kind, rows[e.jsonl_idx], rng, banks)
            dm.target_image = ""
            demos.append(("nearmiss", dm, rows[e.jsonl_idx]))
            if len(demos) >= k_near:
                break
        stats["nearmiss"] = {"candidates": len(cands_n), "kept": len(demos),
                             "by_kind": dict(Counter(kind for _, _, kind, _ in cands_n))}

    # ---- her (own goal = the view at turn N-1) -------------------------------
    cands = [e for e in episodes if her_final.eligible(e, require_images=False)] if k_own else []
    rng.shuffle(cands)
    chosen, sel = her_final.select_episodes(cands, int(k_own * OVERSAMPLE), rng, bands) if k_own else ([], {})
    jobs = []
    for e in chosen:
        K = rows[e.jsonl_idx]["image_detail"]["init_view"]["c2w_intrinsics"]
        jobs.append((e.scene_id, her_final.goal_pose_of(e), np.asarray(K), out / "goals" / f"{e.episode_id}_own.png"))
    if jobs:
        asyncio.run(renderer.render_many(jobs))
    kept, dropped = [], 0
    for e, (_, _, _, path) in zip(chosen, jobs):
        if args.no_filter or frame_ok(path):
            kept.append((e, path))
        else:
            dropped += 1
    kept = kept[:k_own]
    for e, path in kept:
        d = her_final.make_demo(e, rows[e.jsonl_idx], rng, templates)
        d.target_image = str(path)
        demos.append(("her", d, rows[e.jsonl_idx]))
    if k_own:
        stats["own"] = {"eligible": len(cands), "drawn": len(chosen), "dropped_uninformative": dropped, "kept": len(kept),
                        "selection": sel}

    # ---- graph (sibling goals) ------------------------------------------------------
    if k_graph:
        groups = group_by_scene(episodes) if args.group_by == "scene" else group_by_prompt(episodes)
        gc: List[builders.Candidate] = []
        jobs_g = [(groups[p], "graph", 2, 2, args.goal_cap) for p in sorted(groups)]
        if args.workers > 1:
            from multiprocessing import Pool
            with Pool(args.workers) as pool:
                for part in pool.imap_unordered(builders._enumerate_job, jobs_g, chunksize=4):
                    gc.extend(part)
        else:
            for job in jobs_g:
                gc.extend(builders._enumerate_job(job))
        gc = [c for c in gc if c.goal_from_sibling]
        quotas = bands or {"short": 0.34, "medium": 0.33, "long": 0.33}
        chosen_g, sel_g = builders.select(gc, int(k_graph * OVERSAMPLE), "graph", args.per_prompt, quotas, rng, rank="none")
        chosen_g = builders.annotate_plan(chosen_g, by_id, 2)     # s from the view distance; d0/regret via the planner
        jobs = []
        for c in chosen_g:
            K = rows[c.jsonl_idx]["image_detail"]["init_view"]["c2w_intrinsics"]
            jobs.append((by_id[c.episode_id].scene_id, list(c.goal_pose), np.asarray(K), out / "goals" / f"{c.dedup}_sib.png"))
        if jobs:
            asyncio.run(renderer.render_many(jobs))
        kept_g, dropped_g = [], 0
        for c, (_, _, _, path) in zip(chosen_g, jobs):
            if args.no_filter or frame_ok(path):
                kept_g.append((c, path))
            else:
                dropped_g += 1
        kept_g = kept_g[:k_graph]
        for c, path in kept_g:
            c.goal_image = str(path)
            d = builders.candidate_to_demo(c, by_id[c.episode_id], rows[c.jsonl_idx], rng, banks)
            demos.append(("graph", d, rows[c.jsonl_idx]))
        stats["graph"] = {"group_by": args.group_by, "goal_cap": args.goal_cap, "candidates_sibling": len(gc), "drawn": len(chosen_g), "dropped_uninformative": dropped_g,
                          "kept": len(kept_g), "selection": sel_g,
                          "s_hist": dict(sorted(Counter(c.s for c, _ in kept_g).items())),
                          "submit_turn_hist": dict(sorted(Counter(c.T + 1 for c, _ in kept_g).items()))}

    # ---- export ----------------------------------------------------------------------
    rng.shuffle(demos)
    with (out / "demos.jsonl").open("w", encoding="utf-8") as f:
        for i, (kind, d, row) in enumerate(demos):
            goal = f"{box_root}/{os.path.relpath(d.target_image, local_root)}" if d.target_image else ""
            f.write(json.dumps(synthetic_row(row, d, goal, kind, i), ensure_ascii=False) + "\n")
    metas = [d.meta for _, d, _ in demos]
    stats.update({
        "demos": len(demos), "by_kind": dict(Counter(k for k, _, _ in demos)),
        "bands_final": dict(Counter(m["band"] for m in metas)),
        "T_mean": statistics.mean(m["T"] for m in metas) if metas else None,
        "turns_rows": sum(len(d.turns) for _, d, _ in demos),
        "goal_within_threshold_of_original_target": sum(within_threshold(d.target_pose, by_id_target)
                                                        for by_id_target, d in ((by_id[d.demo_id.split(':')[0]].target_pose, d)
                                                                                 for _, d, _ in demos)),
        "templates": {"prev": len(templates), "here": len(banks["here"]), "near": len(banks["near"])},
    })
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    # env spec for the demo phase
    import yaml
    from view_agent.train.graphrl.rl.make_configs import spec
    d = spec("demo", len(demos), list(range(len(demos))), "", box_root, f"demo_{out.name}", demo_mode=True,
             dataset_root=f"{box_root}/{os.path.relpath(Path(args.jsonl).resolve().parent, local_root)}")
    d["envs"][0]["config"]["jsonl_path"] = f"{box_root}/{os.path.relpath(out / 'demos.jsonl', local_root)}"
    yaml.safe_dump(d, (out / "demo.yaml").open("w"), sort_keys=False, width=200)
    print(json.dumps({k: stats[k] for k in ("demos", "by_kind", "bands_final", "T_mean", "turns_rows", "own", "graph") if k in stats}, indent=1))


if __name__ == "__main__":
    main()
