"""How much room the union graph leaves over single trajectories, measured on a pool.

    python -m view_agent.train.graphrl.sft_gen.graph.headroom --pool exps/pools/d0_scannet.jsonl [--regret]

Per prompt (all its episodes): junction nodes shared by >= 2 episodes; episodes that the
union graph reaches some node of in fewer atomic steps than they took (a shortcut); the
saving. With ``--regret`` also the sibling-goal test: for each episode prefix, is the
lowest regret R(P, g) = L + d*(s_T, g) - d*(s_0, g) over goals visited by SIBLINGS lower
than over goals on the episode's own path? Regret needs the planner and is slow, so it
runs on a sample of prompts (``--regret-prompts``).
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter
from pathlib import Path
from typing import Dict, List

from view_agent.train.graphrl.sft_gen._common.view_graph import ViewGraph, build_graph
from view_agent.train.graphrl.sft_gen._common.nav import nav_distance
from view_agent.train.graphrl.sft_gen._common.pool import Episode, group_by_prompt, read_pool


def regret_stats(g: ViewGraph, episodes: List[Episode], max_goals: int = 40, rng: random.Random | None = None) -> dict:
    rng = rng or random.Random(0)
    wins = total = 0
    by_ep = {e.episode_id: e for e in episodes}
    node_pose = {k: n.pose for k, n in g.nodes.items() if n.rendered}
    for eid, steps in g.paths.items():
        if not steps:
            continue
        own_keys = {g.init_key} | {s.dst for s in steps}
        sib_keys = [k for k in node_pose if k not in own_keys]
        if not sib_keys:
            continue
        s0 = by_ep[eid].init_pose
        # every turn boundary is a prefix
        boundaries = sorted({i + 1 for i, s in enumerate(steps) if i + 1 == len(steps) or steps[i + 1].turn != s.turn})
        for L in boundaries:
            sT = g.nodes[steps[L - 1].dst].pose
            own_goals = [k for k in own_keys if k != g.init_key]
            cand_sib = rng.sample(sib_keys, min(max_goals, len(sib_keys)))
            cand_own = rng.sample(own_goals, min(max_goals, len(own_goals))) if own_goals else []
            def regret(k):
                gpose = node_pose.get(k) or g.nodes[k].pose
                return L + nav_distance(sT, gpose) - nav_distance(s0, gpose)
            best_sib = min(regret(k) for k in cand_sib)
            best_own = min(regret(k) for k in cand_own) if cand_own else None
            total += 1
            if best_own is None or best_sib < best_own:
                wins += 1
    return {"prefixes": total, "sibling_goal_lower_regret": wins}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", default=None, help="write per-prompt stats as JSONL")
    ap.add_argument("--regret", action="store_true")
    ap.add_argument("--regret-prompts", type=int, default=100)
    args = ap.parse_args()

    groups = group_by_prompt(read_pool(Path(args.pool)))
    rows: List[dict] = []
    for idx, eps in sorted(groups.items()):
        g = build_graph(eps)
        rows.append(g.stats())
    n = len(rows)
    agg = {
        "prompts": n,
        "episodes_per_prompt": statistics.mean(r["episodes"] for r in rows),
        "nodes_mean": statistics.mean(r["nodes"] for r in rows),
        "rendered_nodes_mean": statistics.mean(r["rendered_nodes"] for r in rows),
        "edges_mean": statistics.mean(r["edges"] for r in rows),
        "junction_nodes_mean": statistics.mean(r["junction_nodes"] for r in rows),
        "prompts_with_junction": sum(r["junction_nodes"] > 0 for r in rows) / n,
        "prompts_with_shortcut": sum(r["episodes_with_shortcut"] > 0 for r in rows) / n,
        "episodes_with_shortcut": sum(r["episodes_with_shortcut"] for r in rows) / sum(r["episodes"] for r in rows),
        "prompts_with_cross_shortcut": sum(r["episodes_with_cross_shortcut"] > 0 for r in rows) / n,
        "episodes_with_cross_shortcut": sum(r["episodes_with_cross_shortcut"] for r in rows) / sum(r["episodes"] for r in rows),
        "max_cross_saving_hist": dict(sorted(Counter(r["max_cross_saving"] for r in rows).items())),
        "max_saving_hist": dict(sorted(Counter(r["max_saving"] for r in rows).items())),
        "prompts_target_reached": sum(bool(r["target_reached"]) for r in rows) / n,
    }
    if args.regret:
        rng = random.Random(0)
        sample = rng.sample(sorted(groups), min(args.regret_prompts, len(groups)))
        tot = Counter()
        for idx in sample:
            tot.update(regret_stats(build_graph(groups[idx]), groups[idx], rng=rng))
        agg["regret"] = {**tot, "sibling_lower_frac": (tot["sibling_goal_lower_regret"] / tot["prefixes"]) if tot["prefixes"] else None,
                         "prompts_sampled": len(sample)}
    print(json.dumps(agg, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
