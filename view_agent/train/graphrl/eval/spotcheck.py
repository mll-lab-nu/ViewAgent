"""Draw demonstrations for a manual look at the kept think text under the new goal.

    python -m view_agent.train.graphrl.eval.spotcheck --sft exps/sft/d0_graph_k1024 --n 50 --out exps/sft/d0_graph_k1024/spotcheck.md

For each sampled demonstration the markdown lists the goal (distance from init, submit
distance s, regret), the frames (target = the hindsight goal's view, the submit view), and
every kept turn's think and answer. Mark a turn ``target-appearance`` when its think
describes the ORIGINAL target's look ("the red sofa in the target") -- that sentence is
false under the new goal, and neither regret nor a logprob score can see it. The two arms
are read with the same rubric; report the rate per arm before the SFT run.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from view_agent.train.graphrl.sft_gen._common.pool import sections_of


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True, help="builder output dir (sft.json + demos.json)")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    d = Path(args.sft)
    rows = json.loads((d / "sft.json").read_text(encoding="utf-8"))
    by_demo = defaultdict(list)
    for r in rows:
        by_demo[r["meta"]["demo_id"]].append(r)
    ids = sorted(by_demo)
    rng = random.Random(args.seed)
    picked = rng.sample(ids, min(args.n, len(ids)))
    lines = [f"# Spot check: {d.name} ({len(picked)} of {len(ids)} demos)", "",
             "Rubric per turn: `ok` / `target-appearance` (reasoning describes the ORIGINAL target's look, "
             "false under the new goal) / `direction-conflict` (reasoning plans a move the answer does not take) / `other`.", ""]
    for did in picked:
        turns = sorted(by_demo[did], key=lambda r: r["meta"]["turn"])
        m = turns[0]["meta"]
        lines.append(f"## {did}")
        lines.append(f"prompt {m['jsonl_idx']} | T={m['T']} L={m['L']} s={m['s']} d0={m['d0']} band={m['band']} "
                     f"regret={m['regret']} sibling_goal={m['goal_from_sibling']}")
        lines.append(f"target frame: `{turns[0]['images'][0]}`")
        for r in turns:
            a = r["messages"][2]["content"]
            prefix = a[: a.rfind("<answer>")] if "<answer>" in a else a
            sec = sections_of(prefix)
            answer = a.split("<answer>")[-1].replace("</answer>", "").strip()
            lines.append(f"- turn {r['meta']['turn']}  view `{r['images'][-1]}`")
            if sec["perception"] or sec["reasoning"]:
                lines.append(f"  - perception: {sec['perception'].replace(chr(10), ' ')[:400] or '(none)'}")
                lines.append(f"  - reasoning: {sec['reasoning'].replace(chr(10), ' ')[:500] or '(none)'}")
            else:
                lines.append(f"  - think: {sec['think'].replace(chr(10), ' ')[:600] or '(none)'}")
            lines.append(f"  - answer: `{answer}`")
            lines.append("  - verdict: [ ]")
        lines.append("")
    text = "\n".join(lines)
    out = Path(args.out) if args.out else d / "spotcheck.md"
    out.write_text(text, encoding="utf-8")
    print(f"{out}: {len(picked)} demos")


if __name__ == "__main__":
    main()
