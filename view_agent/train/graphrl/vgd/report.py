"""Summary of an experiment directory: graph growth (Table 20), replay validity (Table 19),
action composition (Fig. 10), distillation data and SFT selection per round, final model.

    python -m view_agent.train.graphrl.vgd.report --exp <exp dir> [--json out.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from view_agent.train.graphrl.vgd.replay import format_table


def _load(p: Path):
    return json.loads(p.read_text()) if p.is_file() else None


def collect(exp: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {"exp": str(exp), "rounds": []}
    for it in sorted(exp.glob("iter_*")):
        r: Dict[str, Any] = {"round": it.name}
        for stage in ("rl", "graph", "sft_data", "sft"):
            d = _load(it / stage / "DONE.json")
            if d:
                r[stage] = d
        st = _load(it / "sft_data" / "stats.json")
        if st:
            r["data_stats"] = {k: st.get(k) for k in ("datasets", "planning", "view_diff", "view_diff_mcq", "success_only",
                                                      "action_dist", "action_dist_mcq") if k in st}
        out["rounds"].append(r)
    out["final_rl"] = _load(exp / "final_rl" / "DONE.json")
    out["final"] = _load(exp / "FINAL.json")
    for gname in ("graph", "graph_chain"):
        snaps = sorted((exp / gname / "snapshots").glob("iter*")) if (exp / gname / "snapshots").is_dir() else []
        if snaps:
            out[gname] = {s.name: {"stats": _load(s / "stats.json"), "validity": _load(s / "validity.json")} for s in snaps}
    return out


def tables(rep: Dict[str, Any]) -> str:
    lines: List[str] = []
    for gname in ("graph", "graph_chain"):
        g = rep.get(gname)
        if not g:
            continue
        lines += [f"## {gname}: growth (Table 20)", "| Round | Scenes | Nodes | Edges | Avg nodes/scene | Avg actions/edge |",
                  "|---|---|---|---|---|---|"]
        for name, v in g.items():
            s = v["stats"] or {}
            lines.append(f"| {name} | {s.get('scenes')} | {s.get('nodes')} | {s.get('edges')} | "
                         f"{s.get('avg_nodes_per_scene', 0):.1f} | {s.get('avg_actions_per_edge', 0):.2f} |")
        val = {n: v["validity"] for n, v in g.items() if v.get("validity")}
        if val:
            lines += ["", f"## {gname}: replay validity (Table 19)", format_table(val)]
        shares = {n: (v["stats"] or {}).get("action_share_pct") for n, v in g.items()}
        acts = sorted({a for s in shares.values() if s for a in s})
        if acts:
            lines += ["", f"## {gname}: action composition, % of edge action records (Fig. 10)",
                      "| Action | " + " | ".join(shares) + " |", "|---|" + "---|" * len(shares)]
            for a in acts:
                lines.append(f"| {a} | " + " | ".join(str((s or {}).get(a, 0.0)) for s in shares.values()) + " |")
        lines.append("")
    lines += ["## rounds", "| Round | RL model | SFT data | SFT best eval loss |", "|---|---|---|---|"]
    for r in rep["rounds"]:
        lines.append(f"| {r['round']} | {(r.get('rl') or {}).get('model', '-')} | {(r.get('sft_data') or {}).get('datasets', '-')} | "
                     f"{(r.get('sft') or {}).get('eval_loss', '-')} |")
    if rep.get("final"):
        lines += ["", f"final model: {rep['final']['model']}"]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    rep = collect(Path(args.exp))
    print(tables(rep))
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
