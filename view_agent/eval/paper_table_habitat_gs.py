"""Table 32 (paper App. F.2) from VAGEN eval dumps: Habitat-GS Short / Long / All.

    python -m view_agent.eval.paper_table_habitat_gs exps/eval/<tag>/habitat_gs_test [--json out.json]

Same reader as ``paper_table`` (rows recovered from ``jsonl_idx`` + the jsonl in metrics.json,
duplicate seeds of a resumed job dropped, No-Submit from ``success_no_submit``), but the bands
are the paper's Habitat-GS ones: by ground-truth path length, Short <= 5 actions, Long >= 6
(the released split has no path shorter than 3; 64 / 134 of 198 pairs). The unified view
distance of ``paper_table`` is not used here: with a per-scene step it is not comparable across
scenes. Also prints Overall = mean of the three All columns, and a per-family split
(InteriorGS ``interior_*`` vs the Habitat-GS authors' own reconstructions ``scene01``-``scene65``,
labelled ``sceneNN`` after their id pattern), which the paper reports descriptively.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

SHORT_MAX = 5


def _lengths(jsonl: Path) -> List[Dict[str, Any]]:
    out = []
    for line in open(jsonl, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            out.append({"len": len((r.get("meta") or {}).get("gt_action_seq_letters") or []),
                        "family": "interior" if str(r.get("scene_id", "")).startswith("interior_") else "sceneNN"})
    return out


def collect(dump_dir: Path) -> List[Dict[str, Any]]:
    from view_agent.eval.paper_table import _jsonl_of, _rate

    out = []
    for summary in sorted(dump_dir.glob("tag_*/summary.json")):
        tag_dir = summary.parent
        episodes = json.loads(summary.read_text()).get("episodes") or []
        jsonl = _jsonl_of(tag_dir)
        info = _lengths(jsonl) if jsonl else []
        keys = ("short", "long", "all", "interior", "sceneNN")
        by = {m: {k: [] for k in keys} for m in ("default", "no_submit")}
        has_ns, seen = False, set()
        for ep in sorted(episodes, key=lambda e: e.get("rollout_id") or ""):
            if ep.get("seed") in seen:
                continue
            seen.add(ep.get("seed"))
            turns = ep.get("per_turn") or [{}]
            idx = ((turns[0] or {}).get("info") or {}).get("jsonl_idx")
            last = (turns[-1] or {}).get("info") or {}
            rec = info[idx] if isinstance(idx, int) and 0 <= idx < len(info) else None
            flags = {"default": bool(ep.get("success"))}
            if "success_no_submit" in last:
                has_ns = True
                flags["no_submit"] = bool(last["success_no_submit"])
            for m, ok in flags.items():
                by[m]["all"].append(ok)
                if rec is not None and rec["len"] > 0:
                    by[m]["short" if rec["len"] <= SHORT_MAX else "long"].append(ok)
                    by[m][rec["family"]].append(ok)
        row = {"task": tag_dir.name[len("tag_"):], "n": len(seen), "jsonl": str(jsonl) if jsonl else None,
               "n_short": len(by["default"]["short"]), "n_long": len(by["default"]["long"]),
               "n_interior": len(by["default"]["interior"]), "n_sceneNN": len(by["default"]["sceneNN"])}
        for m in ("default", "no_submit") if has_ns else ("default",):
            row[m] = {k: _rate(v) for k, v in by[m].items()}
        out.append(row)
    return out


def render(rows: List[Dict[str, Any]]) -> str:
    pct = lambda x: "-" if x is None else f"{100 * x:.1f}"
    lines = ["Success (%). Short = GT path <= 5 actions, Long >= 6 (paper Table 32).", "",
             "| task | metric | n | S | L | All | InteriorGS | sceneNN | n_S / n_L |", "|---|---|---|---|---|---|---|---|---|"]
    alls = []
    for r in rows:
        for m in ("default", "no_submit"):
            if m in r:
                x = r[m]
                lines.append(f"| {r['task']} | {m} | {r['n']} | {pct(x['short'])} | {pct(x['long'])} | {pct(x['all'])} | "
                             f"{pct(x['interior'])} | {pct(x['sceneNN'])} | {r['n_short']} / {r['n_long']} |")
                if m == "default" and x["all"] is not None:
                    alls.append(x["all"])
    if len(alls) == 3:
        lines += ["", f"Overall (mean of the three All columns): {100 * sum(alls) / 3:.1f}"]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump_dir", type=Path)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)
    rows = collect(args.dump_dir)
    print(render(rows))
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
