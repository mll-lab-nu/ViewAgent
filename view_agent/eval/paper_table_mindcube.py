"""MindCube accuracy from VAGEN eval dumps: All and by MindCube setting (among / around / rotation).

    python -m view_agent.eval.paper_table_mindcube <eval_data_parallel.sh output>/rollouts [--json out.json]

The table of ``examples/eval_checkpoint/eval_data_parallel.sh`` for a MindCube eval (``PAPER_TABLE_MODULE``): the
ScanNet table's Short / Long bands need the rows' camera poses, which MindCube questions do not have. Accuracy is
the evaluator's success flag. The setting of an episode is the one its reset info records, else the prefix of
the question id. Like ``paper_table``, it drops the duplicate seeds that a resumed job can leave.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

SETTINGS = ("among", "around", "rotation")


def _setting(info: Dict[str, Any]) -> Optional[str]:
    s = info.get("setting") or str(info.get("id") or "").split("_", 1)[0]
    return s if s in SETTINGS else None


def collect(dump_dir: Path) -> List[Dict[str, Any]]:
    out = []
    for summary in sorted(dump_dir.glob("tag_*/summary.json")):
        episodes = json.loads(summary.read_text()).get("episodes") or []
        by: Dict[str, List[bool]] = {k: [] for k in SETTINGS + ("all",)}
        seen = set()
        for ep in sorted(episodes, key=lambda e: e.get("rollout_id") or ""):
            if ep.get("seed") in seen:          # a resumed job can leave two rollouts for a seed
                continue
            seen.add(ep.get("seed"))
            info = ((ep.get("per_turn") or [{}])[0] or {}).get("info") or {}
            ok = bool(ep.get("success"))
            by["all"].append(ok)
            s = _setting(info)
            if s:
                by[s].append(ok)
        out.append({"task": summary.parent.name[len("tag_"):], "n": len(seen),
                    "n_by_setting": {s: len(by[s]) for s in SETTINGS},
                    "default": {k: (sum(v) / len(v) if v else None) for k, v in by.items()}})
    return out


def render(rows: List[Dict[str, Any]]) -> str:
    pct = lambda x: "-" if x is None else f"{100 * x:.1f}"
    lines = ["Accuracy (%) on MindCube, by setting.", "",
             "| task | n | Among | Around | Rotation | All | n among / around / rotation |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        m, n = r["default"], r["n_by_setting"]
        lines.append(f"| {r['task']} | {r['n']} | {pct(m['among'])} | {pct(m['around'])} | {pct(m['rotation'])} | "
                     f"{pct(m['all'])} | {n['among']} / {n['around']} / {n['rotation']} |")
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
