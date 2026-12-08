"""The paper's result table from VAGEN eval dumps: Short / Long / All by unified view distance.

    python -m view_agent.eval.paper_table exps/eval/<tag>/scannet_test [--json out.json]
    python -m view_agent.eval.paper_table <dump_dir> --short_by gt_len [--short_max_len 2]

Walks ``<dump_dir>/tag_*/summary.json``. Short / Long follow the paper (Sec. 2.3, App. B.6):
the unified view distance ``d = sqrt((d_pos / 0.5 m)^2 + (d_rot / 30 deg)^2)`` between the
row's initial and target cameras, Short = d < 3. P2V / V2P report accuracy; IVP reports the
submitted-pose success (Default) and, from the same rollouts, No-Submit (App. B.4: any
observed pose -- initial view or end of a turn -- within the thresholds, read from the
``success_no_submit`` key of the episode's last info). Rows are recovered from each episode's
``jsonl_idx`` and the jsonl recorded in its metrics.json, so nothing is re-run.

``--short_by gt_len`` splits by the ground-truth action count instead (Short = at most
``--short_max_len`` actions; the paper's AI2-THOR / Habitat-GS tables, App. F, use 2): the
IVP row's ``gt_action_seq``, or the P2V / V2P row's ground-truth option sequence.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

STEP_T, STEP_R, SHORT_D = 0.5, 30.0, 3.0


def view_distance(row: Dict[str, Any]) -> Optional[float]:
    """Unified view distance d between a row's initial and target cameras (None if absent)."""
    det = row.get("image_detail") or {}
    a, b = det.get("init_view"), det.get("target_view")
    if not a or not b or a.get("c2w_extrinsics") is None or b.get("c2w_extrinsics") is None:
        return None
    A, B = np.asarray(a["c2w_extrinsics"], float), np.asarray(b["c2w_extrinsics"], float)
    d_pos = float(np.linalg.norm(A[:3, 3] - B[:3, 3]))
    cos = (np.trace(A[:3, :3].T @ B[:3, :3]) - 1.0) / 2.0
    d_rot = math.degrees(math.acos(float(np.clip(cos, -1.0, 1.0))))
    return math.hypot(d_pos / STEP_T, d_rot / STEP_R)


def gt_length(row: Dict[str, Any]) -> Optional[int]:
    """Number of ground-truth actions of a row (IVP ``gt_action_seq``, or the P2V / V2P GT option)."""
    seq = row.get("gt_action_seq")
    if seq is None:
        meta = row.get("meta") or {}
        seq = meta.get("gt_action_seq_letters")
        if seq is None:
            options = meta.get("option_action_seq_letters") or {}
            seq = options.get(meta.get("gt_label")) if isinstance(options, dict) else None
    return None if seq is None else len(seq)


def _distances(jsonl: Path) -> List[Optional[float]]:
    return [view_distance(json.loads(line)) for line in open(jsonl, encoding="utf-8") if line.strip()]


def _gt_lengths(jsonl: Path) -> List[Optional[int]]:
    return [gt_length(json.loads(line)) for line in open(jsonl, encoding="utf-8") if line.strip()]


def _jsonl_of(tag_dir: Path) -> Optional[Path]:
    for metrics in sorted(tag_dir.glob("*/metrics.json"))[:5]:
        p = (json.loads(metrics.read_text()).get("env_config") or {}).get("jsonl_path")
        if p and Path(p).is_file():
            return Path(p)
    return None


def _rate(flags: List[bool]) -> Optional[float]:
    return sum(flags) / len(flags) if flags else None


def collect(dump_dir: Path, short_by: str = "distance", short_max_len: int = 2) -> List[Dict[str, Any]]:
    if short_by not in ("distance", "gt_len"):
        raise ValueError(f"short_by must be distance or gt_len, got {short_by!r}")
    out = []
    for summary in sorted(dump_dir.glob("tag_*/summary.json")):
        tag_dir = summary.parent
        episodes = json.loads(summary.read_text()).get("episodes") or []
        jsonl = _jsonl_of(tag_dir)
        key = (_distances if short_by == "distance" else _gt_lengths)(jsonl) if jsonl else []
        by = {"default": {"short": [], "long": [], "all": []}, "no_submit": {"short": [], "long": [], "all": []}}
        has_no_submit = False
        seen = set()
        for ep in sorted(episodes, key=lambda e: e.get("rollout_id") or ""):
            if ep.get("seed") in seen:          # a resumed job can leave two rollouts for a seed
                continue
            seen.add(ep.get("seed"))
            turns = ep.get("per_turn") or [{}]
            idx = ((turns[0] or {}).get("info") or {}).get("jsonl_idx")
            last = (turns[-1] or {}).get("info") or {}
            d = key[idx] if isinstance(idx, int) and 0 <= idx < len(key) else None
            is_short = (d < SHORT_D) if short_by == "distance" else (d is not None and d <= short_max_len)
            band = None if d is None else ("short" if is_short else "long")
            flags = {"default": bool(ep.get("success"))}
            if "success_no_submit" in last:
                has_no_submit = True
                flags["no_submit"] = bool(last["success_no_submit"])
            for metric, ok in flags.items():
                by[metric]["all"].append(ok)
                if band:
                    by[metric][band].append(ok)
        row = {"task": tag_dir.name[len("tag_"):], "n": len(seen), "jsonl": str(jsonl) if jsonl else None,
               "n_short": len(by["default"]["short"]), "n_long": len(by["default"]["long"])}
        for metric in ("default", "no_submit") if has_no_submit else ("default",):
            row[metric] = {k: _rate(v) for k, v in by[metric].items()}
        out.append(row)
    return out


def render(rows: List[Dict[str, Any]], short_by: str = "distance", short_max_len: int = 2) -> str:
    pct = lambda x: "-" if x is None else f"{100 * x:.1f}"
    head = ("Success (%). Short = unified view distance d < 3, Long = d >= 3 (paper Sec. 2.3)." if short_by == "distance"
            else f"Success (%). Short = ground-truth length <= {short_max_len} actions, Long = longer (paper App. F).")
    lines = [head, "",
             "| task | metric | n | Short | Long | All | n_short / n_long |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        for metric in ("default", "no_submit"):
            if metric in r:
                m = r[metric]
                lines.append(f"| {r['task']} | {metric} | {r['n']} | {pct(m['short'])} | {pct(m['long'])} | "
                             f"{pct(m['all'])} | {r['n_short']} / {r['n_long']} |")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump_dir", type=Path)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--short_by", choices=("distance", "gt_len"), default="distance")
    ap.add_argument("--short_max_len", type=int, default=2)
    args = ap.parse_args(argv)
    rows = collect(args.dump_dir, args.short_by, args.short_max_len)
    for r in rows:
        r["short_by"] = args.short_by if args.short_by == "distance" else f"gt_len<={args.short_max_len}"
    print(render(rows, args.short_by, args.short_max_len))
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
