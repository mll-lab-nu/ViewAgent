"""Collect VAGEN summary.json files into the paper's Short / Long / All table.

    python -m view_agent.eval.summarize exps/eval/google_gemini-3.8-flash
    python -m view_agent.eval.summarize exps/eval/<tag> --short-max 2 --json out.json

Walks ``<run_dir>/<corpus>/tag_<task>/`` and prints, per task, the success rate on
short-horizon samples, long-horizon samples and all samples, plus the per-length
histogram. "Horizon" is the length of the ground-truth action sequence of the sample:

    P2V   meta.gt_action_seq_letters
    V2P   meta.option_action_seq_letters[meta.gt_label]
    IVP   gt_action_seq

Short is ``len <= short_max`` (default 5), Long is the rest. The test sets of the default action space
contain lengths 2-10 and IVP success drops sharply past length 5, so that is the cut;
``--short-max 2`` reproduces the paper's original convention. The
sample is recovered from each episode's ``jsonl_idx`` (reset info) and the task's jsonl
(path taken from the rollout's recorded env_config), so nothing has to be re-run.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

TASK_ORDER = ["p2v", "v2p", "ivp"]
CORPUS_ORDER = ["scannet", "ai2thor", "habitat_gs"]
LENGTH_BINS = [(2, 2), (3, 5), (6, 8), (9, 99)]  # the old performance_summary intervals


# ------------------------------------------------------------------ ground-truth horizon
def gt_action_len(row: Dict[str, Any]) -> Optional[int]:
    """Length of the ground-truth action sequence of a dataset row, for any task."""
    seq = row.get("gt_action_seq")
    if isinstance(seq, list):
        return len(seq)
    meta = row.get("meta") or {}
    seq = meta.get("gt_action_seq_letters") or meta.get("gt_action_seq_names") or meta.get("gt_action_seq")
    if isinstance(seq, list):
        return len(seq)
    options = meta.get("option_action_seq_letters") or meta.get("option_action_seq_names") or {}
    label = meta.get("gt_label") or row.get("gt_answer")
    if isinstance(options, dict) and label in options and isinstance(options[label], list):
        return len(options[label])
    if "seq_len" in meta:
        return int(meta["seq_len"])
    return None


def _load_lengths(jsonl_path: Path) -> List[Optional[int]]:
    out: List[Optional[int]] = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(gt_action_len(json.loads(line)))
    return out


def _jsonl_path_of(tag_dir: Path) -> Optional[Path]:
    """The task jsonl, as recorded in any rollout's metrics.json under this tag."""
    for metrics in sorted(tag_dir.glob("*/metrics.json"))[:5]:
        try:
            cfg = json.loads(metrics.read_text()).get("env_config") or {}
        except Exception:
            continue
        p = cfg.get("jsonl_path")
        if p and Path(p).is_file():
            return Path(p)
    return None


# ------------------------------------------------------------------ collection
def _episode_extra(ep: Dict[str, Any], key: str) -> Optional[float]:
    turns = ep.get("per_turn") or []
    if not turns:
        return None
    val = ((turns[-1] or {}).get("info") or {}).get(key)
    return float(val) if isinstance(val, (int, float, bool)) else None


def _rate(flags: List[bool]) -> Optional[float]:
    return (sum(flags) / len(flags)) if flags else None


def _mean(vals: List[Any]) -> float:
    nums = [float(v) for v in vals if isinstance(v, (int, float, bool))]
    return sum(nums) / len(nums) if nums else 0.0


def _dedupe(episodes: List[Dict[str, Any]], tag_dir: Path) -> List[Dict[str, Any]]:
    """One episode per seed, matching what is actually on disk.

    A resumed or re-launched job can append a second rollout for a seed, which leaves the
    summary with more episodes than the task has samples. Rollout directories are the
    ground truth (duplicates are pruned there), and among what remains the earliest
    rollout_id -- the directory name is the launch timestamp -- wins.
    """
    on_disk = {m.parent.name for m in tag_dir.glob("*/metrics.json")}
    if on_disk:
        episodes = [e for e in episodes if e.get("rollout_id") in on_disk]
    seen, out = set(), []
    for e in sorted(episodes, key=lambda e: e.get("rollout_id") or ""):
        if e.get("seed") in seen:
            continue
        seen.add(e.get("seed"))
        out.append(e)
    return out


def collect(run_dir: Path, short_max: int = 5) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for summary in sorted(run_dir.glob("*/tag_*/summary.json")):
        tag_dir = summary.parent
        corpus = tag_dir.parent.name
        task = tag_dir.name[len("tag_"):]
        data = json.loads(summary.read_text())
        episodes = _dedupe(data.get("episodes") or [], tag_dir)
        jsonl = _jsonl_path_of(tag_dir)
        lengths = _load_lengths(jsonl) if jsonl else []

        short: List[bool] = []
        long_: List[bool] = []
        per_len: Dict[int, List[bool]] = defaultdict(list)
        unknown = 0
        for ep in episodes:
            ok = bool(ep.get("success"))
            info0 = ((ep.get("per_turn") or [{}])[0] or {}).get("info") or {}
            idx = info0.get("jsonl_idx")
            length = lengths[idx] if isinstance(idx, int) and 0 <= idx < len(lengths) else None
            if length is None:
                unknown += 1
                continue
            per_len[length].append(ok)
            (short if length <= short_max else long_).append(ok)

        row: Dict[str, Any] = {
            "corpus": corpus,
            "task": task,
            "n": len(episodes),
            "short": _rate(short), "n_short": len(short),
            "long": _rate(long_), "n_long": len(long_),
            "all": _rate([bool(e.get("success")) for e in episodes]) or 0.0,
            "avg_reward": _mean([e.get("cumulative_reward") for e in episodes]),
            "avg_turns": _mean([e.get("num_turns") for e in episodes]),
            "empty": sum(1 for e in episodes if e.get("finish_reason") == "empty_generation"),
            "errors": len(data.get("error_rollouts") or []),
            "unknown_len": unknown,
            "by_length": {str(k): {"n": len(v), "success": _rate(v)} for k, v in sorted(per_len.items())},
            "by_bin": {
                f"{lo}-{hi}" if lo != hi else str(lo): {
                    "n": sum(len(per_len[k]) for k in per_len if lo <= k <= hi),
                    "success": _rate([x for k in per_len if lo <= k <= hi for x in per_len[k]]),
                }
                for lo, hi in LENGTH_BINS
            },
        }
        for key in ("submitted", "format_compliance"):
            vals = [v for v in (_episode_extra(e, key) for e in episodes) if v is not None]
            if vals:
                row[key] = sum(vals) / len(vals)
        rows.append(row)

    def order(r):
        c = CORPUS_ORDER.index(r["corpus"]) if r["corpus"] in CORPUS_ORDER else 99
        t = next((i for i, t in enumerate(TASK_ORDER) if r["task"].endswith(t)), 99)
        return (c, t)

    rows.sort(key=order)
    return rows


# ------------------------------------------------------------------ rendering
def _pct(x: Optional[float]) -> str:
    return "-" if x is None else f"{100 * x:5.1f}"


def render(rows: List[Dict[str, Any]], short_max: int) -> str:
    lines = [
        f"Success rate (%). Short = GT action length <= {short_max}, Long = > {short_max}.",
        "",
        "| corpus | task | n | Short | Long | All | n_short/n_long | empty | errors | avg_turns |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    overall: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        lines.append(
            f"| {r['corpus']} | {r['task']} | {r['n']} | {_pct(r['short'])} | {_pct(r['long'])} | {_pct(r['all'])} "
            f"| {r['n_short']}/{r['n_long']} | {r['empty']} | {r['errors']} | {r['avg_turns']:.2f} |"
        )
        overall[r["corpus"]].append(r["all"])
    for corpus, vals in overall.items():
        lines.append(f"| {corpus} | overall | | | | {_pct(sum(vals) / len(vals))} | | | | |")

    lines += ["", "Success by GT action length:", ""]
    lengths = sorted({int(k) for r in rows for k in r["by_length"]})
    lines.append("| corpus | task | " + " | ".join(str(k) for k in lengths) + " | " + " | ".join(b for b in rows[0]["by_bin"]) + " |" if rows else "")
    if rows:
        lines.append("|---|---|" + "---|" * (len(lengths) + len(rows[0]["by_bin"])))
        for r in rows:
            cells = [_pct(r["by_length"].get(str(k), {}).get("success")) if str(k) in r["by_length"] else "-" for k in lengths]
            cells += [_pct(v["success"]) for v in r["by_bin"].values()]
            lines.append(f"| {r['corpus']} | {r['task']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--short-max", type=int, default=5, help="Short = GT action length <= this (paper's legacy data: 2)")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    rows = collect(args.run_dir, short_max=args.short_max)
    print(render(rows, args.short_max))
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
