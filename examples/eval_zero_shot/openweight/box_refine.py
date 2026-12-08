#!/usr/bin/env python3
"""The paper's post-hoc answer refinement for GLM-4.6V, applied to a VAGEN eval dump (P2V / V2P only).

GLM-4.6V tends to answer the multiple-choice tasks in its native answer box (``<|begin_of_box|>C<|end_of_box|>``)
or with a bare letter instead of ``<action>answer(C)</action>``, which the strict parser scores 0. The paper's
GLM-4.6V row re-parsed such replies after the run (ViewAgent repo,
view_suite/analysis/proxy_analysis/performance_summary/glm_refine.py). This script applies that rule unchanged:

  * only P2V / V2P episodes whose strict parse found no answer (empty ``parsed_answer``) are touched;
  * the raw reply (stripped) is matched against the paper's five patterns, in order, first match wins;
  * the extracted letter is compared with the row's ``gt_answer`` (looked up by ``jsonl_idx``, else ``sample_id``);
  * a match counts as format-correct (format_reward 0.1) and, if right, as a success (answer_reward 1.0).

IVP and every other task are copied unchanged (strict). Both tasks are single-turn, so this post-hoc pass gives
the same result as a lenient parser in the environment would have.

    python openweight/box_refine.py <dump_dir> <out_dir> [--json stats.json] [--jsonl-root DIR]

<dump_dir> is the eval's rollouts directory (tag_*/summary.json and tag_*/<rollout>/metrics.json). <out_dir> gets
the same layout without images (summary.json and metrics.json only), ready for
``python -m view_agent.eval.paper_table <out_dir>``. ``--jsonl-root DIR`` reads the test jsonl from
DIR/<basename> when the path recorded in metrics.json does not exist (a dump copied off the eval host); the
copied metrics.json then records that path, so the paper table finds it too.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# the paper's patterns (glm_refine.py _ANSWER_PATTERNS), same order, same flags
ANSWER_PATTERNS = [
    ("action_answer", re.compile(r"<action>\s*answer\(([A-D])\)\s*</action>")),   # <action>answer(X)</action>
    ("answer_call", re.compile(r"answer\(([A-D])\)")),                            # e.g. box-wrapped <action>answer(X)</action>
    ("box_answer_call", re.compile(r"<\|begin_of_box\|>\s*answer\(([A-D])\)\s*<\|end_of_box\|>")),
    ("box_letter", re.compile(r"<\|begin_of_box\|>\s*([A-D])\s*<\|end_of_box\|>")),  # <|begin_of_box|>X<|end_of_box|>
    ("bare_letter", re.compile(r"^([A-D])$")),                                       # the whole reply is one letter
]
RULE = "paper glm_refine.py (P2V / V2P replies without a parsed answer; 5 patterns; IVP strict)"


def extract_answer(raw: str) -> Tuple[Optional[str], Optional[str]]:
    """(letter, pattern name) of the first pattern that matches the stripped reply, else (None, None)."""
    text = (raw or "").strip()
    for name, pattern in ANSWER_PATTERNS:
        m = pattern.search(text)
        if m:
            return m.group(1), name
    return None, None


def is_mcq_tag(tag_dir_name: str) -> bool:
    t = tag_dir_name.lower()
    return any(k in t for k in ("p2v", "v2p", "path_to_view", "view_to_path"))


def _transcript_reply(rollout_dir: Path) -> str:
    """The paper's fallback when the info has no raw_response: the first ASSISTANT line of transcript.txt."""
    tr = rollout_dir / "transcript.txt"
    if not tr.is_file():
        return ""
    for line in tr.read_text(encoding="utf-8", errors="replace").split("\n"):
        if line.startswith("ASSISTANT: ") or line.startswith("A: "):
            return line.split(": ", 1)[1] if ": " in line else ""
    return ""


def _resolve_jsonl(recorded: Optional[str], jsonl_root: Optional[Path]) -> Optional[Path]:
    if recorded and Path(recorded).is_file():
        return Path(recorded)
    if recorded and jsonl_root is not None and (jsonl_root / Path(recorded).name).is_file():
        return jsonl_root / Path(recorded).name
    return None


def _gt_indexes(jsonl: Path) -> Tuple[Dict[int, str], Dict[str, str]]:
    by_idx, by_sample = {}, {}
    with open(jsonl, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            item = json.loads(line)
            gt = item.get("gt_answer")
            if gt:
                by_idx[i] = str(gt).strip()
                if item.get("sample_id"):
                    by_sample[str(item["sample_id"])] = str(gt).strip()
    return by_idx, by_sample


def refine_tag(src: Path, dst: Path, jsonl_root: Optional[Path]) -> Dict:
    """Copy one tag dir's summary.json and metrics.json to dst, refining it if it is a P2V / V2P tag."""
    dst.mkdir(parents=True, exist_ok=True)
    summary = json.loads((src / "summary.json").read_text())
    mcq = is_mcq_tag(src.name)
    metrics: Dict[str, dict] = {}
    jsonl = None
    for mf in sorted(src.glob("*/metrics.json")):
        m = json.loads(mf.read_text())
        rec = (m.get("env_config") or {}).get("jsonl_path")
        path = _resolve_jsonl(rec, jsonl_root)
        if path is not None and str(path) != rec:
            m.setdefault("env_config", {})["jsonl_path"] = str(path)
        jsonl = jsonl or path
        metrics[mf.parent.name] = m
    stats = {"refined": mcq, "episodes": len(summary.get("episodes") or []), "jsonl": str(jsonl) if jsonl else None}
    if mcq:
        if jsonl is None:
            raise SystemExit(f"{src.name}: test jsonl not found (pass --jsonl-root)")
        by_idx, by_sample = _gt_indexes(jsonl)
        n = {"strict_parsed": 0, "strict_correct": 0, "fixed": 0, "fixed_correct": 0, "no_answer": 0, "no_gt": 0}
        patterns: Dict[str, int] = {}
        for ep in summary.get("episodes") or []:
            turns = ep.get("per_turn") or []
            if len(turns) < 2:
                n["no_answer"] += 1
                continue
            info0 = turns[0].get("info") or {}
            last = turns[-1].setdefault("info", {})
            if last.get("parsed_answer"):
                n["strict_parsed"] += 1
                n["strict_correct"] += bool(ep.get("success"))
                continue
            raw = last.get("raw_response") or _transcript_reply(src / str(ep.get("rollout_id")))
            letter, pat = extract_answer(raw)
            if letter is None:
                n["no_answer"] += 1
                continue
            idx, sid = info0.get("jsonl_idx"), info0.get("sample_id")
            gt = by_idx.get(idx) if isinstance(idx, int) and idx in by_idx else by_sample.get(str(sid)) if sid else None
            if not gt:
                n["no_gt"] += 1
                continue
            ok = letter.upper() == gt.upper()
            fix = {"parsed_answer": letter, "answer_correct": ok, "format_reward": 0.1,
                   "answer_reward": 1.0 if ok else 0.0, "total_reward": 0.1 + (1.0 if ok else 0.0),
                   "success": ok, "_refined": pat}
            last.update(fix)
            turns[-1]["success"] = ok
            turns[-1]["reward"] = fix["total_reward"]
            ep["success"], ep["cumulative_reward"] = ok, fix["total_reward"]
            m = metrics.get(str(ep.get("rollout_id")))
            if m is not None:
                if m.get("infos"):
                    m["infos"][-1].update(fix)
                if m.get("rewards"):
                    m["rewards"][-1] = fix["total_reward"]
                m["success"], m["cumulative_reward"] = ok, fix["total_reward"]
            n["fixed"] += 1
            n["fixed_correct"] += ok
            patterns[pat] = patterns.get(pat, 0) + 1
        eps = summary.get("episodes") or []
        if eps:
            summary["success_rate"] = sum(bool(e.get("success")) for e in eps) / len(eps)
            summary["avg_cumulative_reward"] = sum(float(e.get("cumulative_reward") or 0) for e in eps) / len(eps)
        summary["_refined"] = RULE
        stats.update(n, patterns=patterns)
    (dst / "summary.json").write_text(json.dumps(summary, indent=2))
    for rid, m in metrics.items():
        (dst / rid).mkdir(exist_ok=True)
        (dst / rid / "metrics.json").write_text(json.dumps(m, indent=2))
    return stats


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--json", type=Path, default=None, help="write the per-task counts here")
    ap.add_argument("--jsonl-root", type=Path, default=None)
    a = ap.parse_args(argv)
    tags = sorted(p.parent for p in a.dump_dir.glob("tag_*/summary.json"))
    if not tags:
        raise SystemExit(f"no tag_*/summary.json under {a.dump_dir}")
    out = {"rule": RULE, "tasks": {}}
    for t in tags:
        s = refine_tag(t, a.out_dir / t.name, a.jsonl_root)
        out["tasks"][t.name[len("tag_"):]] = s
        if s["refined"]:
            print(f"[box_refine] {t.name}: episodes {s['episodes']}, strict parsed {s['strict_parsed']} "
                  f"(correct {s['strict_correct']}), refined {s['fixed']} (correct {s['fixed_correct']}), "
                  f"no answer {s['no_answer']}, no gt {s['no_gt']}, patterns {s['patterns']}")
        else:
            print(f"[box_refine] {t.name}: copied unchanged (strict), episodes {s['episodes']}")
    if a.json:
        a.json.write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
