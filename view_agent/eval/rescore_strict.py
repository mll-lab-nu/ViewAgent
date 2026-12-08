"""Re-grade IVP eval dumps under the strict success rule (error < tolerance, not <=).

The environments compared ``pos_err <= tol`` / ``ang_err <= tol`` until 2026-09-21, so a
submission exactly one translation plus one rotation away from the target (0.5 m, 30 deg
on ScanNet / AI2-THOR) counted as a success. This walks ``<root>/**/metrics.json``, recomputes
``success`` and the ``success_<m>m<d>degree`` flags from the stored errors and thresholds
with the strict rule, and rewrites the files whose verdict changes (the answer info, the
per-turn ``metrics`` block, the top-level ``success``, and the answer reward that was paid
for the success). Each rewritten file gets a ``scoring`` block recording the original verdict.

    python -m view_agent.eval.rescore_strict --root exps/eval            # dry run: counts only
    python -m view_agent.eval.rescore_strict --root exps/eval --apply    # rewrite
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
from datetime import date
from pathlib import Path

EPS = 1e-6
_LEVEL = re.compile(r"^success_(?P<m>[0-9p]+)m(?P<d>[0-9p]+)degree$")


def _num(s: str) -> float:
    return float(s.replace("p", "."))


def strict(err: float, tol: float) -> bool:
    return err < tol - EPS


def regrade(m: dict) -> dict | None:
    """Return the changes for one metrics dict, or None when nothing changes."""
    infos = m.get("infos") or []
    ans = next((i for i in infos if isinstance(i, dict) and "pos_err_m" in i), None)
    if ans is None:
        return None
    pe, ae = float(ans["pos_err_m"]), float(ans["ang_err_deg"])
    pt, at = float(ans["pos_threshold_m"]), float(ans["ang_threshold_deg"])
    new_success = strict(pe, pt) and strict(ae, at)
    changes = {}
    if bool(ans.get("success")) != new_success:
        changes["success"] = new_success
    for k in ans:
        mo = _LEVEL.match(k)
        if mo:
            v = strict(pe, _num(mo["m"])) and strict(ae, _num(mo["d"]))
            if bool(ans[k]) != v:
                changes[k] = v
    return changes or None


def apply(m: dict, changes: dict, answer_reward: float) -> None:
    infos = m["infos"]
    ans = next(i for i in infos if isinstance(i, dict) and "pos_err_m" in i)
    old_success = bool(ans.get("success"))
    for k, v in changes.items():
        ans[k] = v
    if "success" in changes:
        new = changes["success"]
        if isinstance(ans.get("metrics"), dict) and "success" in ans["metrics"]:
            ans["metrics"]["success"] = new
        m["success"] = new
        delta = (1.0 if new else -1.0) * answer_reward
        rewards = m.get("rewards")
        if isinstance(rewards, list) and rewards:
            rewards[-1] = round(float(rewards[-1]) + delta, 6)
        if "cumulative_reward" in m:
            m["cumulative_reward"] = round(float(m["cumulative_reward"]) + delta, 6)
    m["scoring"] = {"rule": "strict", "rescored": str(date.today()),
                    "success_inclusive": old_success,
                    "pos_err_m": ans["pos_err_m"], "ang_err_deg": ans["ang_err_deg"],
                    "pos_threshold_m": ans["pos_threshold_m"], "ang_threshold_deg": ans["ang_threshold_deg"]}


def _fix_sft(path: Path, success: bool) -> None:
    """The per-rollout sft.json export repeats the verdict in every row's meta."""
    if not path.is_file():
        return
    try:
        rows = json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        return
    changed = False
    for r in rows if isinstance(rows, list) else []:
        meta = r.get("meta") if isinstance(r, dict) else None
        if isinstance(meta, dict) and "success" in meta and bool(meta["success"]) != success:
            meta["success"] = success
            changed = True
    if changed:
        path.write_text(json.dumps(rows, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="exps/eval")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--log", default=None, help="JSON list of rewritten rollouts (default <root>/_rescore_strict_<date>.json)")
    args = ap.parse_args()
    root = Path(args.root)
    n_files = n_ivp = 0
    flipped = []
    per = collections.Counter()
    for dirpath, _, files in os.walk(root):
        if "metrics.json" not in files:
            continue
        p = Path(dirpath) / "metrics.json"
        n_files += 1
        try:
            m = json.loads(p.read_text())
        except Exception:  # noqa: BLE001
            continue
        ch = regrade(m)
        if next((i for i in (m.get("infos") or []) if isinstance(i, dict) and "pos_err_m" in i), None) is not None:
            n_ivp += 1
        if not ch:
            continue
        rel = str(p.relative_to(root).parent)
        per[rel.split("/")[0] + "/" + rel.split("/")[1] if rel.count("/") >= 1 else rel] += 1
        flipped.append({"path": rel, "changes": ch,
                        "success_before": bool(m.get("success")), "success_after": bool(ch.get("success", m.get("success")))})
        if args.apply:
            ar = float((m.get("env_config") or {}).get("answer_reward", 1.0))
            apply(m, ch, ar)
            p.write_text(json.dumps(m, indent=2))
            if "success" in ch:
                _fix_sft(p.parent / "sft.json", ch["success"])
    print(f"{n_files} metrics files, {n_ivp} IVP answers, {len(flipped)} rewritten"
          f" ({sum(f['success_before'] != f['success_after'] for f in flipped)} success verdicts change)"
          f"{'' if args.apply else ' [dry run]'}")
    for k, v in sorted(per.items()):
        print(f"  {k}: {v}")
    if args.apply:
        log = Path(args.log) if args.log else root / f"_rescore_strict_{date.today()}.json"
        log.write_text(json.dumps({"rule": "error < tolerance - 1e-6", "date": str(date.today()),
                                   "n_metrics": n_files, "n_ivp": n_ivp, "rewritten": flipped}, indent=1))
        print(f"log: {log}")


if __name__ == "__main__":
    main()
