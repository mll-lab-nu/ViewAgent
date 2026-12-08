"""Report the health of every band run: rows scored, success rate, error count.

A rollout directory filling up is not evidence that a run worked -- a run whose
episodes all raised still writes one directory per episode -- so this reads the
summary each run wrote and flags anything with errors or with no summary at all.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="exps/eval")
    ap.add_argument("--glob", default="*/bands/tag_*", help="tag dirs to report on")
    ap.add_argument("--bad_only", action="store_true")
    args = ap.parse_args()

    bad = 0
    for tag_dir in sorted(Path(args.root).glob(args.glob)):
        if not tag_dir.is_dir():
            continue
        n_roll = len([p for p in tag_dir.glob("2026*") if p.is_dir()])
        summary = tag_dir / "summary.json"
        if not summary.exists():
            bad += 1
            print(f"NOSUM {tag_dir}  {n_roll} rollouts, never scored")
            continue
        s = json.loads(summary.read_text())
        err = len(s.get("error_rollouts", []))
        flag = "BAD  " if err else "ok   "
        if err:
            bad += 1
        if err or not args.bad_only:
            print(f"{flag} {tag_dir}  n={s['n_episodes']} "
                  f"succ={s['success_rate']:.3f} err={err}")
    print(f"--- {bad} run(s) need attention")


if __name__ == "__main__":
    main()
