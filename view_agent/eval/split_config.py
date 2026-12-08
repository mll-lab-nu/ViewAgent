"""Split a per-corpus test config into one file per task group so groups run in parallel.

    python -m view_agent.eval.split_config scannet --out-dir /tmp/gen [--tasks scannet_p2v scannet_ivp] [--limit 20]
    -> /tmp/gen/scannet_mcq.yaml  (P2V + V2P)   /tmp/gen/scannet_ivp.yaml  (IVP)

Thin CLI over :func:`view_agent.eval.suite.build_job_configs`, which is what the suite
runner uses. The task yamls stay the single source of truth; the generated files carry the
same ``defaults`` (made absolute) with a filtered ``envs`` list.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from view_agent.eval.suite import TASKS, build_job_configs, expand_tasks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", help="scannet | ai2thor | habitat_gs (or a path to <corpus>_test.yaml)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tasks", nargs="*", default=None, help=f"subset of {TASKS}")
    ap.add_argument("--limit", type=int, default=None, help="rows per task")
    args = ap.parse_args()
    corpus = Path(args.corpus).stem.removesuffix("_test")
    tasks = expand_tasks(args.tasks) if args.tasks else [t for t in TASKS if t.startswith(corpus + "_")]
    for p in build_job_configs(corpus, tasks, args.out_dir, args.limit):
        print(p)


if __name__ == "__main__":
    main()
