"""``python -m view_agent.train.graphrl.sft_gen <algorithm> [builder args]``.

Dispatches to the builder's own CLI; ``her_cur_graph`` runs both halves and merges.
"""
from __future__ import annotations

import argparse
import importlib
import shutil
import sys
from pathlib import Path

from view_agent.train.graphrl.sft_gen import ALGORITHMS


def _run(module: str, argv: list[str]) -> None:
    mod = importlib.import_module(module)
    old = sys.argv
    sys.argv = [module] + argv
    try:
        mod.main()
    finally:
        sys.argv = old


def _combined(argv: list[str]) -> None:
    """her_cur_graph: K/2 her_cur + K/2 graph, merged into --out."""
    ap = argparse.ArgumentParser(prog="sft_gen her_cur_graph")
    ap.add_argument("--pool", required=True)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--k", type=int, default=1024)
    ap.add_argument("--bands", default="80,10,10")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-filter", action="store_true")
    ap.add_argument("--root", default=".", help="repo root (image paths are written relative to it)")
    ap.add_argument("--path-remap", default="")
    args = ap.parse_args(argv)
    common = ["--root", args.root, "--path-remap", args.path_remap]
    out = Path(args.out)
    name = args.name or f"hindsight_cur_graph_b{args.bands.replace(',', '')}"
    tag = args.bands.replace(",", "")
    filt = [] if args.no_filter else ["--filter-goal"]
    half = args.k // 2
    _run(ALGORITHMS["her"].module,
         ["--pool", args.pool, "--jsonl", args.jsonl, "--k", str(half), "--bands", args.bands, "--seed", str(args.seed),
          "--name", f"hindsight_cur_b{tag}", "--out", str(out.parent / f"_{out.name}_hindsight")] + filt + common)
    _run(ALGORITHMS["graph"].module,
         ["--pool", args.pool, "--jsonl", args.jsonl, "--k", str(args.k - half), "--bands", args.bands, "--seed", str(args.seed),
          "--workers", str(args.workers), "--name", f"graph_b{tag}", "--out", str(out.parent / f"_{out.name}_graph")]
         + list(ALGORITHMS["graph"].extra_argv) + filt + common)
    _run("view_agent.train.graphrl.sft_gen.mix",
         ["--name", name, "--parts", str(out.parent / f"_{out.name}_hindsight"), str(out.parent / f"_{out.name}_graph"), "--out", str(out)])


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        for a in ALGORITHMS.values():
            print(f"  {a.name:22s} {a.description}")
        return
    algo, argv = sys.argv[1], sys.argv[2:]
    if algo not in ALGORITHMS:
        raise SystemExit(f"unknown algorithm {algo!r}; one of {sorted(ALGORITHMS)}")
    if algo == "her_cur_graph":
        return _combined(argv)
    spec = ALGORITHMS[algo]
    if algo == "her_cur" and "--bands" not in argv:
        argv = argv + ["--bands", "80,10,10"]
    _run(spec.module, list(spec.extra_argv) + argv)


if __name__ == "__main__":
    main()
