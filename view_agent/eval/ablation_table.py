"""Print the ablation tables beside the main-table cell they vary.

Each ablation changes the main table's IVP setting in one place, so the number
that matters is the move away from the main table, not the absolute score. Every
table therefore carries the main-table cell as its first column:

  budget      10 turns (main) -> 20 -> 30
  effort      reasoning effort low (main) -> medium -> high
  continuous  the fixed 0.5 m / 30 deg step (main) -> a magnitude per action

``--bands`` splits each cell by view distance, using the same global cuts as
``distance_bands``, so a budget that only helps far targets is visible as such.

    python -m view_agent.eval.ablation_table --table budget
    python -m view_agent.eval.ablation_table --table continuous --bands
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from view_agent.eval.build_corpus import CORPUS_DIR
from view_agent.eval.distance_bands import (BANDS, DEFAULT_CUTS, SHORT_NAME, band_of,
                                            corpus_rows, view_distance_of)
from view_agent.eval.run_ablations import models_for, variants

#: The main-table run and tag each ablation is measured against.
BASELINE = ("", "")


def episodes(root: Path, run: str, corpus: str, tag: str) -> List[Tuple[Optional[str], bool]]:
    """(sample id, success) for every episode of one cell that did not error."""
    out: List[Tuple[Optional[str], bool]] = []
    pat = root / "exps" / "eval" / run / corpus / f"tag_{tag}" / "2026*" / "metrics.json"
    for m in glob.glob(str(pat)):
        try:
            d = json.loads(Path(m).read_text())
        except Exception:                                   # noqa: BLE001
            continue
        if d.get("finish_reason") == "error":
            continue
        infos = d.get("infos") or []
        sid = infos[0].get("sample_id") if infos and isinstance(infos[0], dict) else None
        out.append((sid, bool(d.get("success"))))
    return out


def cells_for(table: str, model: str) -> List[Tuple[str, str, str]]:
    """(column label, run directory, tag stem) for the baseline and each arm."""
    cols = [("main", model, "{c}_ivp")]
    for tag, _ in variants(table):
        cols.append((tag, f"{model}_{tag}", "{c}_ivp_" + tag))
    return cols


def rate(eps: List[Tuple[Optional[str], bool]]) -> str:
    return f"{100 * sum(ok for _, ok in eps) / len(eps):.1f}" if eps else "-"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--table", required=True, choices=("budget", "effort", "continuous"))
    ap.add_argument("--corpora", nargs="*", default=sorted(CORPUS_DIR))
    ap.add_argument("--with-gpt6", action="store_true")
    ap.add_argument("--bands", action="store_true", help="split each cell by view distance")
    ap.add_argument("--cuts", default=",".join(str(c) for c in DEFAULT_CUTS))
    args = ap.parse_args()

    root = Path(args.root)
    cuts = tuple(float(x) for x in args.cuts.split(","))
    models = models_for(args.table, args.with_gpt6)
    cols = cells_for(args.table, models[0])
    labels = [c[0] for c in cols]

    for corpus in args.corpora:
        rows = corpus_rows(root, corpus, "ivp")
        if not rows:
            continue
        dist = {sid: view_distance_of(r) for sid, r in rows.items()}
        want = len(rows)
        print(f"\n=== {corpus} / IVP / {args.table}   (n={want} rows per cell)")
        width = max(14, 2 + max(len(l) for l in labels)) if not args.bands else 26
        print(f"{'model':20s}" + "".join(f"{l:>{width}s}" for l in labels))

        for model in models:
            out = []
            for label, _, stem in cells_for(args.table, model):
                run = model if label == "main" else f"{model}_{label}"
                eps = episodes(root, run, corpus, stem.format(c=corpus))
                if not args.bands:
                    flag = "" if len(eps) >= want else f"({len(eps)})"
                    out.append(rate(eps) + flag)
                    continue
                by: Dict[str, List[Tuple[Optional[str], bool]]] = collections.defaultdict(list)
                for sid, ok in eps:
                    d = dist.get(sid)
                    if d is not None:
                        by[band_of(d, cuts)].append((sid, ok))
                out.append("/".join(rate(by.get(b, [])) for b in BANDS))
            print(f"{SHORT_NAME.get(model, model):20s}"
                  + "".join(f"{x:>{width}s}" for x in out))

    if args.bands:
        print(f"\neach cell is short/medium/long at d < {cuts[0]} / {cuts[0]}-{cuts[1]} / > {cuts[1]}")
    else:
        print("\n(n) = the cell has that many scored episodes, fewer than the split")


if __name__ == "__main__":
    main()
