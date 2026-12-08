"""Print the band table: one row per run, one column group per plan-length band.

Cells are success rates as percentages, ivp/p2v/v2p.  A cell is marked with `!`
when its run recorded an error or covered fewer rows than the band holds, so a
partial or contaminated run is never read as a score.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Dict, Tuple

BANDS = ("b2_6", "b7_10", "b11_15", "b16_20")
TASKS = ("ivp", "p2v", "v2p")
CORPORA = ("ai2thor", "habitat_gs", "scannet")


def band_sizes(bands_dir: Path) -> Dict[Tuple[str, str, str], int]:
    sizes = {}
    for corpus in CORPORA:
        for band in BANDS:
            for task in TASKS:
                f = bands_dir / corpus / f"{band}_{task}.jsonl"
                if f.exists():
                    sizes[(corpus, band, task)] = sum(1 for _ in f.open())
    return sizes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="exps/eval")
    ap.add_argument("--bands_dir", default="data/bands")
    ap.add_argument("--globs", nargs="*", default=["*/bands/tag_*", "bands_v2/*/tag_*"])
    args = ap.parse_args()

    sizes = band_sizes(Path(args.bands_dir))
    runs: Dict[str, Dict[str, tuple]] = collections.defaultdict(dict)
    for pattern in args.globs:
        for summary in Path(args.root).glob(f"{pattern}/summary.json"):
            parts = summary.parts
            tag = parts[-2][4:]
            run = parts[-4] if parts[-3] == "bands" else parts[-3]
            if run.startswith("smoke"):
                continue
            s = json.loads(summary.read_text())
            runs[run][tag] = (s["n_episodes"], s["success_rate"], len(s.get("error_rollouts", [])))

    for corpus in CORPORA:
        present = [b for b in BANDS if any(f"{corpus}_{b}_ivp" in v for v in runs.values())]
        if not present:
            continue
        print(f"=== {corpus}")
        head = "".join(f"{b + ' (ivp/p2v/v2p)':>24s}" for b in present)
        print(f"{'run':36s}{head}")
        for run in sorted(runs):
            cells = []
            for band in present:
                out = []
                for task in TASKS:
                    v = runs[run].get(f"{corpus}_{band}_{task}")
                    if not v:
                        out.append("-")
                        continue
                    n, rate, err = v
                    want = sizes.get((corpus, band, task))
                    flag = "!" if err or (want and n < want) else ""
                    out.append(f"{rate * 100:.0f}{flag}")
                cells.append("/".join(out))
            if any(c != "-/-/-" for c in cells):
                print(f"{run:36s}" + "".join(f"{c:>24s}" for c in cells))
        print()
    print("! = run had errors or did not cover the whole band")


if __name__ == "__main__":
    main()
