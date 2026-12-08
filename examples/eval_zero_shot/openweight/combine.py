#!/usr/bin/env python3
"""Combine per-model paper tables (view_agent.eval.paper_table --json) into one Table-2-style table next to the paper.

    python openweight/combine.py --row "Label=path/to/paper_table.json" [--row ...] [--md OUT.md] [--json OUT.json]
        Each row: P2V / V2P / IVP Short / Long / All, Overall (mean of the three All values, as in the paper) and IVP
        No-Submit. A row whose label matches a paper row (PAPER below) gets the paper's numbers printed under it.
        A bracketed suffix qualifies a row, e.g. "GLM-4.6V [refined]=..." and "GLM-4.6V [strict]=...": both are
        printed as "GLM-4.6V (ours, <suffix>)" and the paper row follows the last row of that model.
"""
from __future__ import annotations

import argparse
import json
import sys

# Table 2 of the paper (%): P2V S/L/All, V2P S/L/All, IVP S/L/All, Overall
PAPER = {
    "Random Response": [20.4, 24.8, 23.3, 24.1, 26.6, 25.7, 2.1, 0.0, 0.8, 16.6],
    "GPT-5.4 Pro": [70.6, 43.7, 53.2, 72.7, 38.5, 50.6, 34.8, 10.5, 19.1, 41.0],
    "Gemini 3.1 Pro": [63.1, 41.1, 48.9, 52.9, 47.5, 49.4, 28.9, 17.2, 21.3, 39.9],
    "GPT-5.4": [57.8, 42.6, 47.9, 59.9, 37.6, 45.5, 33.2, 7.6, 16.6, 36.7],
    "Grok 4.20 Beta": [61.0, 38.2, 46.2, 44.4, 44.6, 44.5, 17.1, 2.9, 7.9, 32.9],
    "GPT-5.1": [59.9, 35.3, 44.0, 51.9, 33.5, 40.0, 11.8, 3.2, 6.2, 30.1],
    "Claude Opus 4.6": [46.5, 28.3, 34.7, 47.1, 38.5, 41.5, 23.5, 3.8, 10.8, 29.0],
    "Gemini 3 Pro": [50.3, 30.9, 37.7, 44.4, 35.6, 38.7, 13.9, 6.7, 9.2, 28.5],
    "Qwen3.5-397B": [57.8, 30.0, 39.8, 43.9, 31.2, 35.7, 12.3, 0.0, 4.3, 26.6],
    "GLM-4.6V": [36.0, 23.3, 27.8, 31.6, 29.5, 30.2, 9.1, 1.2, 4.0, 20.7],
    "Qwen2.5-VL-72B": [28.3, 29.2, 28.9, 35.8, 30.0, 32.1, 2.1, 0.6, 1.1, 20.7],
    "Qwen3-VL-32B": [26.7, 27.7, 27.4, 40.6, 28.9, 33.0, 4.3, 0.0, 1.5, 20.6],
    "Kimi K2.5": [36.9, 24.2, 28.7, 18.2, 29.4, 25.5, 4.8, 1.2, 2.5, 18.9],
    "Qwen2.5-VL-7B": [24.1, 32.4, 29.4, 27.3, 22.7, 24.3, 7.0, 0.0, 2.5, 18.7],
}


def load(path: str) -> dict:
    rows = {r["task"].split("_")[-1]: r for r in json.load(open(path))}
    def three(task, metric="default"):
        r = rows.get(task)
        if not r or metric not in r:
            return [None, None, None]
        return [100 * r[metric][k] for k in ("short", "long", "all")]
    p2v, v2p, ivp, ns = three("p2v"), three("v2p"), three("ivp"), three("ivp", "no_submit")
    alls = [p2v[2], v2p[2], ivp[2]]
    overall = sum(alls) / 3 if None not in alls else None
    n = {t: rows[t]["n"] for t in rows}
    return {"cells": p2v + v2p + ivp + [overall], "no_submit": ns, "n": n}


def fmt(x):
    return "-" if x is None else f"{x:.1f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--row", action="append", default=[], help="Label=paper_table.json")
    ap.add_argument("--md")
    ap.add_argument("--json")
    a = ap.parse_args()
    head = ("| Model | P2V S | P2V L | P2V All | V2P S | V2P L | V2P All | IVP S | IVP L | IVP All | Overall "
            "| IVP No-Submit S / L / All |")
    lines = [head, "|" + "---|" * 12]
    out = []
    specs = [spec.partition("=") for spec in a.row]
    bases = [label.split(" [")[0].strip() for label, _, _ in specs]
    for i, (label, _, path) in enumerate(specs):
        base = bases[i]
        suffix = label[len(base):].strip().strip("[]").strip()
        r = load(path)
        out.append({"label": label, "model": base, "variant": suffix or None, **r, "paper": PAPER.get(base)})
        lines.append(f"| {base} (ours{', ' + suffix if suffix else ''}) | " + " | ".join(fmt(x) for x in r["cells"])
                     + " | " + " / ".join(fmt(x) for x in r["no_submit"]) + " |")
        if base in PAPER and base not in bases[i + 1:]:
            lines.append(f"| {base} (paper) | " + " | ".join(fmt(x) for x in PAPER[base]) + " | - |")
    text = "\n".join(lines)
    print(text)
    if a.md:
        open(a.md, "w").write(text + "\n")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
