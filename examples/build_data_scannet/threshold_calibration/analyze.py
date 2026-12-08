"""Score the threshold-calibration study: the paper's Table 10 (App. A.4) from the annotators' files.

    python examples/build_data_scannet/threshold_calibration/analyze.py <study dir> \
        same_place_A_*.json same_place_B_*.json ... [--out <dir>]

Inputs: the study's key.json and page_manifest.json (sample.py, build_page.py) and the JSON files the page
downloads, one per annotator; a file of another page version, an unfinished file or a duplicate annotator is
refused.

Human label of a study item: its first showing (practice screens and repeats excluded); with several
annotators, the majority (an even split is reported and left out of the table, or decided by --tie). The
threshold indicator at (t, r) says "match" when position error <= t m and rotation error <= r deg (inclusive,
1e-6 guard, as in evaluation); it is scored as a binary classifier of the human "same place" label over the
grid t in {0.25, 0.5, 0.75, 1.0} m x r in {30, 60, 90} deg: precision, recall, F1, accuracy.

Also reported: matches / non-matches, per-annotator tables, pairwise Cohen's kappa and Fleiss' kappa, each
annotator's agreement with their own repeated screens, the share of "unsure" answers, per stratum and model
the share labelled "same place", and the median response time.

Output (--out, default <study dir>/analysis): results.json, table10.tex (the tabular rows, best value per
column in bold), summary.md.
"""
import argparse
import itertools
import json
import statistics
import sys
from pathlib import Path

POS = (0.25, 0.5, 0.75, 1.0)
ROT = (30.0, 60.0, 90.0)
GUARD = 1e-6


def grid(items, labels):
    """labels: item -> True (same place) / False. One row per (t, r)."""
    rows = []
    for t in POS:
        for r in ROT:
            tp = fp = fn = tn = 0
            for it, human in labels.items():
                pred = items[it]["pos_err_m"] <= t + GUARD and items[it]["ang_err_deg"] <= r + GUARD
                tp += pred and human
                fp += pred and not human
                fn += (not pred) and human
                tn += (not pred) and not human
            p = tp / (tp + fp) if tp + fp else 0.0
            rc = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
            rows.append({"pos_m": t, "rot_deg": r, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": p,
                         "recall": rc, "f1": f1, "accuracy": (tp + tn) / max(1, tp + fp + fn + tn)})
    return rows


def cohen(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def fleiss(table):
    """table: per item [n_same, n_different] with the same number of raters."""
    n = sum(table[0])
    N = len(table)
    p_j = [sum(row[j] for row in table) / (N * n) for j in range(2)]
    P_i = [(sum(c * c for c in row) - n) / (n * (n - 1)) for row in table]
    Pbar, Pe = sum(P_i) / N, sum(p * p for p in p_j)
    return (Pbar - Pe) / (1 - Pe) if Pe < 1 else 1.0


def latex(rows):
    best = {k: max(r[k] for r in rows) for k in ("precision", "recall", "f1", "accuracy")}
    out = []
    for i, r in enumerate(rows):
        cells = [f"${r['pos_m']:.2f}$\\,m", f"${r['rot_deg']:.0f}^\\circ$"]
        for k in ("precision", "recall", "f1", "accuracy"):
            v = f"{r[k]:.3f}"
            cells.append(f"\\textbf{{{v}}}" if abs(r[k] - best[k]) < 1e-12 else v)
        out.append(" & ".join(cells) + " \\\\")
        if i % len(ROT) == len(ROT) - 1:
            out.append("\\hline")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("study")
    ap.add_argument("annotations", nargs="+")
    ap.add_argument("--tie", choices=("drop", "same", "different"), default="drop")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    study = Path(args.study)
    key = json.loads((study / "key.json").read_text())
    version = json.loads((study / "page_manifest.json").read_text())["version"]
    items = {it["item"]: it for it in key["items"] if not it["practice"]}
    per, repeats, unsure, rts = {}, {}, {}, {}
    for path in args.annotations:
        d = json.loads(Path(path).read_text())
        if d.get("version") != version:
            raise SystemExit(f"{path}: page version {d.get('version')}, the study's page is {version}")
        who = d["annotator"]
        if who in per:
            raise SystemExit(f"{path}: annotator {who!r} appears twice")
        first = {a["item"]: a for a in d["answers"] if not a["practice"] and not a["repeat"]}
        missing = sorted(set(items) - set(first))
        if missing:
            raise SystemExit(f"{path}: {len(missing)} study items unanswered (e.g. {missing[:3]})")
        per[who] = {it: first[it]["label"] == "same" for it in items}
        rep = [a for a in d["answers"] if a["repeat"]]
        repeats[who] = {"n": len(rep), "consistent": sum((a["label"] == "same") == per[who][a["item"]] for a in rep)}
        unsure[who] = sum(first[it]["unsure"] for it in items) / len(items)
        rts[who] = statistics.median(first[it]["rt_ms"] for it in items) / 1000.0
    names = sorted(per)
    votes = {it: sum(per[w][it] for w in names) for it in items}
    labels, ties = {}, []
    for it, v in votes.items():
        if 2 * v > len(names):
            labels[it] = True
        elif 2 * v < len(names):
            labels[it] = False
        elif args.tie == "drop":
            ties.append(it)
        else:
            labels[it] = args.tie == "same"
    rows = grid(items, labels)
    res = {"version": version, "annotators": names, "items": len(items), "tie_rule": args.tie, "ties": sorted(ties),
           "labelled": len(labels), "matches": sum(labels.values()), "non_matches": len(labels) - sum(labels.values()),
           "grid": rows, "best_f1": max(rows, key=lambda r: (r["f1"], r["accuracy"])),
           "per_annotator": {w: grid(items, per[w]) for w in names},
           "repeat_consistency": repeats, "unsure_share": unsure, "median_rt_s": rts}
    if len(names) >= 2:
        res["cohen_kappa"] = {f"{a}|{b}": cohen([per[a][i] for i in items], [per[b][i] for i in items])
                              for a, b in itertools.combinations(names, 2)}
        res["raw_agreement_all"] = sum(v in (0, len(names)) for v in votes.values()) / len(items)
    if len(names) >= 3:
        res["fleiss_kappa"] = fleiss([[votes[i], len(names) - votes[i]] for i in items])
    strata = {}
    for it, lab in labels.items():
        k = f"{items[it]['model']}:{items[it]['stratum']}"
        s = strata.setdefault(k, [0, 0])
        s[0] += lab
        s[1] += 1
    res["same_place_share_by_stratum"] = {k: f"{a}/{n}" for k, (a, n) in sorted(strata.items())}
    out = Path(args.out) if args.out else study / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "table10.tex").write_text(latex(rows))
    b = res["best_f1"]
    md = [f"# Threshold calibration: {len(names)} annotator(s), {res['labelled']} labelled items "
          f"({res['matches']} same place / {res['non_matches']} different; {len(ties)} ties dropped)", "",
          "| position | rotation | precision | recall | F1 | accuracy |", "|---|---|---|---|---|---|"]
    md += [f"| {r['pos_m']} m | {r['rot_deg']:.0f} deg | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | "
           f"{r['accuracy']:.3f} |" for r in rows]
    md += ["", f"Best F1: {b['pos_m']} m / {b['rot_deg']:.0f} deg (F1 {b['f1']:.3f}, accuracy {b['accuracy']:.3f}).",
           f"Repeat consistency: {json.dumps(repeats)}. Unsure share: {json.dumps(unsure)}. "
           f"Median response time (s): {json.dumps(rts)}."]
    if "cohen_kappa" in res:
        md.append(f"Cohen's kappa: {json.dumps(res['cohen_kappa'])}; all-agree share {res['raw_agreement_all']:.3f}.")
    if "fleiss_kappa" in res:
        md.append(f"Fleiss' kappa: {res['fleiss_kappa']:.3f}.")
    md.append(f"Same place by stratum: {json.dumps(res['same_place_share_by_stratum'])}.")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
