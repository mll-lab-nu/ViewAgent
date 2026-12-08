"""Write the evaluation report: every table, every band, and what is missing.

Reads only what is on disk, so it can be re-run as cells land and the numbers
move with them:

    python -m view_agent.eval.report --out exps/eval/_reports/26-09-20

Coverage is reported beside every score. A cell that has not run all its rows is
marked, because a partial cell reads high -- short episodes finish first -- and
the difference has been large enough here to invert a comparison.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import statistics
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from view_agent.eval.build_corpus import CORPUS_DIR, TASK_STEM
from view_agent.eval.distance_bands import (BANDS, DEFAULT_CUTS, SHORT_NAME, band_of,
                                            corpus_rows, view_distance_of)

MAIN_ORDER = ["azure_gpt-6-astra", "openai_gpt-5.6-sol", "google_gemini-3.8-flash",
              "meta_muse-spark-1.3-contributor", "z-ai_glm-5.3-flash",
              "qwen_qwen3.8-max-0902"]
ABL_ORDER = ["azure_gpt-6-astra", "google_gemini-3.8-flash",
             "meta_muse-spark-1.3-contributor", "z-ai_glm-5.3-flash"]
#: An episode that ran. A budget-exhausted one counts: spending the whole output
#: budget on hidden reasoning and answering nothing is the model's result, not a
#: gap in the data. Only our own failures are missing work.
SCORED = {"done", "max_turns", "no_room", "empty_generation"}


class Cell:
    """Every episode of one (run, corpus, tag), reduced to what a table needs."""

    def __init__(self, root: Path, run: str, corpus: str, tag: str):
        self.eps: List[Tuple[Optional[str], bool, int, int, str]] = []
        pat = root / "exps" / "eval" / run / corpus / f"tag_{tag}" / "2026*" / "metrics.json"
        for m in glob.glob(str(pat)):
            try:
                d = json.loads(Path(m).read_text())
            except Exception:                               # noqa: BLE001
                continue
            reason = d.get("finish_reason")
            if reason not in SCORED:
                continue
            infos = d.get("infos") or [{}]
            last = infos[-1] if infos else {}
            self.eps.append((infos[0].get("sample_id"), bool(d.get("success")),
                             int(last.get("primitive_actions") or 0),
                             len(infos[0].get("gt_action_seq") or []), reason))

    def __len__(self) -> int:
        return len(self.eps)

    def rate(self) -> Optional[float]:
        return 100 * sum(e[1] for e in self.eps) / len(self.eps) if self.eps else None

    def by_band(self, dist: Dict[str, Optional[float]], cuts) -> Dict[str, List[bool]]:
        out: Dict[str, List[bool]] = collections.defaultdict(list)
        for sid, ok, _, _, _ in self.eps:
            d = dist.get(sid)
            if d is not None:
                out[band_of(d, cuts)].append(ok)
        return out

    def mean_actions(self) -> Optional[float]:
        v = [e[2] for e in self.eps]
        return statistics.mean(v) if v else None

    def action_ratio(self) -> Optional[float]:
        v = [e[2] / e[3] for e in self.eps if e[3]]
        return statistics.mean(v) if v else None

    def budget_killed(self) -> int:
        return sum(1 for e in self.eps if e[4] in ("no_room", "empty_generation"))


def cov(n: int, want: int) -> str:
    """How many rows of the split never ran, when it is not all of them."""
    return "" if n >= want else f" [{want - n} unrun]"


def over_split(cell: "Cell", want: int) -> Optional[float]:
    """Success over the whole split, counting a row that never ran as a failure.

    Dividing instead by the rows that happened to finish reads high, because the
    short episodes finish first: one cell abandoned at 82% differs by 3 points
    between the two denominators. Scoring against the split is the conservative
    reading and the only one comparable across cells; `cov` says how many rows
    the assumption is carrying.
    """
    return 100 * sum(e[1] for e in cell.eps) / want if want else None


def fmt(x: Optional[float], nd: int = 1) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default=f"exps/eval/_reports/{date.today():%y-%m-%d}")
    ap.add_argument("--cuts", default=",".join(str(c) for c in DEFAULT_CUTS))
    args = ap.parse_args()
    root = Path(args.root)
    cuts = tuple(float(x) for x in args.cuts.split(","))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows_by = {c: corpus_rows(root, c, "ivp") for c in CORPUS_DIR}
    dist = {c: {s: view_distance_of(r) for s, r in rows_by[c].items()} for c in CORPUS_DIR}
    band_n: Dict[str, Dict[str, int]] = {}
    for c in CORPUS_DIR:
        counts: Dict[str, int] = collections.Counter()
        for d in dist[c].values():
            if d is not None:
                counts[band_of(d, cuts)] += 1
        band_n[c] = counts

    want = {}
    for c in CORPUS_DIR:
        for t in TASK_STEM:
            f = root / "data" / CORPUS_DIR[c] / f"{TASK_STEM[t]}_test.jsonl"
            want[(c, t)] = sum(1 for _ in f.open()) if f.is_file() else 0

    L: List[str] = []
    A = L.append
    A(f"# ViewSuite evaluation: results as of {date.today():%Y-%m-%d}")
    A("")
    A("Generated by `python -m view_agent.eval.report`, which reads `exps/eval/` and the")
    A("released corpora. Re-running it refreshes every number here.")
    A("")
    A("Test splits: " + ", ".join(
        f"{c} {want[(c, 'ivp')]}" for c in CORPUS_DIR) + " rows per task.")
    A("")
    A("**Bands.** Short, medium and long are a cut on the unified view distance")
    A("`d = sqrt((position offset / step)^2 + (rotation offset / 30 deg)^2)`, made when this")
    A(f"report is built rather than stored with the data: `d < {cuts[0]}` / `{cuts[0]}-{cuts[1]}` / `> {cuts[1]}`.")
    A("The cuts are global, so a band name means the same displacement in every corpus. The")
    A("cost is deliberate: ScanNet scans are single rooms and its d stops at 8.5, so its long")
    A("band spans 6-8.5 where AI2-THOR's spans 6-20.")
    A("")
    A("**Every score divides by the whole split.** A row that was never run counts as a")
    A("failure, and the cell is marked `[n unrun]` so the assumption is visible. Dividing")
    A("instead by the rows that finished reads high -- short episodes finish first -- and")
    A("on the one cell abandoned partway the two denominators differ by 3 points.")
    A("")
    A("**Budget-exhausted episodes count as failures.** A model that spends its whole output")
    A("budget on hidden reasoning and answers nothing has failed the turn. The budget is the")
    A("same in every arm of a table, so this is a result rather than an artifact; the rate is")
    A("reported per cell in section 5.")
    A("")

    # ---------------------------------------------------------------- main table
    A("## 1. Main table")
    A("")
    for task in ("ivp", "p2v", "v2p"):
        A(f"### {task.upper()}")
        A("")
        A("| model | " + " | ".join(CORPUS_DIR) + " |")
        A("|---|" + "---|" * len(CORPUS_DIR))
        for m in MAIN_ORDER:
            cells = []
            for c in CORPUS_DIR:
                cell = Cell(root, m, c, f"{c}_{task}")
                cells.append(fmt(over_split(cell, want[(c, task)]))
                             + cov(len(cell), want[(c, task)]))
            A(f"| {SHORT_NAME.get(m, m)} | " + " | ".join(cells) + " |")
        A("")

    # ------------------------------------------------------------ main by band
    A("## 2. Main table by view distance")
    A("")
    for task in ("ivp", "p2v", "v2p"):
        A(f"### {task.upper()}, short / medium / long")
        A("")
        A("| model | " + " | ".join(CORPUS_DIR) + " |")
        A("|---|" + "---|" * len(CORPUS_DIR))
        for m in MAIN_ORDER:
            cells = []
            for c in CORPUS_DIR:
                by = Cell(root, m, c, f"{c}_{task}").by_band(dist[c], cuts)
                cells.append(" / ".join(
                    fmt(100 * sum(by[b]) / band_n[c][b]) if by.get(b) else "-" for b in BANDS))
            A(f"| {SHORT_NAME.get(m, m)} | " + " | ".join(cells) + " |")
        A("")
        if task == "ivp":
            A("Band sizes and mean ground-truth plan length:")
            A("")
            A("| corpus | " + " | ".join(f"{b} (n, plan)" for b in BANDS) + " |")
            A("|---|---|---|---|")
            for c in CORPUS_DIR:
                spans: Dict[str, List[int]] = collections.defaultdict(list)
                for sid, r in rows_by[c].items():
                    d = dist[c].get(sid)
                    if d is not None:
                        spans[band_of(d, cuts)].append(len(r.get("gt_action_seq") or []))
                A(f"| {c} | " + " | ".join(
                    f"{len(spans[b])}, {statistics.mean(spans[b]):.0f}" if spans.get(b) else "-"
                    for b in BANDS) + " |")
            A("")

    # ---------------------------------------------------------------- ablations
    ARMS = {
        "Turn budget": [("main (10)", "{m}", "{c}_ivp"), ("20", "{m}_B20", "{c}_ivp_B20"),
                        ("30", "{m}_B30", "{c}_ivp_B30")],
        "Reasoning effort": [("main (low)", "{m}", "{c}_ivp"),
                             ("medium", "{m}_effort-medium", "{c}_ivp_effort-medium"),
                             ("high", "{m}_effort-high", "{c}_ivp_effort-high")],
        "Continuous actions": [("main (discrete)", "{m}", "{c}_ivp"),
                               ("continuous", "{m}_continuous", "{c}_ivp_continuous")],
    }
    A("## 3. Ablations")
    A("")
    A("Each varies the main table's IVP cell in one place, over the same rows, so the number")
    A("that matters is the move away from the main column.")
    A("")
    for n, (title, arms) in enumerate(ARMS.items(), start=1):
        A(f"### 3.{n} {title}")
        A("")
        for c in CORPUS_DIR:
            A(f"**{c}**")
            A("")
            A("| model | " + " | ".join(a[0] for a in arms) + " |")
            A("|---|" + "---|" * len(arms))
            for m in ABL_ORDER:
                cells = []
                for _, run, tag in arms:
                    cell = Cell(root, run.format(m=m), c, tag.format(c=c))
                    cells.append(fmt(over_split(cell, want[(c, "ivp")]))
                                 + cov(len(cell), want[(c, "ivp")])
                                 if len(cell) else "-")
                if set(cells) != {"-"}:
                    A(f"| {SHORT_NAME.get(m, m)} | " + " | ".join(cells) + " |")
            A("")

    A("### 3.4 Ablations by view distance")
    A("")
    A("Each cell is short / medium / long.")
    A("")
    for title, arms in ARMS.items():
        A(f"**{title}**")
        A("")
        A("| corpus | model | " + " | ".join(a[0] for a in arms) + " |")
        A("|---|---|" + "---|" * len(arms))
        for c in CORPUS_DIR:
            for m in ABL_ORDER:
                cells = []
                for _, run, tag in arms:
                    by = Cell(root, run.format(m=m), c, tag.format(c=c)).by_band(dist[c], cuts)
                    cells.append(" / ".join(
                        fmt(100 * sum(by[b]) / band_n[c][b]) if by.get(b) else "-"
                        for b in BANDS) if by else "-")
                if set(cells) != {"-"}:
                    A(f"| {c} | {SHORT_NAME.get(m, m)} | " + " | ".join(cells) + " |")
        A("")

    # ------------------------------------------------- what the arms cost
    A("## 4. What each arm buys, and what it spends")
    A("")
    A("The action budget is never the binding constraint: 4 actions x 10 turns is 40, against")
    A("ground-truth plans that top out at 20. So if more turns still buy success, the extra")
    A("turns are not buying distance, they are buying attempts.")
    A("")
    A("| corpus | model | arm | success | actions | x optimal |")
    A("|---|---|---|---|---|---|")
    COST = [("main", "{m}", "{c}_ivp"), ("B30", "{m}_B30", "{c}_ivp_B30"),
            ("effort high", "{m}_effort-high", "{c}_ivp_effort-high"),
            ("continuous", "{m}_continuous", "{c}_ivp_continuous")]
    for c in CORPUS_DIR:
        for m in ABL_ORDER:
            for label, run, tag in COST:
                cell = Cell(root, run.format(m=m), c, tag.format(c=c))
                if not len(cell):
                    continue
                A(f"| {c} | {SHORT_NAME.get(m, m)} | {label}{cov(len(cell), want[(c, 'ivp')])} "
                  f"| {fmt(over_split(cell, want[(c, 'ivp')]))} | {fmt(cell.mean_actions())} "
                  f"| {fmt(cell.action_ratio(), 2)} |")
    A("")

    # ------------------------------------------------------------- completeness
    A("## 5. Completeness and budget-exhausted episodes")
    A("")
    A("| cell | episodes | of | budget-exhausted |")
    A("|---|---|---|---|")
    short_of = []
    for title, arms in ARMS.items():
        for label, run, tag in arms:
            if label.startswith("main"):
                continue
            for m in ABL_ORDER:
                for c in CORPUS_DIR:
                    cell = Cell(root, run.format(m=m), c, tag.format(c=c))
                    if not len(cell):
                        continue
                    k = cell.budget_killed()
                    w = want[(c, "ivp")]
                    if len(cell) < w or k:
                        A(f"| {SHORT_NAME.get(m, m)} / {label} / {c} | {len(cell)} | {w} "
                          f"| {k} ({100 * k / len(cell):.0f}%) |")
                    if len(cell) < w:
                        short_of.append(w - len(cell))
    A("")
    A(f"Outstanding across the ablations: {sum(short_of)} episodes.")
    A("")

    path = out_dir / "EVAL_RESULTS.md"
    path.write_text("\n".join(L) + "\n")
    print(f"wrote {path} ({len(L)} lines)")


if __name__ == "__main__":
    main()
