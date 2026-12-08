"""Is the agent inferring the target pose, or searching for it?

Interactive view planning asks the camera to end at a pose the target image was
taken from. Nothing requires walking the ground-truth path: the target image
fixes the pose geometrically, so an agent that reads it can turn and go. The
alternative is to wander until the view matches, which is a search.

The two are told apart by what an episode spends. The action budget is turns x
actions-per-turn, and at the main table's 10 turns that is 40 primitive actions
against ground-truth plans that top out around 20 -- so the budget never blocks
the path. If more turns still buy success, the extra turns are not buying
distance, they are buying attempts.

    python -m view_agent.eval.search_vs_inference
    python -m view_agent.eval.search_vs_inference --arms main B20 B30
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import statistics
from pathlib import Path
from typing import Dict, List, Optional

from view_agent.eval.build_corpus import CORPUS_DIR
from view_agent.eval.distance_bands import BANDS, DEFAULT_CUTS, SHORT_NAME, band_of, \
    corpus_rows, view_distance_of


class Ep:
    """One episode, reduced to what separates a plan from a search."""

    __slots__ = ("sid", "ok", "acts", "gt", "turns", "submitted")

    def __init__(self, sid, ok, acts, gt, turns, submitted):
        self.sid, self.ok, self.acts = sid, ok, acts
        self.gt, self.turns, self.submitted = gt, turns, submitted

    @property
    def ratio(self) -> Optional[float]:
        return self.acts / self.gt if self.gt else None


def read(root: Path, run: str, corpus: str, tag: str) -> List[Ep]:
    out: List[Ep] = []
    pat = root / "exps" / "eval" / run / corpus / f"tag_{tag}" / "2026*" / "metrics.json"
    for m in glob.glob(str(pat)):
        try:
            d = json.loads(Path(m).read_text())
        except Exception:                                   # noqa: BLE001
            continue
        if d.get("finish_reason") == "error":
            continue
        infos = d.get("infos") or []
        if not infos:
            continue
        first, last = infos[0], infos[-1]
        sid = first.get("sample_id")
        gt = len(first.get("gt_action_seq") or [])
        out.append(Ep(sid, bool(d.get("success")), int(last.get("primitive_actions") or 0),
                      gt, int(last.get("turns_used") or d.get("num_turns") or 0),
                      bool(last.get("submitted"))))
    return out


def mean(xs) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def fmt(x, nd=1) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


ARMS = {"main": ("{m}", "{c}_ivp"),
        "B20": ("{m}_B20", "{c}_ivp_B20"),
        "B30": ("{m}_B30", "{c}_ivp_B30"),
        "medium": ("{m}_effort-medium", "{c}_ivp_effort-medium"),
        "high": ("{m}_effort-high", "{c}_ivp_effort-high")}
MODELS = ["azure_gpt-6-astra", "google_gemini-3.8-flash",
          "meta_muse-spark-1.3-contributor", "z-ai_glm-5.3-flash"]


def cost_table(root: Path, models: List[str], arms: List[str]) -> None:
    """What each arm buys, against what it spends.

    The two levers separate here. Thinking harder leaves the number of actions
    where it was and moves the success rate; a bigger turn budget roughly doubles
    the actions for a few points. An agent that reasons about the target pose does
    not need to visit more of the room to find it.
    """
    print("\n=== what each arm buys, and what it spends to get there")
    print(f"{'corpus':11s}{'model':17s}{'arm':8s}{'succ%':>7s}{'turns':>7s}"
          f"{'actions':>9s}{'x optimal':>11s}")
    for corpus in CORPUS_DIR:
        for m in models:
            for arm in arms:
                run, tag = ARMS[arm]
                eps = read(root, run.format(m=m), corpus, tag.format(c=corpus))
                if not eps:
                    continue
                ratios = [e.ratio for e in eps if e.ratio is not None]
                print(f"{corpus:11s}{SHORT_NAME.get(m, m):17s}{arm:8s}"
                      f"{100 * sum(e.ok for e in eps) / len(eps):>7.1f}"
                      f"{mean([e.turns for e in eps]):>7.1f}"
                      f"{mean([e.acts for e in eps]):>9.1f}"
                      f"{fmt(mean(ratios)):>10s}x")
            print()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--arms", nargs="*", default=["main", "B20", "B30"])
    ap.add_argument("--cost", action="store_true",
                    help="success against actions spent, per arm")
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--cuts", default=",".join(str(c) for c in DEFAULT_CUTS))
    args = ap.parse_args()
    root = Path(args.root)
    cuts = tuple(float(x) for x in args.cuts.split(","))

    if args.cost:
        cost_table(root, args.models, args.arms)
        return

    # 1. the budget is not the geometry
    print("=== is the action budget ever the binding constraint?")
    print(f"{'corpus':12s}{'rows':>7s}{'gt plan: mean':>15s}{'p95':>7s}{'max':>7s}"
          f"{'actions at 10 turns':>22s}")
    for corpus in CORPUS_DIR:
        rows = corpus_rows(root, corpus, "ivp")
        if not rows:
            continue
        gts = sorted(len(r.get("gt_action_seq") or []) for r in rows.values())
        p95 = gts[int(0.95 * (len(gts) - 1))]
        print(f"{corpus:12s}{len(gts):>7d}{mean(gts):>15.1f}{p95:>7d}{max(gts):>7d}{40:>22d}")
    print("  the main table allows 4 actions x 10 turns = 40; no target needs that many.")

    # 2. what an episode actually spends
    for corpus in CORPUS_DIR:
        rows = corpus_rows(root, corpus, "ivp")
        if not rows:
            continue
        dist = {sid: view_distance_of(r) for sid, r in rows.items()}
        print(f"\n=== {corpus}: actions spent per ground-truth action "
              f"(succeeded | failed), and turns used")
        print(f"{'model':20s}" + "".join(f"{a:>26s}" for a in args.arms))
        for model in args.models:
            cells = []
            for arm in args.arms:
                run, tag = ARMS[arm]
                eps = read(root, run.format(m=model), corpus, tag.format(c=corpus))
                if not eps:
                    cells.append("-")
                    continue
                won = [e.ratio for e in eps if e.ok]
                lost = [e.ratio for e in eps if not e.ok]
                cells.append(f"{fmt(mean(won))}x | {fmt(mean(lost))}x  t={fmt(mean([e.turns for e in eps]))}")
            print(f"{SHORT_NAME.get(model, model):20s}" + "".join(f"{c:>26s}" for c in cells))

        # 3. where the extra turns land
        print(f"\n--- {corpus}: of the episodes a longer budget newly solves, "
              f"how far past turn 10 did they run?")
        for model in args.models:
            base = {e.sid: e for e in read(root, model, corpus, f"{corpus}_ivp")}
            for arm in args.arms:
                if arm == "main":
                    continue
                run, tag = ARMS[arm]
                eps = read(root, run.format(m=model), corpus, tag.format(c=corpus))
                gained = [e for e in eps if e.ok and e.sid in base and not base[e.sid].ok]
                if not gained:
                    continue
                late = sum(1 for e in gained if e.turns > 10)
                by: Dict[str, int] = collections.defaultdict(int)
                for e in gained:
                    d = dist.get(e.sid)
                    if d is not None:
                        by[band_of(d, cuts)] += 1
                spread = " ".join(f"{b}={by.get(b, 0)}" for b in BANDS)
                print(f"  {SHORT_NAME.get(model, model):18s} {arm:4s} "
                      f"newly solved {len(gained):3d}, {late:3d} of them "
                      f"({100 * late / len(gained):.0f}%) needed turn 11+   {spread}")


if __name__ == "__main__":
    main()
