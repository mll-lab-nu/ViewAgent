"""Report success by view-distance band, for any model, corpus and task.

Bands are a cut made when the report is built, not a property of the data. Each
released corpus is a single test split with short, medium and long mixed together,
and every row carries the poses its distance is computed from

    d = sqrt((position offset / translation step)^2 + (rotation offset / rotation step)^2)

so changing the cut points changes the report and nothing else -- no regeneration,
no re-evaluation.

Cut points are global rather than per-corpus, so a band name means the same
displacement everywhere. The cost is visible and intended: ScanNet scans are
single rooms and its d stops at 8.5, so its long band spans 6-8.5 where AI2-THOR's
spans 6-20.

    python -m view_agent.eval.distance_bands                      # every model
    python -m view_agent.eval.distance_bands --task p2v --cuts 3,7
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import statistics
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from view_agent.eval.build_corpus import CORPUS_DIR, TASK_STEM

BANDS = ("short", "medium", "long")
DEFAULT_CUTS = (3.5, 6.0)
ORDER = ["azure_gpt-6-astra", "openai_gpt-5.6-sol", "google_gemini-3.8-flash",
         "meta_muse-spark-1.3-contributor", "z-ai_glm-5.3-flash", "qwen_qwen3.8-max-0902"]
SHORT_NAME = {"azure_gpt-6-astra": "gpt-6", "openai_gpt-5.6-sol": "gpt-5.6-sol",
              "google_gemini-3.8-flash": "gemini-3.8-flash",
              "meta_muse-spark-1.3-contributor": "muse-spark-1.3",
              "z-ai_glm-5.3-flash": "glm-5.3-flash", "qwen_qwen3.8-max-0902": "qwen3.8-max"}


def view_distance_of(row: dict) -> Optional[float]:
    """d for one row: the value stored with it, else recomputed from its poses."""
    if row.get("view_distance") is not None:
        return float(row["view_distance"])
    vp = (row.get("meta") or {}).get("view_pair") or {}
    if vp.get("unified_distance") is not None:
        return float(vp["unified_distance"])
    from view_agent.envs._common.data_processing.view_pairs import view_distance

    det = row.get("image_detail") or {}
    init, tgt = det.get("init_view"), det.get("target_view")
    if not init or not tgt:
        return None
    meta = row.get("meta") or {}
    d, _, _ = view_distance(np.asarray(init["c2w_extrinsics"], dtype=float),
                            np.asarray(tgt["c2w_extrinsics"], dtype=float),
                            float(meta.get("step_translation_m", 0.5)),
                            float(meta.get("step_rotation_deg", 30.0)))
    return float(d)


def band_of(d: float, cuts: Tuple[float, float]) -> str:
    return BANDS[0] if d < cuts[0] else (BANDS[1] if d < cuts[1] else BANDS[2])


def corpus_rows(root: Path, corpus: str, task: str) -> Dict[str, dict]:
    f = root / "data" / CORPUS_DIR[corpus] / f"{TASK_STEM[task]}_test.jsonl"
    if not f.is_file():
        return {}
    return {r["sample_id"]: r for r in (json.loads(l) for l in f.open())}


def scored_episodes(root: Path, run: str, corpus: str, task: str) -> List[Tuple[str, bool]]:
    """(sample id, success) for every episode that did not end in an error."""
    out: List[Tuple[str, bool]] = []
    pattern = root / "exps" / "eval" / run / corpus / f"tag_{corpus}_{task}" / "2026*" / "metrics.json"
    for m in glob.glob(str(pattern)):
        try:
            d = json.loads(Path(m).read_text())
        except Exception:                                   # noqa: BLE001
            continue
        if d.get("finish_reason") == "error":
            continue
        infos = d.get("infos") or []
        sid = infos[0].get("sample_id") if infos and isinstance(infos[0], dict) else None
        if sid:
            out.append((sid, bool(d.get("success"))))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--task", default="ivp", choices=sorted(TASK_STEM))
    ap.add_argument("--runs", nargs="*", default=ORDER)
    ap.add_argument("--cuts", default=",".join(str(c) for c in DEFAULT_CUTS),
                    help="two view distances, e.g. 3.5,6")
    args = ap.parse_args()
    root = Path(args.root)
    cuts = tuple(float(x) for x in args.cuts.split(","))

    for corpus in CORPUS_DIR:
        rows = corpus_rows(root, corpus, args.task)
        if not rows:
            continue
        dist = {sid: view_distance_of(r) for sid, r in rows.items()}
        spans: Dict[str, List[float]] = collections.defaultdict(list)
        for d in dist.values():
            if d is not None:
                spans[band_of(d, cuts)].append(d)

        header = "  ".join(
            f"{b} (n={len(spans.get(b, []))}, d {min(spans[b]):.1f}-{max(spans[b]):.1f})"
            if spans.get(b) else f"{b} (n=0)" for b in BANDS)
        print(f"\n=== {corpus} / {args.task.upper()}   {header}")
        print(f"{'model':20s}" + "".join(f"{b:>10s}" for b in BANDS) + f"{'plan len':>28s}")

        for run in args.runs:
            eps = scored_episodes(root, run, corpus, args.task)
            if not eps:
                continue
            got: Dict[str, List[bool]] = collections.defaultdict(list)
            plan: Dict[str, List[int]] = collections.defaultdict(list)
            for sid, ok in eps:
                d = dist.get(sid)
                if d is None:
                    continue
                b = band_of(d, cuts)
                got[b].append(ok)
                plan[b].append(len(rows[sid].get("gt_action_seq") or []))
            cells = []
            for b in BANDS:
                v = got.get(b)
                cells.append(f"{100 * sum(v) / len(v):.1f}" if v else "-")
            lens = "  ".join(
                f"{statistics.mean(plan[b]):.0f}" if plan.get(b) else "-" for b in BANDS)
            print(f"{SHORT_NAME.get(run, run):20s}" + "".join(f"{c:>10s}" for c in cells)
                  + f"{lens:>28s}")
    print(f"\ncut points: d < {cuts[0]} / {cuts[0]}-{cuts[1]} / > {cuts[1]}"
          "   (plan len = mean ground-truth actions per band)")


if __name__ == "__main__":
    main()
