"""Build the four plan-length bands of the evaluation set.

A band is selected on the IVP rows (by ``len(gt_action_seq)``); P2V and V2P then
take exactly the same samples, so the three tasks share one length distribution.

Two things are rewritten on the way out:

* ``sample_id`` becomes ``{corpus}_{band}_{scene}_sample_{k}``.  The released
  per-corpus ids collide across separately generated corpora -- two different
  rows were both called ``procthor_test_0068_sample_3`` -- which silently
  mis-assigns rollouts to bands.
* every image path is prefixed with its corpus directory.  The same relative
  path exists under several corpus roots, so an unprefixed path does not just
  fail to resolve, it can resolve to the wrong picture.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

#: Sampling strata.  Plan length is what the generator can be steered by, so it is
#: how the row pool is drawn; the reported bands are by view distance (see D_BANDS).
STRATA = (("b2_6", 2, 6), ("b7_10", 7, 10), ("b11_15", 11, 15), ("b16_20", 16, 20))

#: Reported bands, by the unified view distance d = sqrt((pos/step)^2 + (rot/step_rot)^2).
#: One global pair of cut points, so "long" means the same displacement in every
#: corpus.  Per-corpus tertiles would divide more evenly but would rename the axis
#: for each corpus, and the cross-corpus comparison is the point.  The cost is
#: visible and intended: ScanNet scans are single rooms, its d stops at 8.5, so its
#: long band is smaller and spans 6-8.5 where AI2-THOR's spans 6-20.
D_CUTS = (3.5, 6.0)
D_BANDS = ("short", "medium", "long")

TASKS = (("ivp", "interactive_view_planning"), ("p2v", "path_to_view"), ("v2p", "view_to_path"))

# corpus -> band -> the GENERATION BATCH a band is drawn from, not the released
# corpus.  These are the per-batch directories; the released corpora are named in
# view_agent.eval.build_corpus.CORPUS_DIR and are assembled FROM these.  Never point
# one at the other.
# corpus -> band -> source corpus directory, or a list of them.  Long bands have
# a low yield per scene, so a band may be topped up by a second generation run
# with a different seed; the extra sources are listed after the first.
SOURCES: Dict[str, Dict[str, Any]] = {
    "ai2thor": {
        "b2_6": "data/viewagent15k_procthor_2_10",
        "b7_10": "data/viewagent15k_procthor_2_10",
        "b11_15": "data/viewagent15k_procthor_11_15b",
        "b16_20": "data/viewagent15k_procthor_16_20b",
    },
    "habitat_gs": {
        "b2_6": "data/viewagent15k_habitat_gs_2_10",
        "b7_10": "data/viewagent15k_habitat_gs_2_10",
        "b11_15": "data/viewagent15k_habitat_gs_11_15",
        "b16_20": "data/viewagent15k_habitat_gs_16_20",
    },
    # ScanNet scans are single rooms: the scene span is 2.8 m at the median and
    # 7.5 m at most, so with a 0.5 m step and yaw capped at 180 degrees the
    # shortest optimal plan tops out at 17 steps.  A sweep of all 237 scenes
    # (56,860 sampled pairs, per-axis caps opened to 24 translation / 10 rotation
    # steps) found only 36 pairs at 15 steps or more and none past 17, so this
    # corpus has no 16-20 band -- it is geometrically unreachable, not a tuning
    # failure.
    "scannet": {
        "b2_6": "data/viewagent15k_scannet_2_10",
        "b7_10": "data/viewagent15k_scannet_2_10",
        "b11_15": ["data/viewagent15k_scannet_11_15", "data/viewagent15k_scannet_11_15_t2"],
    },
}

_SAMPLE_RE = re.compile(r"_sample_(\d+)$")


def sample_index(sample_id: str) -> str:
    m = _SAMPLE_RE.search(sample_id)
    return m.group(1) if m else sample_id


def new_sample_id(corpus: str, band: str, row: Dict[str, Any], src_idx: int = 0) -> str:
    # a top-up run repeats scene/sample indices, so tag everything after the first source
    tail = "" if src_idx == 0 else f"s{src_idx}"
    return f"{corpus}_{band}_{row['scene_id']}_sample_{sample_index(row['sample_id'])}{tail}"


def rebase(obj: Any, prefix: str) -> Any:
    """Prefix every image path in a row with its corpus directory."""
    if isinstance(obj, dict):
        return {k: rebase(v, prefix) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rebase(v, prefix) for v in obj]
    if isinstance(obj, str) and obj.endswith((".png", ".jpg", ".jpeg")) and not obj.startswith(prefix):
        return f"{prefix}/{obj}"
    return obj


def build(root: Path, corpus: str, out_dir: Path, per_band: int, seed: int) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    idmap: Dict[str, Dict[str, str]] = {}
    report: Dict[str, Any] = {}
    for band, lo, hi in STRATA:
        if band not in SOURCES[corpus]:
            continue
        srcs = SOURCES[corpus][band]
        srcs = [srcs] if isinstance(srcs, str) else list(srcs)
        rng = random.Random(f"{seed}:{corpus}:{band}")
        # pick the band's samples, drawing from each source in turn
        picked: List[Tuple[int, str]] = []  # (source index, original sample_id)
        pool: List[Tuple[int, str]] = []
        missing = []
        for j, src in enumerate(srcs):
            ivp_path = root / src / "interactive_view_planning_test.jsonl"
            if not ivp_path.exists() or ivp_path.stat().st_size == 0:
                missing.append(str(ivp_path))
                continue
            rows = [json.loads(l) for l in ivp_path.open()]
            hits = [r["sample_id"] for r in rows if lo <= len(r["gt_action_seq"]) <= hi]
            if len(set(hits)) != len(hits):
                raise RuntimeError(f"{corpus}/{band}/{src}: duplicate sample_id inside one corpus")
            pool.extend((j, sid) for sid in hits)
        rng.shuffle(pool)
        picked = pool[:per_band]
        if not picked:
            report[band] = {"error": f"no rows; missing={missing}"}
            continue
        keep = {}
        for j, sid in picked:
            keep.setdefault(j, set()).add(sid)
        report[band] = {"src": srcs, "n": len(picked), "missing_sources": missing}
        for task, stem in TASKS:
            written: List[str] = []
            lens: List[int] = []
            with (out_dir / f"{band}_{task}.jsonl").open("w") as f:
                for j, src in enumerate(srcs):
                    path = root / src / f"{stem}_test.jsonl"
                    if not path.exists() or j not in keep:
                        continue
                    for r in (json.loads(l) for l in path.open()):
                        if r["sample_id"] not in keep[j]:
                            continue
                        prev = r["sample_id"]
                        if "gt_action_seq" in r:
                            lens.append(len(r["gt_action_seq"]))
                        r = rebase(r, src)
                        r["sample_id"] = new_sample_id(corpus, band, r, j)
                        r["band"] = band
                        r["corpus"] = corpus
                        r["source_dir"] = src
                        # rollout rewriting only needs the reused single-source bands;
                        # qualify extra sources so a top-up cannot overwrite an entry
                        key = prev if j == 0 else f"{src}::{prev}"
                        idmap.setdefault(band, {})[key] = r["sample_id"]
                        f.write(json.dumps(r) + "\n")
                        written.append(r["sample_id"])
            report[band][task] = len(written)
            if lens:
                report[band]["len_min"], report[band]["len_max"] = min(lens), max(lens)
    (out_dir / "idmap.json").write_text(json.dumps(idmap, indent=2))
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="repo root the corpus dirs sit under")
    ap.add_argument("--corpus", required=True, choices=sorted(SOURCES))
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--per_band", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root = Path(args.root)
    out = Path(args.out_dir) if args.out_dir else root / "data" / "bands" / args.corpus
    report = build(root, args.corpus, out, args.per_band, args.seed)
    for band, info in report.items():
        print(f"  {band}: {json.dumps(info)}")


if __name__ == "__main__":
    main()
