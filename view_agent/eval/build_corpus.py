"""Assemble one corpus per environment from the per-stratum sources.

The evaluation set is the rows that were actually drawn for it; this concatenates
them into a single `{task}_{split}.jsonl` per environment, so the released data
has one view of each environment rather than three dated directories.  Bands are
not part of the files: every row carries its `view_distance`, and short / medium /
long are cut from that when a report is built.

Row order defines the seed the evaluation harness uses (row i is seed i, with row
0 addressed as seed N), so it is fixed here -- sorted by sample_id -- and must not
change afterwards without remapping existing rollouts.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

#: The released corpus of each environment.  These names are the ones every config
#: and script points at; the per-batch directories they are assembled from keep
#: their own names and are archived once the corpus is built.  Never let a corpus
#: share a name with one of its sources -- writing the assembled file then destroys
#: the source it was built from.
CORPUS_DIR = {
    "ai2thor": "viewagent15k_ai2thor",
    "habitat_gs": "viewagent15k_habitat_gs",
    "scannet": "viewagent15k_scannet",
}
TASK_STEM = {"ivp": "interactive_view_planning", "p2v": "path_to_view", "v2p": "view_to_path"}


def view_distance_of(row: dict) -> float | None:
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


#: the released corpora disagree on what the held-out split is called
SPLIT_ALIASES = {"eval": ("eval", "dev"), "train": ("train",)}


def build_trainval(root: Path, corpus: str, split: str,
                   ids: Dict[Tuple[str, str], str]) -> Dict[str, int]:
    """train / eval rows, taken from every source of this corpus.

    Test comes from the evaluation selection (see build); these splits take
    whatever the sources hold, renumbered with the same global id map so a
    sample keeps one identity across the whole release.
    """
    from view_agent.eval.renumber_corpus import source_dirs

    out_dir = root / "data" / CORPUS_DIR[corpus]
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, int] = {}
    for task, stem in TASK_STEM.items():
        rows: List[dict] = []
        seen = set()
        for src in source_dirs(corpus):
            for alias in SPLIT_ALIASES[split]:
                f = root / src / f"{stem}_{alias}.jsonl"
                if not f.exists():
                    continue
                for line in f.open():
                    r = json.loads(line)
                    new_id = ids.get((src, r["sample_id"]))
                    if new_id is None or new_id in seen:
                        continue
                    seen.add(new_id)
                    r["original_sample_id"] = r["sample_id"]
                    r["sample_id"] = new_id
                    # paths in a source corpus are relative to it
                    r = _prefix_paths(r, src)
                    d = view_distance_of(r)
                    if d is not None:
                        r["view_distance"] = round(d, 4)
                    rows.append(r)
        if not rows:
            continue
        rows.sort(key=lambda r: r["sample_id"])
        (out_dir / f"{stem}_{split}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n")
        counts[task] = len(rows)
    return counts


def _prefix_paths(obj, prefix: str):
    """Make a source-relative image path resolvable from the repo root."""
    if isinstance(obj, dict):
        return {k: _prefix_paths(v, prefix) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_prefix_paths(v, prefix) for v in obj]
    if isinstance(obj, str) and obj.endswith((".png", ".jpg", ".jpeg")) \
            and not obj.startswith(prefix) and not obj.startswith("data/"):
        return f"{prefix}/{obj}"
    return obj


def build(root: Path, bands_dir: Path, corpus: str, split: str) -> Dict[str, int]:
    out_dir = root / "data" / CORPUS_DIR[corpus]
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, int] = {}
    for task, stem in TASK_STEM.items():
        rows: List[dict] = []
        for f in sorted(glob.glob(str(bands_dir / corpus / f"b*_{task}.jsonl"))):
            for line in open(f):
                rows.append(json.loads(line))
        if not rows:
            continue
        seen = set()
        uniq = []
        for r in rows:
            if r["sample_id"] in seen:
                raise SystemExit(f"{corpus}/{task}: duplicate sample_id {r['sample_id']}")
            seen.add(r["sample_id"])
            d = view_distance_of(r)
            if d is not None:
                r["view_distance"] = round(d, 4)
            r.pop("band", None)          # bands are a report-time cut, not a stored label
            r.pop("sampling_stratum", None)
            uniq.append(r)
        uniq.sort(key=lambda r: r["sample_id"])
        path = out_dir / f"{stem}_{split}.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in uniq) + "\n")
        counts[task] = len(uniq)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--bands_dir", default="data/bands")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    from view_agent.eval.renumber_corpus import assign_ids

    root = Path(args.root)
    for corpus in CORPUS_DIR:
        counts = build(root, Path(args.bands_dir), corpus, "test")
        if counts:
            print(f"{corpus:11s} test  -> {counts}")
        ids = assign_ids(root, corpus)
        for split in ("train", "eval"):
            c = build_trainval(root, corpus, split, ids)
            if c:
                print(f"{corpus:11s} {split:5s} -> {c}")


if __name__ == "__main__":
    main()
