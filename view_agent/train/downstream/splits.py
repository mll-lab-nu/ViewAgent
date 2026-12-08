"""Held-out validation slices of the downstream training splits (paper Table 7 / App. D.2).

Checkpoint selection of every training run here validates on a held-out slice of the TRAIN split,
never on dev or test. The slice is disjoint by scene (or image group) from the rows that train:

- P2V / V2P (the ScanNet corpus): the two train files are parallel -- row i of each is the same view pair
  (same ``scene_id`` / ``sample_id``) -- so one set of held-out scenes serves both;
- MindCube: whole image groups (``other_all_image/<setting>/<group>``, the directory of a row's views),
  drawn per setting in proportion to its rows, so the slice keeps the among / around / rotation mix.

Draw: the sorted unit ids, shuffled by ``random.Random(seed)``, taken in that order until the held-out
rows reach the target. A split is drawn once and committed (``splits/<name>.json``: the held-out units,
the seed and target, the row counts and the sha256 of every source file); :func:`load_split` reads it
back and refuses a source file whose digest differs.

    python -m view_agent.train.downstream.splits p2v_v2p --corpus <ScanNet corpus> --out splits/scannet_p2v_v2p.json
    python -m view_agent.train.downstream.splits mindcube --corpus <MindCube root> --out splits/mindcube.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

HERE = Path(__file__).resolve().parent
SPLIT_DIR = HERE / "splits"

P2V_TRAIN, V2P_TRAIN = "path_to_view_train.jsonl", "view_to_path_train.jsonl"
MINDCUBE_TRAIN = "raw/MindCube_train.jsonl"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_rows(path: Path) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def scene_unit(row: Dict[str, Any]) -> str:
    return str(row["scene_id"])


def image_group_unit(row: Dict[str, Any]) -> str:
    imgs = row.get("images") or []
    if not imgs:
        raise ValueError(f"row {row.get('id')} has no images")
    groups = {os.path.dirname(p) for p in imgs}
    if len(groups) != 1:
        raise ValueError(f"row {row.get('id')} spans several image groups: {sorted(groups)}")
    return groups.pop()


def setting_of_group(group: str) -> str:
    """``other_all_image/<setting>/<group>`` -> ``<setting>``."""
    parts = group.split("/")
    return parts[1] if len(parts) >= 3 else parts[0]


def draw_units(unit_rows: Dict[str, int], target_rows: int, seed: int) -> List[str]:
    """Units (sorted, then shuffled by ``seed``) taken in order until their rows reach ``target_rows``."""
    order = sorted(unit_rows)
    random.Random(seed).shuffle(order)
    out, n = [], 0
    for u in order:
        if n >= target_rows:
            break
        out.append(u)
        n += unit_rows[u]
    return sorted(out)


def check_parallel(p2v: Sequence[Dict[str, Any]], v2p: Sequence[Dict[str, Any]]) -> None:
    if len(p2v) != len(v2p):
        raise ValueError(f"P2V / V2P train files differ in length: {len(p2v)} vs {len(v2p)}")
    bad = [i for i, (a, b) in enumerate(zip(p2v, v2p))
           if (a["scene_id"], a["sample_id"]) != (b["scene_id"], b["sample_id"])]
    if bad:
        raise ValueError(f"P2V / V2P train rows are not parallel (first mismatching rows {bad[:5]})")


def draw_p2v_v2p(corpus: Path, target_rows: int = 300, seed: int = 0) -> Dict[str, Any]:
    p2v, v2p = read_rows(corpus / P2V_TRAIN), read_rows(corpus / V2P_TRAIN)
    check_parallel(p2v, v2p)
    rows = Counter(scene_unit(r) for r in p2v)
    units = draw_units(rows, target_rows, seed)
    n_val = sum(rows[u] for u in units)
    return {"name": "scannet_p2v_v2p", "unit": "scene_id", "seed": seed, "target_rows": target_rows,
            "heldout_units": units, "rows_per_file": {"val": n_val, "train": len(p2v) - n_val},
            "units": {"val": len(units), "train": len(rows) - len(units)},
            "sources": {P2V_TRAIN: file_sha256(corpus / P2V_TRAIN), V2P_TRAIN: file_sha256(corpus / V2P_TRAIN)}}


def draw_mindcube(root: Path, target_rows: int = 500, seed: int = 0) -> Dict[str, Any]:
    rows = read_rows(root / MINDCUBE_TRAIN)
    per_group = Counter(image_group_unit(r) for r in rows)
    by_setting: Dict[str, Dict[str, int]] = defaultdict(dict)
    for g, n in per_group.items():
        by_setting[setting_of_group(g)][g] = n
    units: List[str] = []
    for i, setting in enumerate(sorted(by_setting)):
        groups = by_setting[setting]
        share = round(target_rows * sum(groups.values()) / len(rows))
        units += draw_units(groups, share, seed + i)
    units = sorted(units)
    n_val = sum(per_group[u] for u in units)
    return {"name": "mindcube", "unit": "image_group", "seed": seed, "target_rows": target_rows,
            "heldout_units": units, "rows_per_file": {"val": n_val, "train": len(rows) - n_val},
            "units": {"val": len(units), "train": len(per_group) - len(units)},
            "val_rows_by_setting": dict(sorted(Counter(setting_of_group(image_group_unit(r)) for r in rows
                                                       if image_group_unit(r) in set(units)).items())),
            "sources": {MINDCUBE_TRAIN: file_sha256(root / MINDCUBE_TRAIN)}}


def load_split(path: Path, root: Path, verify: bool = True) -> Dict[str, Any]:
    """The committed split; with ``verify`` every source file under ``root`` must have the recorded sha256."""
    split = json.loads(Path(path).read_text())
    if verify:
        for rel, sha in split["sources"].items():
            got = file_sha256(Path(root) / rel)
            if got != sha:
                raise ValueError(f"{Path(root) / rel}: sha256 {got} differs from the split's {sha} ({path}); "
                                 "the held-out slice was drawn on another file")
    return split


def partition(rows: Sequence[Dict[str, Any]], heldout: Sequence[str],
              unit: Callable[[Dict[str, Any]], str]) -> Tuple[List[int], List[int]]:
    """(train row indices, held-out row indices), both ascending."""
    held = set(heldout)
    train, val = [], []
    for i, r in enumerate(rows):
        (val if unit(r) in held else train).append(i)
    found = {unit(rows[i]) for i in val}
    if found != held:
        raise ValueError(f"{len(held - found)} held-out units have no row (e.g. {sorted(held - found)[:3]})")
    return train, val


UNIT_FNS = {"scene_id": scene_unit, "image_group": image_group_unit}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["p2v_v2p", "mindcube"])
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--target-rows", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.task == "p2v_v2p":
        split = draw_p2v_v2p(a.corpus, a.target_rows or 300, a.seed)
    else:
        split = draw_mindcube(a.corpus, a.target_rows or 500, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(split, indent=1) + "\n")
    print(json.dumps({k: v for k, v in split.items() if k != "heldout_units"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
