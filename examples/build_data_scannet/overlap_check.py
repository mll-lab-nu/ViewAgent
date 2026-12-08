"""How many pairs of one corpus repeat, or nearly repeat, a pair of another (same scene).

    python examples/build_data_scannet/overlap_check.py --corpus data/scannet_50k --reference data/scannet \
        [--pos_m 0.25 --rot_deg 15] [--out overlap.json]

A pair of --corpus is an exact repeat when a --reference pair of the same scene has the same initial and target
cameras (1e-6), and a near repeat when both cameras lie within --pos_m and --rot_deg of that pair's. Splits are
read from both corpora's IVP files; the check also reports scenes that sit in different splits.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

SPLITS = ("train", "dev", "test")


def cams(root: Path):
    out = collections.defaultdict(list)
    split_of = {}
    for sp in SPLITS:
        for line in open(root / f"interactive_view_planning_{sp}.jsonl", encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                det = r["image_detail"]
                out[r["scene_id"]].append((sp, np.asarray(det["init_view"]["c2w_extrinsics"], dtype=np.float64),
                                           np.asarray(det["target_view"]["c2w_extrinsics"], dtype=np.float64)))
                split_of[r["scene_id"]] = sp
    return out, split_of


def close(a: np.ndarray, b: np.ndarray, pos_m: float, rot_deg: float) -> bool:
    if np.linalg.norm(a[:3, 3] - b[:3, 3]) > pos_m:
        return False
    c = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))) <= rot_deg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--pos_m", type=float, default=0.25)
    ap.add_argument("--rot_deg", type=float, default=15.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    new, new_split = cams(Path(args.corpus))
    ref, ref_split = cams(Path(args.reference))
    counts = {sp: collections.Counter() for sp in SPLITS}
    for scene, rows in new.items():
        others = ref.get(scene, [])
        for sp, i0, t0 in rows:
            counts[sp]["pairs"] += 1
            exact = any(np.abs(i0 - i1).max() <= 1e-6 and np.abs(t0 - t1).max() <= 1e-6 for _, i1, t1 in others)
            near = exact or any(close(i0, i1, args.pos_m, args.rot_deg) and close(t0, t1, args.pos_m, args.rot_deg)
                                for _, i1, t1 in others)
            counts[sp]["exact_repeats"] += exact
            counts[sp]["near_repeats"] += near
    moved = {s: [ref_split[s], new_split[s]] for s in new_split if s in ref_split and ref_split[s] != new_split[s]}
    res = {"corpus": args.corpus, "reference": args.reference, "near": {"pos_m": args.pos_m, "rot_deg": args.rot_deg},
           "splits": {sp: dict(c) for sp, c in counts.items()}, "scenes_in_both": len(set(new) & set(ref)),
           "scenes_only_in_corpus": len(set(new) - set(ref)), "scenes_in_other_split": moved}
    text = json.dumps(res, indent=1)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
