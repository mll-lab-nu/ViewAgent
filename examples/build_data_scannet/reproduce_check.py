"""Regenerate a few benchmark scenes with the benchmark's settings and compare them with the stored first build:
same pairs, plans, distractor sequences and answer slots, and bit-identical images. Run it in the habitat env
before building more data on a machine, so the new data comes from exactly the renderer and code the benchmark
came from.

    $HABITAT_PY examples/build_data_scannet/reproduce_check.py --first_build data/scannet_first_build \
        --src_root data/viewagent15k_scannet_habitat --scenes scene0011_00,scene0518_00 --gpu 0 --tmp /tmp/reproduce_check

The generator runs its `scenes` stage (seed 0, the paper profile: the benchmark's settings) into --tmp, then
every generated row is compared with the first build's scene shard, and every image the first build kept
(initial view, four options, top-down) is compared pixel by pixel. Exits 1 on any difference.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REC_KEYS = ("walk", "frames", "gt_seq", "init_c2w", "target_c2w")


def pixels(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--first_build", required=True)
    ap.add_argument("--src_root", required=True)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--tmp", required=True)
    ap.add_argument("--out", default=None, help="also write the JSON summary here")
    args = ap.parse_args()
    ref_root, tmp = Path(args.first_build), Path(args.tmp)
    if tmp.exists() and any(tmp.iterdir()):
        raise SystemExit(f"--tmp {tmp} is not empty")
    cmd = [sys.executable, "-m", "view_agent.envs._common.data_processing.generate_view_pairs", "--corpus", "scannet",
           "--profile", "paper", "--src_root", args.src_root, "--out_root", str(tmp), "--stage", "scenes",
           "--scenes", args.scenes, "--gpus", str(args.gpu), "--workers", "1"]
    subprocess.run(cmd, check=True)
    summary = {"scenes": {}, "ok": True}
    for scene in args.scenes.split(","):
        new = json.loads((tmp / "_shards" / "scenes" / f"{scene}.json").read_text())
        ref = json.loads((ref_root / "_shards" / "scenes" / f"{scene}.json").read_text())
        s = {"rows_new": len(new["rows"]), "rows_ref": len(ref["rows"]), "row_mismatch": [], "images": 0,
             "images_identical": 0, "png_bytes_identical": 0, "image_mismatch": []}
        for i, (a, b) in enumerate(zip(new["rows"], ref["rows"])):
            for k in REC_KEYS:
                if not np.array_equal(np.asarray(a["rec"][k]), np.asarray(b["rec"][k])):
                    s["row_mismatch"].append(f"row {i}: {k}")
            ma, mb = a["rows"]["p2v"]["meta"], b["rows"]["p2v"]["meta"]
            for k in ("gt_label", "option_action_seq_letters"):
                if ma.get(k) != mb.get(k):
                    s["row_mismatch"].append(f"row {i}: {k}")
        files = [f"{scene}/top_down_view.png"]
        for b in ref["rows"]:
            d = ref_root / b["rec"]["dir"]
            if d.is_dir():  # kept in the first build (the merge removed the surplus samples)
                files += [f"{b['rec']['dir']}/{n}" for n in ("initial_view.png", "option_000.png", "option_001.png",
                                                             "option_002.png", "option_003.png")]
        for rel in files:
            s["images"] += 1
            p_new, p_ref = tmp / rel, ref_root / rel
            if not p_new.exists():
                s["image_mismatch"].append(f"{rel}: not generated")
                continue
            if np.array_equal(pixels(p_new), pixels(p_ref)):
                s["images_identical"] += 1
            else:
                s["image_mismatch"].append(rel)
            s["png_bytes_identical"] += int(p_new.read_bytes() == p_ref.read_bytes())
        s["ok"] = (s["rows_new"] == s["rows_ref"] and not s["row_mismatch"] and s["images"] == s["images_identical"])
        summary["ok"] &= s["ok"]
        summary["scenes"][scene] = s
    text = json.dumps(summary, indent=1)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
