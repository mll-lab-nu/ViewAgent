"""Check the ScanNet render service by re-rendering stored dataset views and comparing pixels.

    python -m view_agent.train.graphrl.eval.render_check --client-url-file client_url.txt [--render-token ...] --out exps/render_check
    python -m view_agent.train.graphrl.eval.render_check --jsonl <train jsonl> --n 8 ...      # random rows instead of the fixture

``/health`` only says the balancer is up. This is the standard test: the 12 stored views of
``examples/setup/render_check_views.json`` (train / eval / test x 2 scenes x initial+target view, with their
c2w extrinsics + intrinsics, the same call the environments make) are re-rendered through the service and
each render is compared with the dataset's own PNG of that view:
mean absolute pixel difference (0-255), plus a blank-frame test (grey std). A side-by-side image per
view goes to ``--out``. Exit code 1 when any view fails, so a launcher can gate on it.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from view_agent.envs._common.geometry import c2w_extrinsic_to_se3
from view_agent.train.graphrl.sft_gen._common.render import GoalRenderer


def _pose6(c2w) -> list[float]:
    return [float(x) for x in c2w_extrinsic_to_se3(np.asarray(c2w, dtype=np.float64), degrees=True)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--views-file", default=None,
                    help="the standard fixture (examples/setup/render_check_views.json): fixed stored views to re-render")
    ap.add_argument("--jsonl", default=None, help="instead of the fixture: draw --n rows from --n scenes of this jsonl")
    ap.add_argument("--n", type=int, default=8, help="rows (= scenes) to check when drawing from --jsonl")
    ap.add_argument("--views", default="init_view,target_view", help="which stored views to re-render (jsonl mode)")
    ap.add_argument("--data-dir", default="data/viewagent15k_scannet", help="where the fixture's image paths live")
    ap.add_argument("--out", default="exps/render_check")
    ap.add_argument("--root", default=".")
    ap.add_argument("--client-url-file", default=None, help="render service URL file (default <root>/client_url.txt)")
    ap.add_argument("--render-token", default=None)
    ap.add_argument("--max-diff", type=float, default=8.0, help="fail above this mean |render - dataset| (0-255); correct renders measure 0-1.5, a 1 m pose error ~28")
    ap.add_argument("--min-std", type=float, default=8.0, help="fail below this grey std (blank / black frame)")
    ap.add_argument("--scans-dir", default=None,
                    help="ScanNet scans root; fixture views whose scene is not downloaded there are skipped (partial-data machines)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root = Path(args.root).resolve()
    # the views to re-render: {scene_id, sample_id, view, image, c2w_extrinsics, c2w_intrinsics}
    if args.jsonl:
        data_dir = Path(args.jsonl).resolve().parent
        rows = [json.loads(l) for l in open(args.jsonl, encoding="utf-8")]
        rng = random.Random(args.seed)
        by_scene: dict[str, list[dict]] = {}
        for r in rows:
            by_scene.setdefault(r["scene_id"], []).append(r)
        scenes = sorted(by_scene)
        rng.shuffle(scenes)
        views = [{"scene_id": r["scene_id"], "sample_id": r["sample_id"], "view": v, **r["image_detail"][v]}
                 for r in (rng.choice(by_scene[s]) for s in scenes[: args.n]) for v in args.views.split(",")]
        for v in views:
            v["image"] = v.pop("path")
    else:
        fixture = Path(args.views_file or Path(__file__).resolve().parents[4] / "examples/setup/render_check_views.json")
        views = json.loads(fixture.read_text(encoding="utf-8"))["views"]
        data_dir = (root / args.data_dir)
    skipped = []
    if args.scans_dir:
        scans = Path(args.scans_dir)
        scans = scans if scans.is_absolute() else root / scans
        skipped = [v for v in views if not (scans / v["scene_id"]).is_dir()]
        views = [v for v in views if (scans / v["scene_id"]).is_dir()]
        for v in skipped:
            print(f"skip   {v.get('split', '-'):6s} {v['scene_id']:14s} {v['view']:12s} (scene not under {scans})")
        if not views:
            print("no fixture scene is downloaded; nothing to check")
            return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in out.glob("*.png"):
        p.unlink()
    size = Image.open(data_dir / views[0]["image"]).size[0]
    jobs = [(v["scene_id"], _pose6(v["c2w_extrinsics"]), np.asarray(v["c2w_intrinsics"], dtype=float),
             out / f"{v['sample_id']}__{v['view']}.render.png") for v in views]
    renderer = GoalRenderer(root, out, size=size, client_url_file=args.client_url_file, token=args.render_token)
    asyncio.run(renderer.render_many(jobs, batch=8, concurrency=8))

    print(f"{'split':6s} {'scene':14s} {'view':12s} {'mean|diff|':>10s} {'std':>6s}  result")
    failed = 0
    for v in views:
        split = v.get("split", "-")
        ref_p = data_dir / v["image"]
        ren_p = out / f"{v['sample_id']}__{v['view']}.render.png"
        if not ren_p.is_file():
            print(f"{split:6s} {v['scene_id']:14s} {v['view']:12s} {'-':>10s} {'-':>6s}  FAIL (no render returned)")
            failed += 1
            continue
        ref = np.asarray(Image.open(ref_p).convert("RGB").resize((size, size)), dtype=np.float32)
        ren = np.asarray(Image.open(ren_p).convert("RGB").resize((size, size)), dtype=np.float32)
        diff = float(np.abs(ref - ren).mean())
        std = float(ren.mean(axis=2).std())
        ok = diff <= args.max_diff and std >= args.min_std
        failed += not ok
        side = Image.new("RGB", (2 * size, size))
        side.paste(Image.fromarray(ref.astype(np.uint8)), (0, 0))
        side.paste(Image.fromarray(ren.astype(np.uint8)), (size, 0))
        side.save(out / f"{v['sample_id']}__{v['view']}.side_by_side.png")
        print(f"{split:6s} {v['scene_id']:14s} {v['view']:12s} {diff:10.1f} {std:6.1f}  {'ok' if ok else 'FAIL'}")
    print(f"{len(jobs) - failed}/{len(jobs)} views match the dataset (mean|diff| <= {args.max_diff}, std >= {args.min_std})"
          + (f", {len(skipped)} skipped (scene not downloaded)" if skipped else "")
          + f"; side-by-side images in {out}/ (dataset left, render right)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
