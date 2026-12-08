"""Render the frames a pool (or a dataset) refers to that are not on disk yet.

Pools from verl rollout dumps (``pool_from_rl``) point every turn's current view at the frame
cache the environments filled during the rollout (``frame_cache.frame_path``); whatever is
missing there -- a run without the cache, or a pose the replay rounded differently -- is
rendered here through the render service, concurrently across scenes. Target / top-down
views are dataset files and never rendered.

    # everything a pool refers to (RL pool without a cache: ~24k unique views of 48k turns)
    python -m view_agent.train.graphrl.sft_gen._common.render_pool --pool exps/rl/<run>/pool.jsonl \
        --jsonl data/viewagent15k_scannet/interactive_view_planning_train.jsonl
    # only what one SFT dataset uses (build_sft_data.sh does this after selecting the demos)
    python -m view_agent.train.graphrl.sft_gen._common.render_pool --images exps/sft/<name>_k1024/images.txt \
        --pool exps/rl/<run>/pool.jsonl --jsonl ...
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from view_agent.train.graphrl.sft_gen._common.pool import read_pool, set_path_remap
from view_agent.train.graphrl.sft_gen._common.render import GoalRenderer


def missing_jobs(pool: Path | List[Path], rows: List[dict], root: Path, only: set[str] | None = None) -> List[Tuple[str, List[float], np.ndarray, Path]]:
    """(scene, pose, K, path) for every current view of the pool(s) that is not on disk (optionally only ``only``)."""
    jobs: Dict[Path, Tuple[str, List[float], np.ndarray, Path]] = {}
    pools = pool if isinstance(pool, list) else [pool]
    for ep in (e for p in pools for e in read_pool(p)):
        K = None
        for t in ep.turns:
            if not t.image_current:
                continue
            path = Path(t.image_current)
            if not path.is_absolute():
                path = root / path
            if only is not None and t.image_current not in only and str(path) not in only:
                continue
            if path.is_file() or path in jobs:
                continue
            if K is None:
                K = np.asarray(rows[ep.jsonl_idx]["image_detail"]["init_view"]["c2w_intrinsics"])
            jobs[path] = (ep.scene_id, list(t.pose_before), K, path)
    return list(jobs.values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, nargs="+", help="pool(s) whose turns carry the frame paths and poses")
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--images", default=None, help="restrict to the paths listed in this file (one per line)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--concurrency", type=int, default=16, help="render requests in flight (the service spreads scenes over its GPUs)")
    ap.add_argument("--out", default=None, help="compat: also write a copy of the pool here (paths are already in the pool)")
    ap.add_argument("--root", default=".", help="repo root")
    ap.add_argument("--client-url-file", default=None, help="render service URL file (default <root>/client_url.txt)")
    ap.add_argument("--render-token", default=None, help="render service shared secret, if the service was started with one")
    ap.add_argument("--path-remap", default="")
    args = ap.parse_args()
    set_path_remap(args.path_remap)
    root = Path(args.root).resolve()
    rows = [json.loads(l) for l in open(args.jsonl, encoding="utf-8")]
    only = None
    if args.images:
        only = {l.strip() for l in open(args.images, encoding="utf-8") if l.strip()}
    jobs = missing_jobs([Path(p) for p in args.pool], rows, root, only)
    print(f"{len(jobs)} frames to render" + (f" of {len(only)} images listed" if only is not None else ""))
    if jobs:
        renderer = GoalRenderer(root, root / "exps" / "rl" / "frames", client_url_file=args.client_url_file, token=args.render_token)
        asyncio.run(renderer.render_many(jobs, batch=args.batch, concurrency=args.concurrency))
    still = sum(1 for j in jobs if not j[3].is_file())
    print(f"done, missing {still}")
    if args.out and len(args.pool) == 1:
        import shutil
        shutil.copyfile(args.pool[0], args.out)
        print(f"{args.out}: copy of {args.pool}")


if __name__ == "__main__":
    main()
