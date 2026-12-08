"""Check an AI2-THOR render service against a stored Z-up AI2-THOR corpus (before spending GPU time).

    python -m view_agent.envs.ai2thor._common.render_check --jsonl <corpus>/interactive_view_planning_train.jsonl \
        --client-url-file client_url.txt [--n 6] [--max-diff 8] [--min-std 8]

Draws ``--n`` rows from distinct scenes, re-renders their stored initial and target views through the
service with the env's own renderer (``Ai2ThorZupRenderer``: c2w + K -> Unity pose + fov), and compares
them with the PNGs: a view fails when the mean |render - stored| (0-255) exceeds ``--max-diff`` or the
render's grey std is below ``--min-std`` (blank frame). Correct renders measure ~0.01; a wrong scene or a
wrong pose measures tens. Each request's round-trip latency (as this client sees it) is printed, with a summary
of a second, warm pass. Exit code 1 when any view fails. ``RENDER_TLS_NO_VERIFY=1`` for a self-signed
service, ``RENDER_SERVICE_TOKEN`` for one started with a key.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


async def _check(args) -> int:
    from view_agent.envs.ai2thor._common.renderer import Ai2ThorZupRenderer

    url = args.client_url or Path(args.client_url_file).read_text().strip()
    jsonl = Path(args.jsonl)
    rows = [json.loads(line) for line in open(jsonl, encoding="utf-8") if line.strip()]
    by_scene = {}
    for r in rows:
        by_scene.setdefault(r["scene_id"], r)
    rng = random.Random(args.seed)
    picked = rng.sample(sorted(by_scene), min(args.n, len(by_scene)))
    renderer = Ai2ThorZupRenderer(client_url=url)
    bad = 0
    lat_ms = []
    try:
        for scene in picked:
            row = by_scene[scene]
            renderer.set_scene(scene)
            for name in ("init_view", "target_view"):
                view = row["image_detail"][name]
                K = np.asarray(view["c2w_intrinsics"], dtype=np.float64)
                c2w = np.asarray(view["c2w_extrinsics"], dtype=np.float64)
                ref = np.asarray(Image.open(jsonl.parent / view["path"]).convert("RGB"))
                t0 = time.perf_counter()
                img = await renderer.render_image_from_cam_param(K, c2w, ref.shape[1], ref.shape[0])
                lat_ms.append(1000.0 * (time.perf_counter() - t0))
                got = np.asarray(img.convert("RGB"))
                diff = float(np.abs(got.astype(np.int16) - ref.astype(np.int16)).mean())
                std = float(np.asarray(img.convert("L"), dtype=np.float32).std())
                ok = diff <= args.max_diff and std >= args.min_std
                bad += not ok
                print(json.dumps({"scene": scene, "view": name, "mean_abs_diff": round(diff, 4), "grey_std": round(std, 2),
                                  "latency_ms": round(lat_ms[-1], 1), "ok": ok}), flush=True)
        # a second pass over the same views: the steady-state round trip (connection open, scenes resident)
        warm = []
        for scene in picked:
            renderer.set_scene(scene)
            for name in ("init_view", "target_view"):
                view = by_scene[scene]["image_detail"][name]
                t0 = time.perf_counter()
                await renderer.render_image_from_cam_param(np.asarray(view["c2w_intrinsics"], dtype=np.float64),
                                                           np.asarray(view["c2w_extrinsics"], dtype=np.float64), 256, 256)
                warm.append(1000.0 * (time.perf_counter() - t0))
    finally:
        await renderer.close()
    if lat_ms:
        print(json.dumps({"latency_ms_first_pass": {"median": round(float(np.median(lat_ms)), 1), "max": round(max(lat_ms), 1)},
                          "latency_ms_warm_pass": {"median": round(float(np.median(warm)), 1), "max": round(max(warm), 1),
                                                   "min": round(min(warm), 1)}}), flush=True)
    print(f"render check: {2 * len(picked) - bad}/{2 * len(picked)} views ok ({url})", flush=True)
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jsonl", required=True, help="an IVP jsonl of a Z-up AI2-THOR corpus (image paths relative to its directory)")
    ap.add_argument("--client-url", default=None)
    ap.add_argument("--client-url-file", default="client_url.txt")
    ap.add_argument("--n", type=int, default=6, help="rows (one per scene) to check")
    ap.add_argument("--max-diff", type=float, default=8.0)
    ap.add_argument("--min-std", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=0)
    return asyncio.run(_check(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
