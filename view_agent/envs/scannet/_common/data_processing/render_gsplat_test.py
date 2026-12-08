"""Re-render a ScanNet task split with gsplat (the paper's Table 3 GS block).

    conda_envs/viewagent-gs/bin/python -m \
      view_agent.envs.scannet._common.data_processing.render_gsplat_test \
      --src data/viewagent15k_scannet \
      --out data/viewagent15k_scannet_gsplat \
      --gs_root data/scannet_3dgs_mcmc --split test

Same task instances, same cameras, same JSONL rows: only the first-person pixels change, from
the Habitat mesh render to a 3DGS reconstruction of the same scene (SceneSplat-7K, HF
`GaussianWorld/scannet_mcmc_3dgs`). That isolates rendering fidelity from everything else.

The top-down reference is copied from the source: it is a map, not a view under test, and
keeping it identical keeps the comparison to the rendered views. Needs the `viewagent-gs`
env (torch + gsplat); one scene is loaded at a time.

``--camera_model habitat`` draws the camera the Habitat mesh renderer draws for the row's K (see
``gsplat_render.py``) and ``--background 1,1,1`` the mesh's white empty space; the 256-pixel corpus
of this repository is re-rendered with both and ``--size 256``.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image

TASKS = ("path_to_view", "view_to_path", "interactive_view_planning")


def _views_by_scene(src: Path, split: str) -> Tuple[Dict[str, Dict[str, Tuple[list, list]]], Dict[str, str]]:
    """scene -> {relative image path: (c2w, K)} for every non-top-down view, plus top-downs."""
    by_scene: Dict[str, Dict[str, Tuple[list, list]]] = defaultdict(dict)
    top_down: Dict[str, str] = {}
    for task in TASKS:
        path = src / f"{task}_{split}.jsonl"
        if not path.exists():
            continue
        for line in open(path, encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            for name, view in row["image_detail"].items():
                rel = view["path"]
                if name == "top_down_view":
                    top_down[row["scene_id"]] = rel
                    continue
                if view.get("c2w_extrinsics") is not None:
                    by_scene[row["scene_id"]][rel] = (view["c2w_extrinsics"], view["c2w_intrinsics"])
    return by_scene, top_down


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gs_root", type=Path, default=Path("data/scannet_3dgs_mcmc"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--camera_model", default="pinhole", choices=("pinhole", "habitat"))
    ap.add_argument("--background", default="", help="r,g,b in [0, 1] behind the gaussians (default black)")
    args = ap.parse_args()
    background = tuple(float(c) for c in args.background.split(",")) if args.background else None

    from view_agent.envs.scannet._common.path_utils import resolve_scene_gs_ply
    from view_agent.envs.scannet._common.render.gsplat_render import GaussianSplatRenderer

    by_scene, top_down = _views_by_scene(args.src, args.split)
    args.out.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        p = args.src / f"{task}_{args.split}.jsonl"
        if p.exists():
            shutil.copyfile(p, args.out / p.name)
    for scene, rel in sorted(top_down.items()):
        dst = (args.out / rel).resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile((args.src / rel).resolve(), dst)

    total = sum(len(v) for v in by_scene.values())
    done = 0
    for scene, views in sorted(by_scene.items()):
        t0 = time.time()
        renderer = GaussianSplatRenderer(resolve_scene_gs_ply(str(args.gs_root), scene),
                                         camera_model=args.camera_model, background=background)
        try:
            for rel, (c2w, K) in sorted(views.items()):
                img = renderer.render_image_from_cam_param(np.asarray(K), np.asarray(c2w), args.size, args.size)
                dst = args.out / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(img).save(dst)
                done += 1
        finally:
            renderer.close()
        print(f"{scene}: {len(views)} views, {renderer.num_gaussians:,} gaussians, "
              f"{time.time() - t0:.1f}s  [{done}/{total}]", flush=True)
    print(f"wrote {done} renders to {args.out}")


if __name__ == "__main__":
    main()
