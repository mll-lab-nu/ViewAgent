"""Re-render a corpus's stored views so they match what the render service produces.

Rows inherited from an earlier release carry images produced by a different
renderer than the one serving evaluations today. Nothing errors: the pictures are
valid and show the right room, but not from quite the right place, so IVP asks the
agent to reach a view the environment cannot reproduce, while P2V and V2P -- which
only ever compare stored images with each other -- look entirely normal.

Every image the dataset stores carries the pose and intrinsics it was taken from,
so each one can simply be rendered again through the service and written back. The
originals are kept beside the corpus (``<corpus>.stale_views``) rather than
overwritten in place.

    python -m view_agent.eval.rerender_stored_views --corpus scannet --dry_run
    python -m view_agent.eval.rerender_stored_views --corpus scannet

Afterwards ``view_agent.envs._common.service.check_services`` should report a
correlation of ~1.0 for the corpus.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import zip_longest
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
from PIL import Image

from view_agent.envs._common.service.multipart import decode_multipart
from view_agent.eval.build_corpus import CORPUS_DIR, TASK_STEM

URL_FILE = {"scannet": "client_url.txt", "ai2thor": "client_url_ai2thor.txt",
            "habitat_gs": "client_url_habitat_gs.txt"}


def runtime_intrinsics(corpus: str, row_K):
    """The K the environment will actually render with, which is what a stored view
    has to match.

    Environments run with ``fix_intrinsics`` on, so they ignore a row's own
    intrinsics and use one constant per corpus. Re-rendering a stored view from the
    row's K instead leaves the two disagreeing by about a degree of field of view --
    close enough to look right, far enough to cost ~0.03 of correlation.
    """
    from view_agent.envs._common.geometry import ensure_K4x4, intrinsics_from_fov

    if corpus == "scannet":
        from view_agent.envs.scannet._common.pose_utils import default_intrinsics

        return default_intrinsics()
    return ensure_K4x4(intrinsics_from_fov(512, 512, 90.0))
#: Below this a stored view disagrees with the service enough to be worth replacing.
STALE_BELOW = 0.99
#: These images are stored, not streamed, so compress them properly.
PNG_LEVEL = int(os.getenv("RERENDER_PNG_LEVEL", "6"))


def render(url: str, token: str, scene: str, K, T, size: Tuple[int, int],
           attempts: int = 3) -> Optional[Image.Image]:
    """One frame from the service, or None.

    The body is parsed with the project's own multipart decoder rather than by
    splitting on the boundary bytes: PNG data contains those bytes often enough
    that a hand-rolled split truncates images, which surfaces much later as
    "image file is truncated" and kills the whole shard.
    """
    meta = {"scene_id": scene,
            "tasks": [{"mode": "cam_param", "intrinsics": K, "extrinsics": T,
                       "size": [size[0], size[1]]}]}
    last: Optional[Exception] = None
    for _ in range(attempts):
        try:
            r = requests.post(f"{url}/render?token={token}",
                              files={"meta": (None, json.dumps(meta))}, timeout=300)
            r.raise_for_status()
            _, images = decode_multipart(r.headers.get("content-type", ""), r.content)
            if images:
                return images[0].convert("RGB")
            return None
        except Exception as exc:                            # noqa: BLE001
            last = exc
            time.sleep(1.0)
    raise RuntimeError(f"render failed after {attempts} attempts: {type(last).__name__}: {last}")


def correlation(a: Image.Image, b: Image.Image) -> Optional[float]:
    x = np.asarray(a.convert("L"), dtype=np.float64).ravel()
    y = np.asarray(b.convert("L"), dtype=np.float64).ravel()
    if x.shape != y.shape or x.std() < 1e-6 or y.std() < 1e-6:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def collect_views(corpus_dir: Path, splits=("train", "eval", "test")) -> Dict[str, Tuple[str, list, list]]:
    """stored image path -> (scene, intrinsics, extrinsics), over the given splits."""
    views: Dict[str, Tuple[str, list, list]] = {}
    for split in splits:
        for stem in TASK_STEM.values():
            f = corpus_dir / f"{stem}_{split}.jsonl"
            if not f.exists():
                continue
            for line in f.open():
                row = json.loads(line)
                for name, detail in (row.get("image_detail") or {}).items():
                    if not isinstance(detail, dict):
                        continue
                    path, K, T = detail.get("path"), detail.get("c2w_intrinsics"), detail.get("c2w_extrinsics")
                    # a top-down view is an overhead camera the service does not serve
                    if path and K and T and name != "top_down_view":
                        views.setdefault(path, (row["scene_id"], K, T))
    return views


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True, choices=sorted(CORPUS_DIR))
    ap.add_argument("--root", default=".")
    ap.add_argument("--workers", type=int, default=96,
                    help="concurrent requests per process; the service pool is the real ceiling")
    ap.add_argument("--procs", type=int, default=4,
                    help="processes to split the work over; PNG encode/decode is not free")
    ap.add_argument("--shard", type=int, default=0,
                    help="which slice of the work this process takes (0 <= shard < procs)")
    ap.add_argument("--splits", nargs="*", default=["train", "eval", "test"],
                    help="test alone is enough to unblock an evaluation")
    ap.add_argument("--backend", default="",
                    help="render against this instance directly instead of the balancer; "
                         "generation wants one scene pinned to one worker, while the "
                         "balancer spreads a scene over every replica and each reloads it")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--check", type=int, default=0,
                    help="only inspect this many views and report how many are stale")
    args = ap.parse_args()

    root = Path(args.root)
    corpus_dir = root / "data" / CORPUS_DIR[args.corpus]
    url = args.backend or (root / URL_FILE[args.corpus]).read_text().strip()
    token = os.environ.get("RENDER_SERVICE_TOKEN", "")
    stash = corpus_dir.with_name(corpus_dir.name + ".stale_views")

    views = collect_views(corpus_dir, tuple(args.splits))
    # Shard by SCENE, not by position. A worker holds one scene, and loading a scene
    # costs seconds, so interleaving scenes makes every request evict the last one --
    # measured at 78 s per render, with the GPU idle. Giving each process a disjoint
    # set of scenes, worked through together, loads each scene once.
    by_scene: Dict[str, List] = {}
    for it in views.items():
        by_scene.setdefault(it[1][0], []).append(it)
    scenes = sorted(by_scene)
    mine = scenes[args.shard::args.procs] if args.procs > 1 else scenes
    items = [it for sc in mine for it in by_scene[sc]]
    if args.check:
        items = items[: args.check]
    print(f"{args.corpus}: {len(views)} stored views"
          + (f", inspecting {len(items)}" if args.check else ""))

    stale: List[str] = []
    lock_written = 0

    K_runtime = None   # filled on first use; the corpus constant, not the row's K

    def handle(item) -> Optional[str]:
        nonlocal lock_written, K_runtime
        rel, (scene, K, T) = item
        if K_runtime is None:
            K_runtime = runtime_intrinsics(args.corpus, K).tolist()
        K = K_runtime
        dst = corpus_dir / rel
        if not dst.is_file():
            return None
        stored = Image.open(dst).convert("RGB")
        try:
            fresh = render(url, token, scene, K, T, stored.size)
        except Exception as exc:                            # noqa: BLE001
            return f"{rel}: {type(exc).__name__}: {str(exc)[:120]}"
        if fresh is None:
            return f"{rel}: service returned no image"
        c = correlation(fresh, stored)
        if c is not None and c >= STALE_BELOW:
            return None
        if args.dry_run or args.check:
            return f"{rel}: correlation {c if c is None else round(c, 3)}"
        keep = stash / rel
        keep.parent.mkdir(parents=True, exist_ok=True)
        if not keep.exists():
            shutil.copyfile(dst, keep)
        # Write beside the target and rename: a process killed mid-save otherwise
        # leaves a half-written PNG that no longer decodes, and the next run dies
        # reading it rather than repairing it.
        # Include the shard and pid: two shards touching one scene would otherwise
        # write the same temp file and rename each other's, which surfaces as a
        # FileNotFoundError on rename rather than as corruption.
        tmp = dst.with_suffix(f"{dst.suffix}.{args.shard}.{os.getpid()}.partial")
        # Pillow infers the format from the suffix, which ".partial" is not, so say it.
        fresh.save(tmp, format="PNG", compress_level=PNG_LEVEL)
        os.replace(tmp, dst)
        lock_written += 1
        return None

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for msg in pool.map(handle, items):
            if msg:
                stale.append(msg)

    if args.dry_run or args.check:
        print(f"  {len(stale)}/{len(items)} views disagree with the service"
              f" (correlation below {STALE_BELOW})")
        for m in stale[:5]:
            print(f"    {m}")
    else:
        print(f"  rewrote {lock_written} views; originals kept in {stash}")
        if stale:
            print(f"  {len(stale)} could not be rendered:")
            for m in stale[:5]:
                print(f"    {m}")


if __name__ == "__main__":
    main()
