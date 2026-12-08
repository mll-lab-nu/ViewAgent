"""Render gate for Habitat-GS corpus runs: re-render stored views through the render service the run
will use and compare them with the corpus PNGs (our gsplat corpus: expected bit-identical).

    python -m view_agent.envs.habitat_gs._common.render_check --jsonl <corpus>/interactive_view_planning_train.jsonl \
        (--client-url URL | --client-url-file client_url.txt) [--n 6] [--max-mad 0.0]

Picks ``--n`` rows spread over the file (seeded), renders each row's initial and target views with the
env's own client (OpenCV K + c2w from ``image_detail``) and exits 1 if any view differs by more than
``--max-mad`` mean absolute grey levels, or if the service fails. A wrong pose reads tens of levels; a
different rasterizer mode (classic vs antialiased) ~6-10.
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

from view_agent.envs.habitat_gs._common.renderer import HabitatGSRemoteRenderer


async def check(jsonl: Path, url: str, n: int, max_mad: float, seed: int = 0) -> dict:
    rows = [json.loads(l) for l in open(jsonl, encoding="utf-8") if l.strip()]
    root = jsonl.parent
    pick = random.Random(seed).sample(range(len(rows)), min(n, len(rows)))
    results, worst = [], 0.0
    for i in sorted(pick):
        r = rows[i]
        rend = HabitatGSRemoteRenderer(client_url=url, scene_id=r["scene_id"])
        try:
            for key in ("init_view", "target_view"):
                det = r["image_detail"][key]
                img = await rend.render_image_from_cam_param(det["c2w_intrinsics"], det["c2w_extrinsics"], 256, 256)
                got = np.asarray(img.convert("RGB"), dtype=np.int16)
                ref = np.asarray(Image.open(root / det["path"]).convert("RGB"), dtype=np.int16)
                diff = np.abs(got - ref)
                mad = float(diff.mean())
                worst = max(worst, mad)
                n_px = int((diff.max(axis=-1) > 0).sum())
                results.append({"row": i, "scene": r["scene_id"], "view": key, "mad": round(mad, 4),
                                "max_abs": int(diff.max()), "diff_px": n_px, "ok": mad <= max_mad})
                print(f"{'ok ' if mad <= max_mad else 'BAD'} row {i:5d} {r['scene_id']:24s} {key:12s} mad {mad:.4f}"
                      f" max_abs {int(diff.max())} differing_px {n_px}/{diff.shape[0] * diff.shape[1]}", flush=True)
        finally:
            await rend.close()
    return {"jsonl": str(jsonl), "views": len(results), "max_mad": worst, "ok": all(x["ok"] for x in results),
            "results": results}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jsonl", required=True, type=Path)
    ap.add_argument("--client-url", default="")
    ap.add_argument("--client-url-file", default="")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--max-mad", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    url = a.client_url or (Path(a.client_url_file).read_text().strip() if a.client_url_file else "")
    if not url:
        ap.error("need --client-url or --client-url-file")
    try:
        res = asyncio.run(check(a.jsonl, url, a.n, a.max_mad, a.seed))
    except Exception as exc:  # noqa: BLE001
        print(f"render check failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({k: v for k, v in res.items() if k != "results"}))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
