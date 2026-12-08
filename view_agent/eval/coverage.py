"""Point-cloud coverage of IVP trajectories on ScanNet (paper App. D.1, Fig. 12).

    python -m view_agent.eval.coverage --out exps/analysis/26-09-15 \
        --scannet_root data/viewagent_scannet/scans --workers 24

For every IVP episode and turn t (turn 0 is the initial camera):

- scene coverage ratio      |U_{k<=t} V_k| / |V_scene|
- target intersection ratio |U_{k<=t} V_k  n  V_target| / |V_target|

where V_k is the set of mesh vertices visible from the camera at turn k and V_target the set
visible from the target camera. Visibility is depth-buffered: vertices are projected with the
test row's intrinsics at a reduced resolution, a z-buffer keeps the nearest depth per pixel
(each vertex splatted over a 2x2 footprint to close gaps between vertices), and a vertex counts
as visible when it lies inside the frustum and within 3% (+2 cm) of that depth. Meshes are
voxel-downsampled to 4 cm first. This is an approximation of rendered-mesh visibility, the same
for every model, so curves are comparable across models.

Turns reached by fewer than 1% of episodes are dropped, as in the paper.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from view_agent.envs._common.geometry import c2w_se3_to_extrinsic
from view_agent.eval import analysis as A

RES = 160            # render resolution for the z-buffer (dataset renders are 512)
VOXEL = 0.04
DEPTH_TOL_REL, DEPTH_TOL_ABS = 0.03, 0.02


def load_vertices(scannet_root: Path, scene: str) -> np.ndarray:
    from plyfile import PlyData
    d = scannet_root / scene
    ply = d / f"{scene}_vh_clean.ply"
    if not ply.exists():
        ply = d / f"{scene}_vh_clean_2.ply"
    v = PlyData.read(str(ply))["vertex"]
    pts = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    keys = np.floor(pts / VOXEL).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return pts[np.sort(first)]


def visible(pts: np.ndarray, c2w: np.ndarray, K: np.ndarray, size: int = 512) -> np.ndarray:
    """Indices of vertices visible from an OpenCV c2w camera with 3x3 intrinsics K at ``size`` px."""
    w2c = np.linalg.inv(c2w)
    cam = pts @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2]
    front = z > 0.05
    s = RES / float(size)
    u = (K[0, 0] * cam[:, 0] / np.where(front, z, 1) + K[0, 2]) * s
    v = (K[1, 1] * cam[:, 1] / np.where(front, z, 1) + K[1, 2]) * s
    inside = front & (u >= 0) & (u < RES) & (v >= 0) & (v < RES)
    idx = np.nonzero(inside)[0]
    if idx.size == 0:
        return idx
    ui, vi, zi = u[idx].astype(np.int64), v[idx].astype(np.int64), z[idx]
    zbuf = np.full(RES * RES, np.inf)
    for du in (0, 1):
        for dv in (0, 1):
            uu, vv = np.clip(ui + du, 0, RES - 1), np.clip(vi + dv, 0, RES - 1)
            np.minimum.at(zbuf, vv * RES + uu, zi)
    keep = zi <= zbuf[vi * RES + ui] * (1 + DEPTH_TOL_REL) + DEPTH_TOL_ABS
    return idx[keep]


def _scene_job(job: Tuple[str, str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    scannet_root, scene, episodes = job
    pts = load_vertices(Path(scannet_root), scene)
    total = len(pts)
    cache: Dict[Tuple[float, ...], np.ndarray] = {}

    def vis(c2w: np.ndarray, K: np.ndarray) -> np.ndarray:
        key = tuple(np.round(c2w[:3, :4].ravel(), 3))
        if key not in cache:
            cache[key] = visible(pts, c2w, K)
        return cache[key]

    out = []
    for ep in episodes:
        K = np.asarray(ep["K"], dtype=np.float64)[:3, :3]
        v_target = vis(np.asarray(ep["target"]), K)
        seen = np.zeros(total, dtype=bool)
        tgt = np.zeros(total, dtype=bool)
        tgt[v_target] = True
        n_t = max(int(tgt.sum()), 1)
        scene_cov, target_int = [], []
        for p in ep["poses"]:
            seen[vis(c2w_se3_to_extrinsic(np.asarray(p, dtype=np.float64), degrees=True), K)] = True
            scene_cov.append(float(seen.sum()) / total)
            target_int.append(float((seen & tgt).sum()) / n_t)
        out.append({"model": ep["model"], "idx": ep["idx"], "success": ep["success"],
                    "scene_coverage": scene_cov, "target_intersection": target_int})
    return {"scene": scene, "vertices": total, "episodes": out}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--scannet_root", type=Path, default=Path("data/viewagent_scannet/scans"))
    ap.add_argument("--out", type=Path, default=Path("exps/analysis/latest"))
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    root = args.root.resolve()
    rows, by_sample = A.load_rows(root, "scannet")
    per_scene: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for name in A.API_MODELS:
        for ep in A.load_episodes(root / "exps/eval" / A.MODELS[name], "scannet", "ivp"):
            row = by_sample[rows["ivp"][ep["idx"]]["sample_id"]]
            per_scene[row["scene_id"]].append({
                "model": name, "idx": ep["idx"], "success": ep["success"], "poses": ep["poses"],
                "target": row["image_detail"]["target_view"]["c2w_extrinsics"],
                "K": row["image_detail"]["init_view"]["c2w_intrinsics"]})
    jobs = [(str(args.scannet_root.resolve()), s, eps) for s, eps in sorted(per_scene.items())]
    results = []
    with mp.get_context("spawn").Pool(processes=min(args.workers, len(jobs))) as pool:
        for i, r in enumerate(pool.imap_unordered(_scene_job, jobs), 1):
            results.append(r)
            print(f"[{i}/{len(jobs)}] {r['scene']}: {r['vertices']} vertices, {len(r['episodes'])} episodes", flush=True)

    curves: Dict[str, Any] = {}
    for name in A.API_MODELS:
        eps = [e for r in results for e in r["episodes"] if e["model"] == name]
        n = len(eps)
        agg = {}
        for key in ("scene_coverage", "target_intersection"):
            by_t: Dict[int, List[float]] = defaultdict(list)
            for e in eps:
                for t, val in enumerate(e[key]):
                    by_t[t].append(val)
            agg[key] = {t: {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)}
                        for t, v in sorted(by_t.items()) if len(v) >= max(1, 0.01 * n)}
        curves[name] = {"episodes": n, **agg}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "coverage_scannet.json").write_text(json.dumps({"curves": curves, "res": RES, "voxel_m": VOXEL}, indent=1))
    fig_coverage(curves, args.out / "fig_coverage_scannet.png")
    print(f"wrote {args.out}/coverage_scannet.json and fig_coverage_scannet.png")


def fig_coverage(curves: Dict[str, Any], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=A.SURFACE)
    for ax, key, title in [(axes[0], "scene_coverage", "Scene coverage ratio"),
                           (axes[1], "target_intersection", "Target intersection ratio")]:
        A._style(ax)
        for mi, name in enumerate(A.API_MODELS):
            c = curves.get(name, {}).get(key) or {}
            ts = sorted(int(t) for t in c)
            if not ts:
                continue
            m = np.array([c[t]["mean"] for t in ts])
            s = np.array([c[t]["std"] for t in ts])
            # ratios live in [0, 1]; a mean +/- std band must not suggest otherwise
            ax.fill_between(ts, np.clip(m - s, 0, 1), np.clip(m + s, 0, 1), color=A.SERIES[mi], alpha=0.10, linewidth=0)
            ax.plot(ts, m, color=A.SERIES[mi], lw=2, marker=A.MARKERS[mi], ms=5, markeredgecolor=A.SURFACE, label=name)
        ax.set_title(f"ScanNet IVP: {title}", fontsize=9, color=A.INK, loc="left")
        ax.set_xlabel("Turn (0 = initial view)", fontsize=8, color=A.INK2)
        ax.set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, dpi=160, facecolor=A.SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    main()
