"""Deduplicated cache of rendered current views, keyed by (scene, camera pose).

The RL rollout environments render every current view through the render service anyway;
with ``frame_cache`` set in the env config each view is also
written once to ``<cache>/<scene_id>/<pose key>.png`` at the observation size, so the
trajectory pools built from the rollout dumps (``pool_from_rl``) can point at these files and
nothing has to be re-rendered afterwards. Poses live on a discrete lattice, so about half of
all turns share a frame with another turn (epoch-1 pool: 23,657 unique views of 47,626 turns).
The key is shared with ``pool_from_rl``, which recovers the same poses by replaying the parsed
actions; a frame it cannot find is rendered on demand (``render_pool``).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Sequence

ENV_VAR = "VIEWAGENT_FRAME_CACHE"


def frame_key(pose6: Sequence[float]) -> str:
    """``p<tx>_<ty>_<tz>_r<rx>_<ry>_<rz>``: metres to 3 decimals, degrees to 1, wrapped to (-180, 180]."""
    p = [float(x) for x in pose6]
    rot = []
    for a in p[3:]:
        a = ((a + 180.0) % 360.0) - 180.0
        if a <= -180.0 + 1e-6:
            a = 180.0
        rot.append(a)
    t = "_".join(f"{x:.3f}" for x in p[:3])
    r = "_".join(f"{x:.1f}" for x in rot)
    return f"p{t}_r{r}".replace("-0.000", "0.000").replace("-0.0_", "0.0_").replace("_-0.0", "_0.0")


def frame_path(cache: Path | str, scene_id: str, pose6: Sequence[float]) -> Path:
    return Path(cache) / str(scene_id) / f"{frame_key(pose6)}.png"


def cache_dir(config: Optional[dict] = None) -> Optional[Path]:
    """The cache directory from the env config (``frame_cache``); None = off."""
    val = (config or {}).get("frame_cache") if config else None
    return Path(val) if val else None


_budget: dict = {}   # cache dir -> {"base": bytes on disk at first use, "written": bytes this process wrote, "saves": n, "full": bool}


def _dir_bytes(cache: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(cache):
        for f in files:
            try:
                total += os.stat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def cache_max_bytes(config: Optional[dict] = None, default_gb: float = 20.0) -> int:
    """Size cap of the cache (``frame_cache_max_gb`` in the env config; default 20 GB)."""
    val = (config or {}).get("frame_cache_max_gb") if config else None
    return int(float(default_gb if val is None else val) * 1e9)


def save_frame(cache: Path, scene_id: str, pose6: Sequence[float], image, size: Optional[Sequence[int]] = None,
               max_bytes: Optional[int] = None) -> Optional[Path]:
    """Write ``image`` (PIL) at ``size`` if the frame is not cached yet and the cache is under its
    size cap (re-measured every 500 saves); never raises."""
    try:
        path = frame_path(cache, scene_id, pose6)
        if path.is_file():
            return path
        if max_bytes is not None:
            b = _budget.setdefault(str(cache), {"base": _dir_bytes(cache) if cache.is_dir() else 0, "written": 0, "saves": 0, "full": False})
            if b["full"]:
                return None
            if b["saves"] and b["saves"] % 500 == 0:
                b["base"], b["written"] = _dir_bytes(cache), 0
            if b["base"] + b["written"] >= max_bytes:
                b["full"] = True
                return None
        if size is not None:
            w, h = int(size[0]), int(size[1])
            if image.size != (w, h):
                from PIL import Image
                image = image.resize((w, h), resample=Image.Resampling.LANCZOS)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".png.tmp")
        image.save(tmp, format="PNG")
        os.replace(tmp, path)          # atomic: many env workers write concurrently
        if max_bytes is not None:
            b = _budget[str(cache)]
            b["written"] += path.stat().st_size
            b["saves"] += 1
        return path
    except Exception:  # noqa: BLE001 -- the cache must never break a rollout
        return None


__all__ = ["ENV_VAR", "frame_key", "frame_path", "cache_dir", "cache_max_bytes", "save_frame"]
