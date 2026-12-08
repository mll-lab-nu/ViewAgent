"""Image quality filters (App. C.5) and observation-size image export.

Filters, applied before a view becomes a graph node:
  - void fraction > 0.7: the camera looks out of the scan. The renderer clears to WHITE
    (``habitat_render.py``: background (1,1,1,1), matching the paper-era MeshRenderer), so a
    void pixel is a grayscale value within ``void_tolerance`` of 255 -- the same test as the
    paper implementation (``interactive_view_planning_graph_builder._image_passes_filter``);
  - pixel standard deviation < 10: near-uniform, uninformative view.

``export_observation_image`` writes the exact pixels the environment hands the model: RGB,
LANCZOS-resized to ``image_size`` only when the size differs (``ViewEnv._resize_image``).
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

ImageLike = Union[str, Path, Image.Image, np.ndarray]


@dataclass(frozen=True)
class FilterConfig:
    void_threshold: float = 0.7
    std_threshold: float = 10.0
    void_color: int = 255
    void_tolerance: int = 5
    enabled: bool = True

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "FilterConfig":
        d = dict(d or {})
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


def _gray(img: ImageLike) -> Optional[np.ndarray]:
    try:
        if isinstance(img, (str, Path)):
            with Image.open(img) as im:
                return np.asarray(im.convert("L"), dtype=np.float32)
        if isinstance(img, Image.Image):
            return np.asarray(img.convert("L"), dtype=np.float32)
        arr = np.asarray(img)
        if arr.ndim == 3:
            return np.asarray(Image.fromarray(arr.astype(np.uint8)).convert("L"), dtype=np.float32)
        return arr.astype(np.float32)
    except Exception:  # noqa: BLE001 -- an unreadable frame is a failed frame
        return None


def image_stats(img: ImageLike, cfg: FilterConfig = FilterConfig()) -> Optional[Tuple[float, float]]:
    """``(void_fraction, pixel_std)`` of the grayscale image, or None if unreadable."""
    g = _gray(img)
    if g is None or g.size == 0:
        return None
    void = float(np.mean(np.abs(g - float(cfg.void_color)) <= float(cfg.void_tolerance)))
    return void, float(np.std(g))


def passes_filter(img: ImageLike, cfg: FilterConfig = FilterConfig()) -> bool:
    if not cfg.enabled:
        return True
    st = image_stats(img, cfg)
    if st is None:
        return False
    void, std = st
    return not (void > cfg.void_threshold or std < cfg.std_threshold)


class FilterCache:
    """Memoises ``passes_filter`` per file path (a frame is shared by many observations)."""

    def __init__(self, cfg: FilterConfig):
        self.cfg = cfg
        self._cache: Dict[str, bool] = {}
        self.n_checked = 0
        self.n_rejected = 0

    def __call__(self, path: Union[str, Path]) -> bool:
        key = str(path)
        hit = self._cache.get(key)
        if hit is None:
            hit = passes_filter(key, self.cfg)
            self._cache[key] = hit
            self.n_checked += 1
            self.n_rejected += int(not hit)
        return hit


def export_observation_image(src: Union[str, Path, Image.Image], dst: Path,
                             image_size: Optional[Sequence[int]] = None) -> Path:
    """Write ``src`` to ``dst`` exactly as the environment would show it (idempotent).

    Files already at ``image_size`` are hard-linked (or copied) byte for byte; others are
    decoded, converted to RGB and LANCZOS-resized, then written as PNG.
    """
    dst = Path(dst)
    if dst.is_file():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".tmp{os.getpid()}")
    if isinstance(src, Image.Image):
        im = src.convert("RGB")
    else:
        src = Path(src)
        with Image.open(src) as raw:
            size_ok = image_size is None or raw.size == (int(image_size[0]), int(image_size[1]))
            if size_ok and raw.mode == "RGB" and src.suffix.lower() == ".png" and dst.suffix.lower() == ".png":
                try:
                    os.link(src, tmp)
                except OSError:
                    shutil.copyfile(src, tmp)
                os.replace(tmp, dst)
                return dst
            im = raw.convert("RGB")
    if image_size is not None:
        w, h = int(image_size[0]), int(image_size[1])
        if im.size != (w, h):
            im = im.resize((w, h), resample=Image.Resampling.LANCZOS)
    im.save(tmp, format="PNG")
    os.replace(tmp, dst)
    return dst


__all__ = ["FilterCache", "FilterConfig", "export_observation_image", "image_stats", "passes_filter"]
