"""ScanNet-specific camera constants. Generic pose math lives in ``_common.geometry``."""
from __future__ import annotations

import numpy as np


def default_intrinsics() -> np.ndarray:
    """Default 4x4 intrinsics for 512x512 renders, a typical ScanNet calibration."""
    fx = 462.073
    fy = 617.312
    cx = 255.326
    cy = 259.135
    return np.array(
        [[fx, 0.0, cx, 0.0], [0.0, fy, cy, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def fallback_K() -> np.ndarray:
    fx = fy = 300.0
    cx = cy = 150.0
    return np.array(
        [[fx, 0.0, cx, 0.0], [0.0, fy, cy, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


__all__ = ["default_intrinsics", "fallback_K"]
