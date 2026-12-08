#!/usr/bin/env python3
"""Habitat-GS render service entry point.

The Habitat-GS backend is a backend of the ScanNet-family render service, not a second
service: it reuses that service's worker pool, GPU pinning, TLS and multipart protocol.
All this entry point adds is the two things that differ, the scene root and the backend
name. Run it from the ``habitat-gs`` conda env (habitat-sim 0.3.3 and habitat-gs cannot
share an interpreter).

Usage::

    python -m view_agent.envs.habitat_gs._common.service.service \
        --gs_root=data/gs_scenes --max_workers=110 --gpu_ids=0,1,2,3 --port=8812
"""
from __future__ import annotations

import os
from typing import Sequence

from view_agent.envs.scannet._common.service.service import run as _run_scannet_service


def run(
    gs_root: str | None = None,
    max_workers: int = 24,
    gpu_ids: Sequence[int] | str | None = None,
    forced_render_size: Sequence[int] | int | str | None = None,
    host: str = "0.0.0.0",
    ssl_keyfile: str | None = None,
    ssl_certfile: str | None = None,
    port: int = 8812,
    log_level: str = "info",
    render_timeout: float = 120.0,
) -> None:
    """Start the render service with the ``habitat_gs`` backend.

    Args:
        gs_root: Root of the gs_scenes corpus (``train/``, ``val/``). Defaults to
            ``$HABITAT_GS_ROOT`` or ``$VIEWAGENT_ROOT/data/gs_scenes``.
        max_workers: Worker processes; each caches one scene. The corpus has 129 scenes and
            the pool is sticky by scene, so more than ~17 workers per GPU buys nothing.
        gpu_ids: GPUs to spread workers over (comma-separated string or list).
    """
    if gs_root is None:
        gs_root = os.environ.get("HABITAT_GS_ROOT") or os.path.join(
            os.environ.get("VIEWAGENT_ROOT", "."), "data", "gs_scenes"
        )
    _run_scannet_service(
        scannet_root=gs_root,
        backend="habitat_gs",
        max_workers=max_workers,
        gpu_ids=gpu_ids,
        forced_render_size=forced_render_size,
        host=host,
        ssl_keyfile=ssl_keyfile,
        ssl_certfile=ssl_certfile,
        port=port,
        log_level=log_level,
        render_timeout=render_timeout,
    )


if __name__ == "__main__":
    import fire

    fire.Fire(run)
