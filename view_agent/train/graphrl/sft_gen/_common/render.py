"""Rendering through the ScanNet render service for pools and demonstrations."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

from view_agent.train.graphrl.sft_gen._common.nav import to_c2w


class GoalRenderer:
    """Render goal views at lattice poses through the render service (batched per call)."""

    def __init__(self, root: Path, out_dir: Path, size: int = 256, client_url_file: Path | str | None = None,
                 token: str | None = None):
        """``client_url_file`` (default ``<root>/client_url.txt``) holds the balancer URL the render
        service wrote; ``token`` is the service's shared secret, passed explicitly by the caller."""
        self.out_dir = out_dir
        self.size = size
        self.base_url = Path(client_url_file or root / "client_url.txt").read_text().strip()
        self.token = token or None
        self._client = None

    async def _ensure(self):
        if self._client is None:
            from view_agent.envs._common.service.async_client_routed import HRWRoutedAsyncUnifiedClient
            self._client = HRWRoutedAsyncUnifiedClient(base_url=self.base_url, token=self.token)
        return self._client

    async def render_many(self, jobs: List[tuple[str, List[float], np.ndarray, Path]], batch: int = 16,
                          concurrency: int = 16) -> None:
        """jobs: (scene_id, pose6, K3x3, out_path). Skips paths that already exist.

        Batches of one scene go out together; up to ``concurrency`` batches are in flight at
        once (different scenes land on different render workers / GPUs), instead of one batch
        at a time -- the serial version took 42 min for the 47k frames of an RL epoch.
        """
        import asyncio
        client = await self._ensure()
        by_scene: Dict[str, list] = {}
        for scene, pose, K, path in jobs:
            if not path.is_file():
                by_scene.setdefault(scene, []).append((pose, K, path))
        sem = asyncio.Semaphore(max(1, concurrency))

        async def one(scene: str, chunk: list) -> None:
            tasks = [{"mode": "cam_param", "intrinsics": np.asarray(K, dtype=float)[:3, :3].tolist(),
                      "extrinsics": to_c2w(pose).tolist(), "size": [self.size, self.size]}
                     for pose, K, _ in chunk]
            async with sem:
                _meta, imgs = await client.render({"scene_id": scene, "tasks": tasks})
            if len(imgs) != len(chunk):
                raise RuntimeError(f"render returned {len(imgs)} images for {len(chunk)} tasks in {scene}")
            for (_, _, path), img in zip(chunk, imgs):
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".png.tmp")
                (img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img))).save(tmp, format="PNG")
                os.replace(tmp, path)

        # round-robin over scenes so concurrent batches hit different workers
        per_scene = {scene: [items[i:i + batch] for i in range(0, len(items), batch)] for scene, items in by_scene.items()}
        pending = []
        while per_scene:
            for scene in list(per_scene):
                pending.append((scene, per_scene[scene].pop(0)))
                if not per_scene[scene]:
                    del per_scene[scene]
        await asyncio.gather(*(one(scene, chunk) for scene, chunk in pending))
        # Each render_many runs under its own asyncio.run; the client's sessions belong to
        # that loop, so a fresh client is built next time.
        self._client = None


__all__ = ["GoalRenderer"]
