"""The renderer contract, and the HTTP client implementation shared by all corpora.

Every environment holds one :class:`Renderer` and calls it with OpenCV ``(K, c2w)``.
Where the pixels come from is the renderer's business: a remote render service (the
usual case: scenes are far too heavy to load per env replica), or, for ScanNet, an
in-process Open3D or Habitat-Sim backend.

:class:`RemoteRenderer` speaks the multipart protocol in ``_common/service``. A corpus
only overrides :meth:`RemoteRenderer.build_task` when its service expects something other
than the ``cam_param`` task shape (AI2-THOR wants a Unity pose plus fov).
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from view_agent.envs._common.geometry import ensure_K3x3
from view_agent.envs._common.service.async_client_routed import HRWRoutedAsyncUnifiedClient

DEFAULT_CLIENT_OPEN_TIMEOUT = float(os.getenv("RENDER_CLIENT_OPEN_TIMEOUT", "60"))
DEFAULT_CLIENT_MAX_INFLIGHT = int(os.getenv("RENDER_CLIENT_MAX_INFLIGHT", "64"))


def to_jsonable(x: Any) -> Any:
    """numpy -> plain Python, recursively, for the JSON side of the multipart request."""
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, dict):
        return {k: to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    return x


def to_pil(img: Image.Image | np.ndarray) -> Image.Image:
    return img if isinstance(img, Image.Image) else Image.fromarray(img)


class Renderer(ABC):
    """What the environments require of a renderer."""

    @abstractmethod
    def set_scene(self, scene_id: Optional[str]) -> None:
        """Bind subsequent renders to ``scene_id``."""

    @abstractmethod
    async def render_image_from_cam_param(
        self, camera_intrinsics, camera_extrinsics, width: int = 512, height: int = 512
    ) -> Image.Image:
        """Render one view from OpenCV ``K`` (3x3 or 4x4) and ``c2w`` (4x4)."""

    @abstractmethod
    async def render_tasks(self, tasks: List[Dict[str, Any]]) -> List[Image.Image]:
        """Render a batch of already-built task dicts."""

    async def close(self) -> None:
        return None


@dataclass
class RemoteRenderConfig:
    client_url: Optional[str] = None
    client_origin: Optional[str] = None
    scene_id: Optional[str] = None
    client_open_timeout: Optional[float] = DEFAULT_CLIENT_OPEN_TIMEOUT
    client_max_inflight: Optional[int] = DEFAULT_CLIENT_MAX_INFLIGHT


class RemoteRenderer(Renderer):
    """Thin async client for a render service; the object the gym envs hold.

    Client-only on purpose: a resident scene (a ScanNet mesh, a Habitat-GS gaussian cloud,
    a live AI2-THOR controller) is far too heavy to instantiate per env replica. The
    service keeps one scene per worker and routes by scene id.
    """

    def __init__(
        self,
        client_url: Optional[str] = None,
        client_origin: Optional[str] = None,
        scene_id: Optional[str] = None,
        client_open_timeout: Optional[float] = DEFAULT_CLIENT_OPEN_TIMEOUT,
        client_max_inflight: Optional[int] = DEFAULT_CLIENT_MAX_INFLIGHT,
    ):
        self.cfg = RemoteRenderConfig(
            client_url=client_url,
            client_origin=client_origin,
            scene_id=scene_id,
            client_open_timeout=client_open_timeout,
            client_max_inflight=client_max_inflight,
        )
        self._client: Optional[HRWRoutedAsyncUnifiedClient] = None

    # ------------------------------------------------------------------ lifecycle
    async def close(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            finally:
                self._client = None

    def set_scene(self, scene_id: Optional[str]) -> None:
        if scene_id != self.cfg.scene_id:
            self.cfg.scene_id = scene_id

    async def _ensure_client(self) -> HRWRoutedAsyncUnifiedClient:
        if self._client is None:
            if not self.cfg.client_url:
                raise ValueError(
                    f"{type(self).__name__} requires client_url (e.g. http://localhost:8765); "
                    "set client_url or client_url_file_path in the env config"
                )
            # A service exposed on a public port is started with UNIFIED_API_KEY; the same
            # value lives in RENDER_SERVICE_TOKEN on the client side (see .env.example).
            token = os.environ.get("RENDER_SERVICE_TOKEN") or None
            self._client = HRWRoutedAsyncUnifiedClient(base_url=self.cfg.client_url, token=token)
        return self._client

    # ------------------------------------------------------------------ task shape
    def build_task(self, K, c2w, width: int, height: int) -> Dict[str, Any]:
        """The ``cam_param`` task the ScanNet-family service expects. AI2-THOR overrides."""
        return {
            "mode": "cam_param",
            "intrinsics": to_jsonable(ensure_K3x3(np.asarray(K, dtype=np.float64))),
            "extrinsics": to_jsonable(np.asarray(c2w, dtype=np.float64)),
            "size": [int(width), int(height)],
        }

    # ------------------------------------------------------------------ rendering
    async def render_image_from_cam_param(
        self, camera_intrinsics, camera_extrinsics, width: int = 512, height: int = 512
    ) -> Image.Image:
        task = self.build_task(camera_intrinsics, camera_extrinsics, int(width), int(height))
        client = await self._ensure_client()
        meta = {"scene_id": self.cfg.scene_id, "tasks": [to_jsonable(task)]}
        _response_meta, imgs = await client.render(meta)
        if not imgs:
            # The service answers internal errors with HTTP 200 and an empty image list,
            # so an empty response here is a real failure, not an empty batch.
            raise RuntimeError(f"render returned no images for scene_id={self.cfg.scene_id!r}")
        return to_pil(imgs[0])

    async def render_tasks(self, tasks: List[Dict[str, Any]]) -> List[Image.Image]:
        client = await self._ensure_client()
        meta = {"scene_id": self.cfg.scene_id, "tasks": [to_jsonable(t) for t in tasks]}
        _, imgs = await client.render(meta)
        if len(imgs) != len(tasks):
            raise RuntimeError(
                f"render returned {len(imgs)} images for {len(tasks)} tasks "
                f"(scene_id={self.cfg.scene_id!r})"
            )
        return [to_pil(i) for i in imgs]


__all__ = [
    "DEFAULT_CLIENT_MAX_INFLIGHT",
    "DEFAULT_CLIENT_OPEN_TIMEOUT",
    "RemoteRenderConfig",
    "RemoteRenderer",
    "Renderer",
    "to_jsonable",
    "to_pil",
]
