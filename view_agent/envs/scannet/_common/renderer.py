"""ScanNet renderer: the shared HTTP client, plus an in-process Habitat-Sim backend.

Backends (``render_backend``):
    client   the render service (``view_agent.envs.scannet._common.service``); the default
             for training and evaluation;
    habitat  Habitat-Sim in this process, pinned to ``gpu_device_id``. Needs the
             ``habitat`` conda env and ``scannet_root`` to resolve the scene mesh.

ScanNet meshes are rendered with Habitat-Sim everywhere (service and in-process), so a
view rendered by an environment and a view in the released datasets come from the same
renderer.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from PIL import Image

from view_agent.envs._common.renderer import (
    DEFAULT_CLIENT_MAX_INFLIGHT,
    DEFAULT_CLIENT_OPEN_TIMEOUT,
    RemoteRenderer,
    to_pil,
)
from view_agent.envs.scannet._common.path_utils import resolve_scene_ply


class ScanNetRenderer(RemoteRenderer):
    """Lazy-initialised renderer with a consistent PIL return type across backends."""

    def __init__(
        self,
        render_backend: str = "client",
        scannet_root: Optional[str] = None,
        client_url: Optional[str] = None,
        client_origin: Optional[str] = None,
        scene_id: Optional[str] = None,
        client_open_timeout: Optional[float] = DEFAULT_CLIENT_OPEN_TIMEOUT,
        client_max_inflight: Optional[int] = DEFAULT_CLIENT_MAX_INFLIGHT,
        gpu_device_id: int = 0,
    ):
        super().__init__(
            client_url=client_url,
            client_origin=client_origin,
            scene_id=scene_id,
            client_open_timeout=client_open_timeout,
            client_max_inflight=client_max_inflight,
        )
        if render_backend not in ("habitat", "client"):
            raise ValueError(f"unknown render_backend: {render_backend!r}; expected habitat | client")
        self.render_backend = render_backend
        self.scannet_root = scannet_root
        self.gpu_device_id = int(gpu_device_id)
        self._habitat = None
        self._ply: Optional[str] = None

    # ------------------------------------------------------------------ lifecycle
    def _release_habitat(self) -> None:
        """Tear down the Habitat simulator, if cached.

        Explicit close() is required: habitat's Simulator sits in a reference cycle, so
        without it ~330 MiB stays resident until a cyclic gc happens to run.
        """
        if self._habitat is not None:
            try:
                self._habitat.close()
            except Exception:
                pass
            self._habitat = None

    async def close(self) -> None:
        self._release_habitat()
        await super().close()

    def set_scene(self, scene_id: Optional[str]) -> None:
        if scene_id != self.cfg.scene_id:
            super().set_scene(scene_id)
            self._ply = None
            # The simulator is bound to a mesh at construction, so it has to go too, or
            # it would silently keep rendering the PREVIOUS scene.
            self._release_habitat()

    # ------------------------------------------------------------------ habitat backend
    def _ensure_ply(self) -> str:
        if self._ply is None:
            if self.scannet_root is None:
                raise ValueError("scannet_root is required for in-process rendering")
            if self.cfg.scene_id is None:
                raise ValueError("scene_id is required")
            self._ply = resolve_scene_ply(self.scannet_root, self.cfg.scene_id)
        return self._ply

    def _ensure_habitat(self):
        if self._habitat is None:
            from view_agent.envs.scannet._common.render.habitat_render import HabitatRenderer

            self._habitat = HabitatRenderer(self._ensure_ply(), gpu_device_id=self.gpu_device_id)
        return self._habitat

    # ------------------------------------------------------------------ rendering
    async def render_image_from_cam_param(
        self, camera_intrinsics, camera_extrinsics, width: int = 512, height: int = 512
    ) -> Image.Image:
        if self.render_backend == "client":
            return await super().render_image_from_cam_param(camera_intrinsics, camera_extrinsics, width, height)
        img = self._ensure_habitat().render_image_from_cam_param(camera_intrinsics, camera_extrinsics, width, height)
        return to_pil(img)

    async def render_tasks(self, tasks: List[Dict[str, Any]]) -> List[Image.Image]:
        if self.render_backend == "client":
            return await super().render_tasks(tasks)
        backend = self._ensure_habitat()
        out: List[Image.Image] = []
        for t in tasks:
            w, h = t.get("size", [512, 512])
            out.append(to_pil(backend.render_image_from_cam_param(t["intrinsics"], t["extrinsics"], w, h)))
        return out


__all__ = ["ScanNetRenderer"]
