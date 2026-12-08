"""An environment that can render: reads the render-service settings and owns a renderer.

Replaces the three near-identical ``Gym*RenderEnv`` classes. The only corpus-specific
part, which renderer to build, is the :meth:`RenderEnv._make_renderer` hook.

Env config keys read here::

    client_url            url of the render service (';'-separate several)
    client_url_file_path  (alt) file whose first line holds that url
    client_origin         optional origin header (rare)
    scene_id              current scene id (usually set later, per episode)
    client_open_timeout   float
    client_max_inflight   int
    render_size           (w, h) used when a render call omits the size; default (512, 512)
"""
from __future__ import annotations

from abc import abstractmethod
from typing import Any, Dict, List, Optional, Tuple

from view_agent.envs._common.base import ViewEnv
from view_agent.envs._common.renderer import (
    DEFAULT_CLIENT_MAX_INFLIGHT,
    DEFAULT_CLIENT_OPEN_TIMEOUT,
    Renderer,
)


def read_client_url(env_config: Dict[str, Any]) -> Optional[str]:
    """``client_url`` wins; otherwise the first non-empty line of ``client_url_file_path``."""
    client_url = env_config.get("client_url", None)
    path = env_config.get("client_url_file_path", None)
    if client_url is None and path is not None:
        with open(path, "r") as f:
            # One line, ';'-separated for several servers -- reading the whole file keeps
            # a trailing newline inside the last URL and makes it invalid.
            client_url = f.read().strip()
    return client_url


class RenderEnv(ViewEnv):
    """Base for environments that render views on demand."""

    def __init__(self, env_config: Dict[str, Any]):
        super().__init__(env_config)
        self.render_size: Tuple[int, int] = tuple(env_config.get("render_size", (512, 512)))  # type: ignore[assignment]
        self.client_url: Optional[str] = read_client_url(env_config)
        self.client_origin: Optional[str] = env_config.get("client_origin", None)
        self.client_open_timeout: float = float(
            env_config.get("client_open_timeout", DEFAULT_CLIENT_OPEN_TIMEOUT)
        )
        self.client_max_inflight: int = int(
            env_config.get("client_max_inflight", DEFAULT_CLIENT_MAX_INFLIGHT)
        )
        self.renderer: Renderer = self._make_renderer(env_config)

    # ------------------------------------------------------------------ corpus hook
    @abstractmethod
    def _make_renderer(self, env_config: Dict[str, Any]) -> Renderer:
        """Build this corpus's renderer. ``self.client_url`` etc. are already resolved."""

    # ------------------------------------------------------------------ rendering
    async def render_image_from_cam_param(self, camera_intrinsics, camera_extrinsics, width=None, height=None):
        if width is None:
            width = self.render_size[0]
        if height is None:
            height = self.render_size[1]
        return await self.renderer.render_image_from_cam_param(
            camera_intrinsics, camera_extrinsics, int(width), int(height)
        )

    async def render_tasks(self, tasks: List[Dict[str, Any]]):
        return await self.renderer.render_tasks(tasks)

    async def close(self) -> None:
        try:
            await self.renderer.close()
        except Exception:
            pass


__all__ = ["RenderEnv", "read_client_url"]
