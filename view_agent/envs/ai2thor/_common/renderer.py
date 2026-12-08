"""AI2-THOR render client.

Accepts the same OpenCV ``(K, c2w, w, h)`` interface as every other renderer here and
converts to the Unity pose + fov the AI2-THOR service expects. Client-only: AI2-THOR
needs a live Controller per scene, far too heavy to spin up per env instance.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from view_agent.envs._common.renderer import RemoteRenderer
from view_agent.envs.ai2thor._common.pose_utils import build_render_task


class Ai2ThorRemoteRenderer(RemoteRenderer):
    def build_task(self, K, c2w, width: int, height: int) -> Dict[str, Any]:
        """``{pose, width, height, fov}`` for ``AI2ThorRenderHandler``."""
        return build_render_task(
            np.asarray(c2w, dtype=np.float64),
            np.asarray(K, dtype=np.float64),
            width=int(width),
            height=int(height),
        )


class Ai2ThorZupRenderer(RemoteRenderer):
    """Client for cameras in the right-handed Z-up world (``zup``): OpenCV ``(K, c2w)`` -> Unity pose + fov."""

    def build_task(self, K, c2w, width: int, height: int) -> Dict[str, Any]:
        from view_agent.envs.ai2thor._common.zup import build_render_task as build_zup_task

        return build_zup_task(np.asarray(c2w, dtype=np.float64), np.asarray(K, dtype=np.float64)[:3, :3],
                              int(width), int(height))


__all__ = ["Ai2ThorRemoteRenderer", "Ai2ThorZupRenderer"]
