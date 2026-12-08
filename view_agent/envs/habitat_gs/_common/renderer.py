"""Habitat-GS render client.

Sends OpenCV ``(K, c2w)`` straight through: the service's ``habitat_gs`` backend takes
exactly that, so there is no pose conversion in the middle and nothing to get wrong.
Client-only on purpose: a resident scene is a loaded gaussian cloud (~350 MB per
``.gs.ply``), far too heavy to instantiate per env replica.
"""
from __future__ import annotations

from typing import Any, Dict

from view_agent.envs._common.renderer import RemoteRenderer


class HabitatGSRemoteRenderer(RemoteRenderer):
    @classmethod
    def build_task_static(cls, K, c2w, width: int, height: int) -> Dict[str, Any]:
        """The ``cam_param`` task shape, callable without an instance (data generators)."""
        return RemoteRenderer.build_task(cls.__new__(cls), K, c2w, width, height)


__all__ = ["HabitatGSRemoteRenderer"]
