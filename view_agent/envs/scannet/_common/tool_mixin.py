"""What makes a tool environment a ScanNet one: Z-up OpenCV camera, mesh renderer, prose."""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from view_agent.envs._common.renderer import Renderer
from view_agent.envs.scannet._common.manipulator import ViewManipulator
from view_agent.envs.scannet._common.pose_utils import default_intrinsics
from view_agent.envs.scannet._common.renderer import ScanNetRenderer


class ScanNetToolMixin:
    """Mix in ahead of ``ToolEnv`` subclasses: ``class ScanNetIVP(ScanNetToolMixin, InteractiveViewPlanning)``."""

    SCENE_LABEL = "ScanNet"
    SUPPORTS_ROLL = True
    DEFAULT_PITCH_LIMIT_DEG = 89.0

    # ------------------------------------------------------------------ objects
    def _make_manipulator(self) -> ViewManipulator:
        return ViewManipulator(
            step_translation=self.step_translation,
            step_rotation_deg=self.step_rotation_deg,
            world_up_axis="Z",
            is_discrete=self.is_discrete,
            is_snap_every_step=self.is_snap_every_step,
            image_y_down=self.image_y_down,
            camera_local_movement=self.camera_local_movement,
            pitch_limit_deg=self.pitch_limit_deg if getattr(self, "clamp_pitch", False) else None,
        )

    def _make_renderer(self, env_config: Dict[str, Any]) -> Renderer:
        return ScanNetRenderer(
            render_backend=env_config.get("render_backend", "client"),
            scannet_root=env_config.get("scannet_root", None),
            client_url=self.client_url,
            client_origin=self.client_origin,
            scene_id=env_config.get("scene_id", None),
            client_open_timeout=self.client_open_timeout,
            client_max_inflight=self.client_max_inflight,
        )

    def _default_intrinsics(self) -> np.ndarray:
        return default_intrinsics()

    def _default_intrinsics_size(self):
        return (512, 512)   # default_intrinsics() is a 512x512 calibration

    # ------------------------------------------------------------------ prose
    def _mode_description(self) -> str:
        if self.camera_local_movement:
            return ("full camera-local translation; after looking up/down, forward can "
                    "have both horizontal and vertical components")
        return ("ground-aligned body movement; camera tilt changes the view but does "
                "not tilt translation directions")

    def _coordinate_description(self) -> str:
        return "horizontal plane is XY; world up is +Z"

    def _snap_description(self) -> str:
        return ("after a pose is initialized/set and after every rotation, the c2w "
                "Euler XYZ angles are rounded to the nearest multiples of the "
                "rotation step.")

    def _movement_descriptions(self) -> Dict[str, str]:
        if self.camera_local_movement:
            forward = "move along camera-local forward"
            backward = "move along camera-local backward"
            right = "move along camera-local right"
            left = "move along camera-local left"
            up = "move along camera-local screen-up"
            down = "move along camera-local screen-down"
            turn_left = "yaw left about camera-local Y."
            turn_right = "yaw right about camera-local Y."
        else:
            forward = "move forward along the horizontal heading"
            backward = "move backward along the horizontal heading"
            right = "strafe right on the horizontal plane"
            left = "strafe left on the horizontal plane"
            up = "move along world +Z"
            down = "move along world -Z"
            turn_left = "yaw left about world Z."
            turn_right = "yaw right about world Z."
        return {
            "move_forward": f"{forward}.",
            "move_backward": f"{backward}.",
            "move_right": f"{right}.",
            "move_left": f"{left}.",
            "move_up": f"{up}.",
            "move_down": f"{down}.",
            "turn_left": turn_left,
            "turn_right": turn_right,
            "look_up": "pitch up about camera-local X.",
            "look_down": "pitch down about camera-local X.",
            "rotate_ccw": "roll counter-clockwise about the camera view axis.",
            "rotate_cw": "roll clockwise about the camera view axis.",
        }


__all__ = ["ScanNetToolMixin"]
