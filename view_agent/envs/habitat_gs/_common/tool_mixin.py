"""What makes a tool environment a Habitat-GS one: body/sensor camera, GS renderer, prose.

Two deliberate differences from the other corpora:

1. The camera is Habitat's default agent, so turning is ground-parallel and forward
   motion is horizontal regardless of pitch. The same manipulator drives data generation,
   so the ground truth in the JSONL and the transitions here are the same function.
2. **No roll.** Habitat's agent has no roll axis, so rotate_ccw / rotate_cw are absent
   from the vocabulary rather than present-and-ignored.
"""
from __future__ import annotations

from typing import Any, Dict

from view_agent.envs._common.geometry import Y_UP_TO_Z_UP
from view_agent.envs._common.renderer import Renderer
from view_agent.envs.habitat_gs._common.manipulator import HabitatGSViewManipulator
from view_agent.envs.habitat_gs._common.renderer import HabitatGSRemoteRenderer


class HabitatGSToolMixin:
    """Mix in ahead of ``ToolEnv`` subclasses: ``class HabitatGSIVP(HabitatGSToolMixin, InteractiveViewPlanning)``."""

    SCENE_LABEL = "Habitat-GS"
    SUPPORTS_ROLL = False
    DEFAULT_PITCH_LIMIT_DEG = 60.0
    # The corpus scales the translation step per scene, so tolerance follows the step.
    TOL_SCALE_WITH_STEP_DEFAULT = True
    # Habitat is Y-up; poses are shown Z-up so yaw is rz and never gimbal-locked.
    WORLD_TO_POSE_FRAME = Y_UP_TO_Z_UP

    # ------------------------------------------------------------------ objects
    def _make_manipulator(self) -> HabitatGSViewManipulator:
        return HabitatGSViewManipulator(
            step_translation=self.step_translation,
            step_rotation_deg=self.step_rotation_deg,
            pitch_limit_deg=self.pitch_limit_deg,
            discrete=self.is_discrete,
            is_snap_every_step=self.is_snap_every_step,
            camera_local_movement=self.camera_local_movement,
        )

    def _make_renderer(self, env_config: Dict[str, Any]) -> Renderer:
        return HabitatGSRemoteRenderer(
            client_url=self.client_url,
            client_origin=self.client_origin,
            scene_id=env_config.get("scene_id", None),
            client_open_timeout=self.client_open_timeout,
            client_max_inflight=self.client_max_inflight,
        )

    # ------------------------------------------------------------------ prose
    def _mode_description(self) -> str:
        if self.camera_local_movement:
            return ("native Habitat viewer movement; forward/backward/strafe are yaw-only "
                    "and horizontal, while up/down follow the pitched sensor")
        return ("Habitat body movement; forward/backward/strafe are yaw-only and "
                "horizontal, while up/down use world Z")

    def _coordinate_description(self) -> str:
        return "horizontal plane is XY; world up is +Z; roll is unavailable"

    def _snap_description(self) -> str:
        return ("after a pose is initialized/set and after every rotation, controller "
                "yaw and pitch are rounded to the nearest multiples of the rotation step.")

    def _movement_descriptions(self) -> Dict[str, str]:
        vertical_up = "move along sensor-local up" if self.camera_local_movement else "move along world +Z"
        vertical_down = "move along sensor-local down" if self.camera_local_movement else "move along world -Z"
        return {
            "move_forward": "move forward along the yaw-only horizontal heading.",
            "move_backward": "move backward along the yaw-only horizontal heading.",
            "move_left": "strafe left on the horizontal XY plane.",
            "move_right": "strafe right on the horizontal XY plane.",
            "move_up": f"{vertical_up}.",
            "move_down": f"{vertical_down}.",
            "turn_left": "yaw left about world Z.",
            "turn_right": "yaw right about world Z.",
            "look_up": f"pitch up about sensor-local X (clamped to +/-{self.pitch_limit_deg} degrees).",
            "look_down": f"pitch down about sensor-local X (clamped to +/-{self.pitch_limit_deg} degrees).",
        }


__all__ = ["HabitatGSToolMixin"]
