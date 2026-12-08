"""What makes a tool environment an AI2-THOR one: Unity Y-up camera, HTTP renderer, prose."""
from __future__ import annotations

from typing import Any, Dict

from view_agent.envs._common.geometry import Y_UP_TO_Z_UP
from view_agent.envs._common.renderer import Renderer
from view_agent.envs.ai2thor._common.manipulator import ViewManipulator
from view_agent.envs.ai2thor._common.renderer import Ai2ThorRemoteRenderer


class Ai2ThorToolMixin:
    """Mix in ahead of ``ToolEnv`` subclasses: ``class Ai2ThorIVP(Ai2ThorToolMixin, InteractiveViewPlanning)``."""

    SCENE_LABEL = "AI2-THOR"
    SUPPORTS_ROLL = True
    DEFAULT_PITCH_LIMIT_DEG = 89.0
    # Unity is Y-up; poses are shown Z-up so yaw is rz and never gimbal-locked.
    WORLD_TO_POSE_FRAME = Y_UP_TO_Z_UP

    # ------------------------------------------------------------------ objects
    def _make_manipulator(self) -> ViewManipulator:
        return ViewManipulator(
            init_pose=None,
            step_translation=self.step_translation,
            step_rotation_deg=self.step_rotation_deg,
            pitch_limit_deg=self.pitch_limit_deg,
            roll_enabled=self.allow_rotate,
            is_discrete=self.is_discrete,
            is_snap_every_step=self.is_snap_every_step,
            camera_local_movement=self.camera_local_movement,
        )

    def _make_renderer(self, env_config: Dict[str, Any]) -> Renderer:
        return Ai2ThorRemoteRenderer(
            client_url=self.client_url,
            client_origin=self.client_origin,
            scene_id=env_config.get("scene_id", None),
            client_open_timeout=self.client_open_timeout,
            client_max_inflight=self.client_max_inflight,
        )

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
        return ("after a pose is initialized/set and after every rotation, controller "
                "yaw, pitch, and roll are rounded to the nearest multiples of the "
                "rotation step.")

    def _movement_descriptions(self) -> Dict[str, str]:
        if self.camera_local_movement:
            forward = "move along camera-local forward"
            backward = "move along camera-local backward"
            right = "move along camera-local right"
            left = "move along camera-local left"
            up = "move along camera-local up"
            down = "move along camera-local down"
        else:
            forward = "move forward along the yaw-only horizontal heading"
            backward = "move backward along the yaw-only horizontal heading"
            right = "strafe right on the horizontal XY plane"
            left = "strafe left on the horizontal XY plane"
            up = "move along world +Z"
            down = "move along world -Z"
        return {
            "move_forward": f"{forward}.",
            "move_backward": f"{backward}.",
            "move_right": f"{right}.",
            "move_left": f"{left}.",
            "move_up": f"{up}.",
            "move_down": f"{down}.",
            "turn_left": "yaw left about world Z.",
            "turn_right": "yaw right about world Z.",
            "look_up": "pitch up about camera-local X.",
            "look_down": "pitch down about camera-local X.",
            "rotate_ccw": "roll counter-clockwise about the camera view axis.",
            "rotate_cw": "roll clockwise about the camera view axis.",
        }


class Ai2ThorZupToolMixin:
    """AI2-THOR in the right-handed Z-up world (``zup``): ScanNet's camera, AI2-THOR's renderer.

    Rows store OpenCV c2w in that world (``meta.world_up_axis`` "Z"), so the ScanNet camera
    controller, snapping, pose readout and success test apply unchanged -- the default action space
    means exactly what it means on ScanNet. Mix in ahead of the task class, like the other corpora.
    """

    SCENE_LABEL = "AI2-THOR"
    SUPPORTS_ROLL = True
    DEFAULT_PITCH_LIMIT_DEG = 89.0
    WORLD_TO_POSE_FRAME = None
    #: K of a stored view when a row carries none: the fov-90 pinhole the corpus renders with.
    DEFAULT_FOV_DEG = 90.0

    def _make_manipulator(self):
        from view_agent.envs.scannet._common.manipulator import ViewManipulator as ZupManipulator

        return ZupManipulator(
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
        from view_agent.envs.ai2thor._common.renderer import Ai2ThorZupRenderer

        return Ai2ThorZupRenderer(
            client_url=self.client_url,
            client_origin=self.client_origin,
            scene_id=env_config.get("scene_id", None),
            client_open_timeout=self.client_open_timeout,
            client_max_inflight=self.client_max_inflight,
        )

    def _default_intrinsics(self):
        from view_agent.envs._common.geometry import ensure_K4x4
        from view_agent.envs.ai2thor._common.zup import intrinsics_for_fov

        w, _ = self._default_intrinsics_size()
        return ensure_K4x4(intrinsics_for_fov(int(w), float(self.config.get("render_fov", self.DEFAULT_FOV_DEG))))

    def _default_intrinsics_size(self):
        size = self.config.get("render_size") or [256, 256]
        return int(size[0]), int(size[1])

    def _apply_sample_meta(self, item: Dict[str, Any]) -> None:
        up = (item.get("meta") or {}).get("world_up_axis")
        if up is not None and str(up).upper() != "Z":
            raise ValueError(f"row {item.get('sample_id')} is in a {up}-up world; this env expects the Z-up "
                             "AI2-THOR corpus (examples/build_data_ai2thor). Use Ai2ThorIVP for the older Y-up rows.")
        super()._apply_sample_meta(item)

    # prose: ScanNet's (same world, same camera)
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
        from view_agent.envs.scannet._common.tool_mixin import ScanNetToolMixin

        return ScanNetToolMixin._movement_descriptions(self)


__all__ = ["Ai2ThorToolMixin", "Ai2ThorZupToolMixin"]
