"""Camera-control action vocabulary over a rendered scene.

One class replaces ``GymScannetToolEnv`` / ``GymAi2thorToolEnv`` / ``GymHabitatGSToolEnv``,
which differed only in the manipulator they built and in the wording of their action
descriptions. Both are now hooks a corpus mixin fills in:

- :meth:`ToolEnv._make_manipulator` -- the :class:`ViewManipulator` for this world;
- :meth:`ToolEnv._movement_descriptions`, :meth:`ToolEnv._mode_description`,
  :meth:`ToolEnv._coordinate_description`, :meth:`ToolEnv._snap_description` -- the
  prose that tells the model how *this* coordinate system behaves.

Class attributes tune the vocabulary: ``SUPPORTS_ROLL`` (Habitat's agent has no roll
axis, so rotate_ccw / rotate_cw are absent from its vocabulary rather than
present-and-ignored) and ``DEFAULT_PITCH_LIMIT_DEG``.

Supported actions (arguments are inside parentheses):
    move_forward / move_backward / move_right / move_left / move_up / move_down
    turn_left / turn_right / look_up / look_down / rotate_ccw / rotate_cw
    query_pose(view_name)        6-DoF pose of a named view in DEGREES; camera unchanged
    select_view(view_name)       reset the camera to the named view and render
    get_view(tx,ty,tz,rx,ry,rz)  set the camera c2w pose (Euler XYZ, DEGREES) and render
    submit(tx,ty,tz,rx,ry,rz)    terminal: the pose estimate

All angles the model inputs or sees are in DEGREES.
"""
from __future__ import annotations

from abc import abstractmethod
from functools import cached_property
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from view_agent.envs._common.geometry import c2w_extrinsic_to_se3, c2w_se3_to_extrinsic
from view_agent.envs._common.manipulator import KEYMAP, ViewManipulator
from view_agent.envs._common.parse import FormatRegistry, ParsedAction, parse_actions
from view_agent.envs._common.prompts import build_action_space_instruction
from view_agent.envs._common.render_env import RenderEnv

_NAV_ACTIONS: Tuple[str, ...] = (
    "move_forward", "move_backward", "move_right", "move_left",
    "move_up", "move_down",
    "turn_left", "turn_right", "look_up", "look_down",
)
_ROLL_ACTIONS: Tuple[str, ...] = ("rotate_ccw", "rotate_cw")
#: Continuous mode reads the magnitude of a translation in meters and of a rotation in
#: degrees, so it has to know which is which.
_TRANSLATION_ACTIONS: Tuple[str, ...] = (
    "move_forward", "move_backward", "move_right", "move_left", "move_up", "move_down",
)
_TOOL_ACTIONS: Tuple[str, ...] = ("query_pose", "select_view", "get_view", "submit")
# Spellings from before 2026-09 that still parse.
_ACTION_ALIASES: Dict[str, str] = {"answer": "submit", "submit_pose": "submit"}

# Descriptions of the actions that mean the same thing in every world.
_TOOL_DESCRIPTIONS: Dict[str, str] = {
    "query_pose": "return the 6-DoF pose of a named view in DEGREES; does NOT change the camera.",
    "select_view": "reset the camera to the named view and render an image.",
    "get_view": "directly set the camera pose (c2w, Euler XYZ in DEGREES) and render an image.",
    # The spelled-out signature and the positional-only sentence are load-bearing: with a
    # vaguer description Qwen2.5-VL emitted submit(tx=..., ty=...) with keyword arguments,
    # the parser rejected every one of them, and IVP scored 0/288.
    "submit": "submit tx, ty, tz in meters and rx, ry, rz in degrees. "
              "All arguments must be positional plain numbers. "
              "This action is terminal and no further actions can be taken.",
}


class ToolEnv(RenderEnv):
    """Tool-enabled environment: parses actions, drives the camera, renders."""

    #: Whether this world has a roll axis. False removes rotate_* from the vocabulary.
    SUPPORTS_ROLL: bool = True
    #: Default pitch clamp handed to the manipulator (only worlds with a clamp read it).
    DEFAULT_PITCH_LIMIT_DEG: float = 89.0
    #: World frame -> the frame every 6-DoF pose is shown and submitted in (None: the world
    #: frame itself). Y-up corpora use ``geometry.Y_UP_TO_Z_UP``. Renderers, manipulators
    #: and dataset rows stay in the world frame; only the model-facing numbers change.
    WORLD_TO_POSE_FRAME: Optional[np.ndarray] = None

    def __init__(self, env_config: Dict[str, Any]):
        super().__init__(env_config)
        self.step_translation = float(env_config.get("step_translation", 0.5))
        self.step_rotation_deg = float(env_config.get("step_rotation_deg", 30.0))
        self.is_discrete = bool(env_config.get("is_discrete", True))
        self.is_snap_every_step = bool(env_config.get("is_snap_every_step", True))
        self.image_y_down = bool(env_config.get("image_y_down", True))
        self.pitch_limit_deg = float(env_config.get("pitch_limit_deg", self.DEFAULT_PITCH_LIMIT_DEG))
        # ScanNet's Euler-angle camera has no pitch clamp of its own; clamp_pitch makes
        # look_up / look_down stop at +/-pitch_limit_deg (the data generator's limit). The
        # AI2-THOR and Habitat-GS controllers always clamp and ignore this switch.
        self.clamp_pitch = bool(env_config.get("clamp_pitch", False))
        self.action_only_mode = bool(env_config.get("action_only_mode", False))
        self.allow_rotate = bool(env_config.get("allow_rotate", True)) and self.SUPPORTS_ROLL
        # camera_local_movement: true runs the legacy camera-local corpora; default: the default action space
        self.camera_local_movement = bool(env_config.get("camera_local_movement", False))
        # Continuous action space: every navigation action carries its own magnitude,
        # move_forward(1.3) rather than a fixed 0.5 m step. The manipulator primitives
        # already take a magnitude; this only changes what the model is allowed to say.
        self.continuous_actions = bool(env_config.get("continuous_actions", False))
        self.max_translation_m = float(env_config.get("max_translation_m", 3.0))
        self.max_rotation_deg = float(env_config.get("max_rotation_deg", 90.0))
        # Rotations are whole degrees: 1 degree is already 30x finer than the discrete
        # 30 degree step, and it keeps the action space legible (no turn_left(3.25)).
        self.integer_rotation_deg = bool(env_config.get("integer_rotation_deg", True))
        self.view_engine: ViewManipulator = self._make_manipulator()

    # ------------------------------------------------------------------ corpus hooks
    @abstractmethod
    def _make_manipulator(self) -> ViewManipulator:
        """Build the camera controller from ``self.step_translation`` and friends."""

    @abstractmethod
    def _movement_descriptions(self) -> Dict[str, str]:
        """Per-action prose for move_* / turn_* / look_* (and rotate_* when supported)."""

    @abstractmethod
    def _mode_description(self) -> str:
        """One clause on how translation relates to camera tilt in this world."""

    @abstractmethod
    def _coordinate_description(self) -> str:
        """One clause naming the horizontal plane, world up, and roll availability."""

    @abstractmethod
    def _snap_description(self) -> str:
        """What exactly is rounded to the rotation-step grid when snapping is on."""

    @abstractmethod
    def _get_view_dict(self) -> Dict[str, Any]:
        """Named views available to query_pose / select_view (filled by the task)."""

    # ------------------------------------------------------------------ pose frame
    def _pose6_of(self, c2w: np.ndarray) -> np.ndarray:
        """World c2w -> the model-facing ``[tx, ty, tz, rx, ry, rz]`` (Euler XYZ, degrees)."""
        c2w = np.asarray(c2w, dtype=np.float64)
        if self.WORLD_TO_POSE_FRAME is not None:
            c2w = self.WORLD_TO_POSE_FRAME @ c2w
        return c2w_extrinsic_to_se3(c2w, degrees=True)

    def _c2w_of(self, pose6) -> np.ndarray:
        """Inverse of :meth:`_pose6_of`: a model-facing pose back to a world c2w."""
        c2w = c2w_se3_to_extrinsic(np.asarray(pose6, dtype=np.float64), degrees=True)
        if self.WORLD_TO_POSE_FRAME is not None:
            c2w = np.linalg.inv(self.WORLD_TO_POSE_FRAME) @ c2w
        return c2w

    def current_pose6(self) -> np.ndarray:
        """The active camera's pose in the model-facing frame."""
        return self._pose6_of(self.view_engine.get_pose(mode="c2w"))

    # ------------------------------------------------------------------ vocabulary
    @staticmethod
    def _fmt_step(x: float) -> str:
        # Per-scene Habitat steps can be awkward floats. The corpus stores them at
        # two-decimal precision, so quote that same value in the prompt.
        return str(round(float(x), 2))

    @cached_property
    def _tool_instruction(self) -> str:
        actions = self._action_only_allowed if self.action_only_mode else self._action_full
        return build_action_space_instruction(
            is_discrete=self.is_discrete,
            continuous_actions=self.continuous_actions,
            integer_rotation_deg=self.integer_rotation_deg,
            max_translation_m=self.max_translation_m,
            max_rotation_deg=self.max_rotation_deg,
            snap_rotations=self.is_discrete and self.is_snap_every_step,
            step_translation=self._fmt_step(self.step_translation),
            step_rotation_deg=self._fmt_step(self.step_rotation_deg),
            mode_description=self._mode_description(),
            coordinate_description=self._coordinate_description(),
            snap_description=self._snap_description(),
            actions=actions,
            action_descriptions=self.action_description,
            action_only_mode=self.action_only_mode,
            motion_wildcards=(
                "move_*, turn_*, look_*, or rotate_* action"
                if self._roll_enabled
                else "move_*, turn_*, or look_* action"
            ),
        )

    @cached_property
    def _keymap(self) -> Dict[str, str]:
        names = _NAV_ACTIONS + (_ROLL_ACTIONS if self.SUPPORTS_ROLL else ())
        return {name: KEYMAP[name] for name in names}

    @property
    def _roll_enabled(self) -> bool:
        """Roll is offered only when the world has the axis AND the config allows it."""
        return bool(getattr(self, "allow_rotate", False)) and self.SUPPORTS_ROLL

    @property
    def _action_only_allowed(self) -> Tuple[str, ...]:
        actions = _NAV_ACTIONS
        if self._roll_enabled:
            actions += _ROLL_ACTIONS
        return actions + ("submit",)

    @property
    def _action_full(self) -> Tuple[str, ...]:
        actions = _NAV_ACTIONS
        if self._roll_enabled:
            actions += _ROLL_ACTIONS
        return actions + _TOOL_ACTIONS

    @cached_property
    def action_description(self) -> Dict[str, str]:
        return {**self._movement_descriptions(), **_TOOL_DESCRIPTIONS}

    @cached_property
    def _view_dict(self) -> Dict[str, Any]:
        return self._get_view_dict()

    def _invalidate_prompt_cache(self) -> None:
        """Drop cached prompt pieces after a runtime step-size change."""
        for attr in ("_tool_instruction", "action_description"):
            self.__dict__.pop(attr, None)

    # ------------------------------------------------------------------ parse / execute
    def _parse_action_str(self, action_str: str, format: str = "answer") -> Tuple[bool, List[ParsedAction]]:
        """Returns ``(ok, actions)`` from the response's ``<answer>`` section.

        ``format`` is a registered response format name (``answer`` for evaluation,
        ``free_think`` for training). ``ok`` is False when no answer section was
        found or its action list is malformed; whether the surrounding scaffolding was
        right is ``format_correct`` in the parsed sections and is scored separately.
        """
        ft = FormatRegistry.parse(format, action_str)
        if not ft["ok"]:
            return False, []
        actions_ok, parsed_actions = parse_actions(ft["answer"])
        if not actions_ok:
            return False, []
        return True, [ParsedAction(_ACTION_ALIASES.get(a.name, a.name), a.arg) for a in parsed_actions]

    def _parse_magnitude(self, action: ParsedAction) -> Tuple[Optional[float], Optional[str]]:
        """``(magnitude, note)`` for a continuous navigation action.

        A None magnitude means the action is rejected and ``note`` says why. A note
        alongside a magnitude is a clamp the model should see: out-of-range values are
        clamped rather than refused, so one bad number costs accuracy, not the turn.
        """
        is_translation = action.name in _TRANSLATION_ACTIONS
        unit = "meters" if is_translation else "degrees"
        example = f"{action.name}(1.3)" if is_translation else f"{action.name}(45)"
        if action.arg is None or action.arg == "":
            return None, (f"{action.name} needs a magnitude in {unit} in this action space, "
                          f"e.g. {example}")
        try:
            value = float(action.arg)
        except ValueError:
            return None, (f"{action.name} takes one plain number in {unit}, got {action.arg!r}; "
                          f"e.g. {example}")
        if not np.isfinite(value):
            return None, f"{action.name} magnitude must be a finite number, got {action.arg!r}"
        if value < 0:
            return None, (f"{action.name} magnitude must be positive; to go the other way use "
                          f"the opposite action")

        notes = []
        if not is_translation and self.integer_rotation_deg:
            rounded = float(round(value))
            if rounded != value:
                notes.append(f"rounded from {value:g} to {rounded:g}")
            value = rounded
        limit = self.max_translation_m if is_translation else self.max_rotation_deg
        if value > limit:
            notes.append(f"clamped from {value:g} to the {limit:g} {unit} limit")
            value = limit
        if value <= 0:
            # A zero-magnitude action would burn one of the turn's action slots on a no-op,
            # and whole-degree rotations turn anything under half a degree into one.
            wanted = ("greater than 0 meters" if is_translation else
                      "at least 1 degree" if self.integer_rotation_deg else
                      "greater than 0 degrees")
            return None, f"{action.name} magnitude must be {wanted}, got {action.arg!r}"
        return value, ("; ".join(f"{action.name} magnitude " + n for n in notes) or None)

    def _execute_action(self, action: ParsedAction) -> Dict[str, Any]:
        """Returns ``{"success", "is_answer", "result", "need_render"}``."""
        if self.action_only_mode and action.name not in self._action_only_allowed:
            return {"success": False, "is_answer": False,
                    "result": f"action not allowed in action_only_mode: {action.name}",
                    "need_render": False}

        if not self._roll_enabled and action.name in _ROLL_ACTIONS:
            return {"success": False, "is_answer": False,
                    "result": f"action disabled by allow_rotate=false: {action.name}",
                    "need_render": False}

        if action.name in self._keymap:
            magnitude, note = None, None
            if self.continuous_actions:
                magnitude, note = self._parse_magnitude(action)
                if magnitude is None:
                    return {"success": False, "is_answer": False, "result": note, "need_render": False}
            elif action.arg:
                return {"success": False, "is_answer": False,
                        "result": f"{action.name} takes no argument in this action space; "
                                  f"every step is a fixed {self._fmt_step(self.step_translation)} m / "
                                  f"{self._fmt_step(self.step_rotation_deg)} deg",
                        "need_render": False}
            try:
                self.view_engine.step(self._keymap[action.name], magnitude)
                return {"success": True, "is_answer": False, "result": note, "need_render": True}
            except Exception as e:
                return {"success": False, "is_answer": False, "result": str(e), "need_render": False}

        match action.name:
            case "query_pose":
                view = self._view_dict.get(action.arg)
                if not view:
                    return {"success": False, "is_answer": False,
                            "result": f"view not found: {action.arg}", "need_render": False}
                return {"success": True, "is_answer": False,
                        "result": view.get("c2w_se3_deg"), "need_render": False}

            case "select_view":
                view = self._view_dict.get(action.arg)
                if not view:
                    return {"success": False, "is_answer": False,
                            "result": f"view not found: {action.arg}", "need_render": False}
                try:
                    self.view_engine.reset(view.get("c2w_extrinsic"))
                    return {"success": True, "is_answer": False, "result": None, "need_render": True}
                except Exception as e:
                    return {"success": False, "is_answer": False, "result": str(e), "need_render": False}

            case "get_view":
                try:
                    self.view_engine.reset(self._c2w_of(action.arg))
                    return {"success": True, "is_answer": False, "result": None, "need_render": True}
                except Exception as e:
                    return {"success": False, "is_answer": False, "result": str(e), "need_render": False}

            case "submit":
                return {"success": True, "is_answer": True, "result": action.arg, "need_render": False}

            case _:
                return {"success": False, "is_answer": False,
                        "result": f"unknown action: {action.name}", "need_render": False}


__all__ = ["ToolEnv"]
