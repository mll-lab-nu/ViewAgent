"""Interactive View Planning (IVP), structured protocol (``<Corpus>IVPStructured``).

The default IVP envs speak the ViewAgent interface instead (``ivp_paper.py``, ``concat``
harness); this protocol is the one the GRAIL training recipe and the continuous-action
variants use. Every observation is self-contained for the current turn:

    TARGET VIEW (pose hidden)
    TOP-DOWN REFERENCE + its camera pose
    EPISODE SETTINGS (constant), TRAJECTORY HISTORY (earlier views + poses + actions,
    filled in by the harness), CURRENT VIEW + its exact camera pose
    LAST ACTION RESULT / EPISODE STATE

What the model remembers across turns is the harness's business: it is paired with
``IVPHistoryHarness`` (``view_agent/harness``), which re-sends a fresh ``[system, user]``
pair each turn with the previous views and actions appended to the user message.

A turn is either a ``|``-separated navigation batch or exactly one
``submit(tx,ty,tz,rx,ry,rz)`` action; navigation and submission cannot be mixed. The
episode always starts at ``init_view`` with the named action-only vocabulary.

Corpus mixins supply the camera, the renderer and the prose (see ``tool_env.py``).
"""
from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Dict, Tuple

from PIL import Image

from view_agent.envs._common.geometry import fmt_pose6_deg, parse_get_view_arg_deg
from view_agent.envs._common.ivp_layout import HISTORY_HEADER, NO_HISTORY, current_block
from view_agent.envs._common.parse import FormatRegistry, ParsedAction, get_format_instruction, parse_actions
from view_agent.envs._common.proxy_tool_env import ProxyToolEnv


@dataclass(frozen=True)
class ExplorationFrame:
    """One rendered node of the trajectory (kept for logging and the interactive demo)."""

    image: Image.Image
    pose: tuple[float, float, float, float, float, float]
    incoming_actions: tuple[str, ...] | None = None


class InteractiveViewPlanning(ProxyToolEnv):
    """IVP over any corpus; see the module docstring for the observation protocol."""

    #: Human name of the world, quoted in the system prompt.
    SCENE_LABEL: ClassVar[str] = "3D"

    NAVIGATION_ACTIONS: ClassVar[tuple[str, ...]] = (
        "move_forward", "move_backward", "move_right", "move_left",
        "move_up", "move_down",
        "turn_left", "turn_right", "look_up", "look_down",
    )
    SUBMIT_ACTION: ClassVar[str] = "submit"

    _ARROW_ALIASES: ClassVar[dict[str, str]] = {
        "←": "turn_left", "⬅": "turn_left",
        "→": "turn_right", "➡": "turn_right",
        "↑": "look_up", "⬆": "look_up",
        "↓": "look_down", "⬇": "look_down",
    }
    _LEGACY_ACTION_ALIASES: ClassVar[dict[str, str]] = {
        "w": "move_forward", "s": "move_backward",
        "d": "move_right", "a": "move_left",
        "z": "move_up", "x": "move_down",
        "arrow_left": "turn_left", "arrow_right": "turn_right",
        "arrow_up": "look_up", "arrow_down": "look_down",
        "submit_pose": "submit",
        "answer": "submit",   # spelling before 2026-09
    }

    def __init__(self, env_config: Dict[str, Any]):
        config = dict(env_config)
        # The task always starts at init_view and exposes the named action-only vocabulary.
        config["action_only_mode"] = True
        # ``format: graphrl`` is the training knob (2026-09-21). Any other format leaves
        # everything below unchanged. With it, the reply is
        # <perception><current/><goal/></perception><reasoning/><answer/> and format credit
        # (per-turn and terminal) is paid only for the complete structure; an <answer>
        # without it still executes, so the episode goes on.
        config.setdefault("format", "answer")
        self.graphrl = config["format"] in ("graphrl", "grail")     # strict structure for format credit (grail: GRAIL tags)
        super().__init__(config)

        # Whether the observation names the success threshold (see _observation_payload).
        # Off by default since 2026-09-17: a stated threshold invites the agent to stop
        # refining the moment it believes it is inside one, and it pins the run to that one
        # threshold. Set it True only to reproduce a pre-2026-09-17 run.
        self.state_success_threshold = bool(config.get("state_success_threshold", False))
        self.max_actions_per_turn = int(config.get("max_actions_per_turn", 4))
        # "every_turn" (default): the environment prints the exact camera pose with every view.
        # "initial_only": only the initial view carries its pose; later views say the pose is
        # not returned, so the agent must dead-reckon from the initial pose and its own actions
        # (evaluation-only protocol variant; the submit format is unchanged).
        self.pose_readout = str(config.get("pose_readout", "every_turn"))
        if self.pose_readout not in ("every_turn", "initial_only"):
            raise ValueError("pose_readout must be 'every_turn' or 'initial_only'")
        # Evaluation-only intervention (reviewers' 3b, 2026-09-29), off by default. target_hint "exact" / "noisy" adds a
        # line with the target camera's pose relative to the current one (the GRAIL relative_pose layout: ahead, right, up in
        # metres along the current heading, pitch, 0, yaw in degrees; "noisy" adds N(0, hint_noise_m) / N(0, hint_noise_deg)
        # per turn). grade_current_pose grades a submission at the agent's CURRENT pose instead of the submitted numbers, so a
        # hint cannot be turned into the answer: the agent has to get there.
        # (named target_hint, not direction_hint: VAGEN's eval loader rewrites any key containing "dir" or "path" as a file path)
        self.target_hint = str(config.get("target_hint", "none"))
        if self.target_hint not in ("none", "exact", "noisy"):
            raise ValueError("target_hint must be 'none', 'exact' or 'noisy'")
        self.hint_noise_m = float(config.get("hint_noise_m", 0.5))
        self.hint_noise_deg = float(config.get("hint_noise_deg", 15.0))
        self.grade_current_pose = bool(config.get("grade_current_pose", False))
        self._hint_rng = random.Random(0)
        if self.max_actions_per_turn < 1:
            raise ValueError("max_actions_per_turn must be >= 1")
        self._episode_images: dict[str, Image.Image] = {}
        self._trajectory: list[ExplorationFrame] = []
        self._format_correct_turns = 0
        self._last_reply_strict = True
        self._valid_action_turns = 0
        self._primitive_actions = 0
        self._submitted = False
        self._success = False
        self._terminal_reason: str | None = None

    # ------------------------------------------------------------------ vocabulary
    @property
    def _action_only_allowed(self) -> tuple[str, ...]:
        # A turn is a navigation batch or one answer; roll is not part of this task.
        return self.NAVIGATION_ACTIONS + (self.SUBMIT_ACTION,)

    # ------------------------------------------------------------------ pose readout
    @property
    def _pose_readout_note(self) -> str:
        # Appended to the OBSERVATION list's last line: empty by default, so the default prompt is byte-identical to the
        # pre-2026-09-26 one every SFT set was built with (it sat on its own line from 1b86e62 on, adding a blank line).
        if self.pose_readout == "initial_only":
            return ("\n\nNOTE: only the initial view carries its exact camera pose. Later views do not "
                    "return a pose; track your own pose from the initial pose, the step sizes and "
                    "the actions you have taken.")
        return ""

    @property
    def _intervention_rules(self) -> str:
        """Extra TURN RULES lines for the evaluation-only intervention; empty by default (prompt unchanged)."""
        out = ""
        if self.target_hint != "none":
            out += ("\n- Every observation ends with a DIRECTION HINT: the target camera's pose relative to your current camera "
                    "(ahead, right, up in meters along your heading; pitch, roll, yaw difference in degrees).")
        if self.grade_current_pose:
            out += ("\n- submit(...) is graded at your CURRENT camera pose, not at the numbers you submit: move until your "
                    "current view matches the target view, then submit.")
        return out

    def _hint_line(self, pose) -> str:
        t = self.target_view["c2w_se3_deg"]
        wrap = lambda a: 180.0 - (180.0 - a) % 360.0                            # (-180, 180], as the GRAIL labels
        dx, dy, dz = t[0] - pose[0], t[1] - pose[1], t[2] - pose[2]
        rz = math.radians(pose[5])
        off = [-math.sin(rz) * dx + math.cos(rz) * dy, math.cos(rz) * dx + math.sin(rz) * dy, dz,
               wrap(t[5] - pose[5]), wrap(t[3] - pose[3])]                  # ahead, right, up, yaw, pitch
        if self.target_hint == "noisy":
            off = [v + self._hint_rng.gauss(0.0, self.hint_noise_m if i < 3 else self.hint_noise_deg) for i, v in enumerate(off)]

        def fm(x: float, w: int, d: int) -> str:
            x = round(float(x), d)
            return f"{(0.0 if x == 0 else x):+0{w}.{d}f}"
        a, r, u, yaw, pitch = off
        return (f"DIRECTION HINT: target relative_pose=({fm(a, 6, 2)},{fm(r, 6, 2)},{fm(u, 6, 2)},{fm(round(pitch), 4, 0)},"
                f"{fm(0, 4, 0)},{fm(round(yaw), 4, 0)})")

    def _pose_text(self, pose) -> str:
        if self.pose_readout == "initial_only" and self.current_step > 0:
            return "(not returned; dead-reckon from the initial pose and your actions)"
        return fmt_pose6_deg(pose)

    # ------------------------------------------------------------------ system prompt
    async def system_prompt(self) -> Dict[str, Any]:
        format_instruction = get_format_instruction(
            self.format,
            action_example="action_1|action_2|...",
            action_description=(
                "where each action_i is one of the navigation actions listed above "
                f"(at most {self.max_actions_per_turn} per turn), or the single action "
                "submit(tx,ty,tz,rx,ry,rz) on its own to end the episode."
            ),
        )
        text = f"""
You are controlling a camera in a {self.SCENE_LABEL} scene.

TASK
The observation contains a TARGET VIEW whose camera pose is unknown. Infer and
submit that target camera pose as [tx, ty, tz, rx, ry, rz], where translation is
in meters and rotation is c2w Euler XYZ in degrees.

OBSERVATION
Every turn shows:
1. the TARGET VIEW (pose hidden),
2. a TOP-DOWN REFERENCE and its camera pose,
3. EPISODE SETTINGS (step sizes, what is scored, turn limit),
4. the TRAJECTORY HISTORY: each earlier turn's view, its camera pose and the action you
   took from it,
5. your CURRENT VIEW and its exact camera pose.{self._pose_readout_note}

{self._tool_instruction}

TURN RULES
- A navigation turn contains 1 to {self.max_actions_per_turn} navigation actions,
  separated by |. The environment renders once after the whole batch.
- A submission turn contains exactly one submit(...) action.
- Never mix navigation actions and submit(...) in the same turn.
- You have at most {self.max_turns} turns.{self._intervention_rules}

OUTPUT FORMAT
{format_instruction}
""".strip()
        return {"obs_str": text}

    # ------------------------------------------------------------------ episode state
    @property
    def exploration_history(self) -> tuple[ExplorationFrame, ...]:
        """Frames rendered so far (initial view first)."""
        return tuple(self._trajectory)

    def _reset_ivp_runtime(self) -> None:
        self._episode_images.clear()
        self._trajectory.clear()
        self._format_correct_turns = 0
        self._valid_action_turns = 0
        self._primitive_actions = 0
        self._submitted = False
        self._success = False
        self._terminal_reason = None

    def _recover_loaded_images(self) -> dict[str, Image.Image]:
        """Map the ordered image list back to dataset field names."""
        assert self.current_item is not None
        details = self.current_item.get("image_detail") or {}
        loaded_names = [
            name for name in ("target_view", "init_view", "top_down_view")
            if isinstance(details.get(name), dict) and details[name].get("path")
        ]
        if len(loaded_names) != len(self.images):
            raise ValueError(
                "Unexpected IVP datapoint: loaded image count does not match image_detail "
                f"({len(self.images)} vs {len(loaded_names)})"
            )
        recovered = dict(zip(loaded_names, self.images))
        missing = sorted({"target_view", "init_view", "top_down_view"} - recovered.keys())
        if missing:
            raise ValueError(f"IVP datapoint is missing required images: {missing}")
        for name, image in recovered.items():
            if not isinstance(image, Image.Image):
                raise TypeError(f"Could not load {name} image")
        return recovered

    @staticmethod
    def _pose_tuple(pose: Sequence[float]) -> tuple[float, float, float, float, float, float]:
        values = tuple(float(x) for x in pose)
        if len(values) != 6:
            raise ValueError(f"Expected a 6-DoF pose, got {len(values)} values")
        return values  # type: ignore[return-value]

    # ------------------------------------------------------------------ observation
    def _observation_payload(self, status: str | None = None) -> tuple[str, list[Image.Image]]:
        if not self._episode_images or not self._trajectory:
            raise RuntimeError("Call reset() before building an IVP observation")
        topdown = self._named_views.get("top_down_view")
        if topdown is None:
            raise ValueError("IVP datapoint has no top_down_view pose")

        current = self._trajectory[-1]
        if self.state_success_threshold:
            pos_thr, ang_thr = self._current_thresholds()
            goal_line = (f"success threshold: position <= {pos_thr:.4f} m, "
                         f"rotation <= {ang_thr:.2f} degrees")
        else:
            # Naming a threshold invites the agent to stop refining the moment it believes
            # it is inside one, which is visible in the rollouts: with the threshold stated,
            # 69% of discrete submissions land at exactly zero rotation error and the rest
            # stop early. Asking for the closest pose it can manage instead makes accuracy
            # the objective, and -- because behaviour then depends on no threshold -- lets
            # one run be scored at any threshold afterwards.
            # Accuracy first, turns second, stated in that order on purpose: the two pull
            # against each other, and left unranked the agent picks its own trade-off.
            goal_line = ("scoring: submit the closest pose you can -- position and rotation "
                         "error are what is scored -- and among equally accurate answers, "
                         "fewer turns is better")
        lines: list[str] = [
            "TARGET VIEW (camera pose unknown)", "<image>", "",
            "TOP-DOWN REFERENCE", "<image>",
            "camera pose: " + fmt_pose6_deg(topdown["c2w_se3_deg"]), "",
            "EPISODE SETTINGS",
            f"translation step: {self.step_translation:.4f} m",
            f"rotation step: {self.step_rotation_deg:.2f} degrees",
            goal_line,
            f"turn limit: {self.max_turns}", "",
            # Append-only history (see ivp_layout): the harness replaces the placeholder line
            # with one block per finished turn.
            HISTORY_HEADER,
            NO_HISTORY, "",
            current_block(current.incoming_actions, self._pose_text(current.pose)),
        ]
        if self.target_hint != "none" and not self.episode_done:
            lines.append(self._hint_line(current.pose))
        images: list[Image.Image] = [
            self._episode_images["target_view"],
            self._episode_images["top_down_view"],
            current.image,
        ]
        if status:
            lines.extend(["", "LAST ACTION RESULT", status])
        lines.extend(["", f"turns used: {self.current_step}/{self.max_turns}"])
        if self.episode_done:
            lines.append(f"episode finished: {self._terminal_reason or 'done'}")
        else:
            lines.append(f"next turn: {self.current_step + 1}/{self.max_turns}")
        return "\n".join(lines), images

    def _full_observation(self, status: str | None = None) -> dict[str, Any]:
        text, images = self._observation_payload(status=status)
        return self._obs(text, images)

    def _metric_snapshot(self) -> dict[str, Any]:
        turns = self.current_step
        return {
            "success": bool(self._success),
            "format_compliance": float(self._format_correct_turns / turns) if turns else 1.0,
            "action_valid_rate": float(self._valid_action_turns / turns) if turns else 1.0,
            "primitive_actions": int(self._primitive_actions),
            "submitted": bool(self._submitted),
            "turns_used": int(turns),
        }

    def _with_metrics(self, info: dict[str, Any] | None = None) -> dict[str, Any]:
        merged = dict(info or {})
        metrics = self._metric_snapshot()
        merged.update(metrics)
        merged["metrics"] = dict(metrics)
        # The current pose travels beside the transcript so a harness can quote it in
        # its history without parsing the prompt.
        if self._trajectory:
            merged["current_pose"] = list(self._trajectory[-1].pose)
        return merged

    # ------------------------------------------------------------------ parsing
    @classmethod
    def _replace_arrow_glyphs(cls, text: str) -> str:
        for glyph, action in cls._ARROW_ALIASES.items():
            text = text.replace(glyph, action)
        return text

    def _parse_response(self, action_str: str) -> tuple[bool, list[ParsedAction], str]:
        normalized = self._replace_arrow_glyphs(action_str)
        self._last_reply_strict = True
        try:
            formatted = FormatRegistry.parse(self.format, normalized)
        except ValueError as exc:
            return False, [], str(exc)
        if not formatted["ok"]:
            return False, [], f"no <answer>...</answer> section (format={self.format!r})"
        if self.graphrl:
            self._last_reply_strict = bool(formatted.get("format_correct"))
        actions_ok, actions = parse_actions(formatted["answer"])
        if not actions_ok or not actions:
            return False, [], "action block is empty or has invalid syntax"
        actions = [ParsedAction(self._LEGACY_ACTION_ALIASES.get(a.name, a.name), a.arg) for a in actions]
        return True, actions, ""

    def _validate_batch(self, actions: Sequence[ParsedAction]) -> tuple[str | None, tuple[float, ...] | None, str | None]:
        submissions = [a for a in actions if a.name == self.SUBMIT_ACTION]
        if submissions:
            if len(actions) != 1:
                return None, None, "submit must be the only action in its turn"
            arg = submissions[0].arg
            if not isinstance(arg, str):
                return None, None, "submit requires 6 numeric arguments"
            pose = parse_get_view_arg_deg(arg)
            if pose is None or len(pose) != 6 or not all(math.isfinite(x) for x in pose):
                return None, None, "submit requires 6 finite numbers: tx,ty,tz,rx,ry,rz"
            return "submit", tuple(float(x) for x in pose), None

        if len(actions) > self.max_actions_per_turn:
            return None, None, f"at most {self.max_actions_per_turn} navigation actions are allowed per turn"
        for action in actions:
            if action.name not in self.NAVIGATION_ACTIONS:
                allowed = ", ".join((*self.NAVIGATION_ACTIONS, self.SUBMIT_ACTION))
                return None, None, f"unknown action {action.name!r}; allowed: {allowed}"
            if self.continuous_actions:
                magnitude, note = self._parse_magnitude(action)
                if magnitude is None:
                    return None, None, note
            elif action.arg is not None:
                return None, None, f"navigation action {action.name!r} takes no arguments"
        return "navigate", None, None

    def _execute_navigation_action(self, action: str, magnitude: float | None = None) -> None:
        letter = self._keymap.get(action)
        if letter is None:
            raise ValueError(f"Unsupported navigation action: {action}")
        self.view_engine.step(letter, magnitude)

    def _turn_limit_reached(self) -> bool:
        if self.current_step < self.max_turns:
            return False
        self.episode_done = True
        self._terminal_reason = "turn limit reached without submission"
        return True

    def _error_step(self, message: str, *, format_was_correct: bool) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        self.is_format_correct = False
        if format_was_correct:
            self._format_correct_turns += 1
        done = self._turn_limit_reached()
        status = f"ACTION ERROR: {message}"
        if done:
            status += "\nTURN LIMIT REACHED."
        info = self._with_metrics({"success": False, "error": message, "truncated": done})
        return self._full_observation(status), 0.0, done, info

    # ------------------------------------------------------------------ lifecycle
    async def reset(self, seed: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        self._reset_ivp_runtime()
        self._hint_rng = random.Random(seed)
        _, info = await super().reset(seed=seed)
        self._episode_images = self._recover_loaded_images()
        if not self._has_active_camera:
            raise RuntimeError("IVP reset did not activate the initial camera")
        initial_pose = self._pose_tuple(self.current_pose6())
        self._trajectory.append(ExplorationFrame(image=self._episode_images["init_view"], pose=initial_pose))
        self.is_format_correct = True
        return self._full_observation(), self._with_metrics(info)

    async def step(self, action_str: str) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        if self.episode_done:
            info = self._with_metrics({"success": self._success, "error": "episode_done", "truncated": False})
            return self._full_observation("ACTION ERROR: episode_done"), 0.0, True, info
        if self.current_item is None:
            raise RuntimeError("Call reset() before step().")

        self.current_step += 1
        parse_ok, actions, parse_error = self._parse_response(action_str)
        if not parse_ok:
            return self._error_step(parse_error, format_was_correct=False)

        mode, submitted_pose, validation_error = self._validate_batch(actions)
        if validation_error is not None:
            return self._error_step(validation_error, format_was_correct=self._last_reply_strict)

        # Under the graphrl knob a reply that executed but lacked the full structure earns
        # no format credit: not this turn's, and the terminal format_reward is forfeited.
        if self._last_reply_strict:
            self._format_correct_turns += 1
        else:
            self.is_format_correct = False
        self._valid_action_turns += 1

        if mode == "submit":
            assert submitted_pose is not None
            if self.grade_current_pose:
                submitted_pose = list(self._trajectory[-1].pose)
            success, metrics, _ = self._grade_answer_pose(submitted_pose, self.current_item)
            if not metrics:
                # Only a malformed datapoint gets here: finite six-number submissions
                # have already been validated.
                self._valid_action_turns -= 1
                return self._error_step("target pose is unavailable", format_was_correct=False)

            self._submitted = True
            self._success = bool(success)
            self.episode_done = True
            self._terminal_reason = "submission accepted"

            closeness = float(metrics.get("pose_closeness", 0.0) or 0.0)
            reward = self.give_answer_reward
            reward += self.answer_reward if success else 0.0
            if success and self.turn_bonus_reward:
                reward += self.turn_bonus_reward * (1.0 - self.current_step / float(self.max_turns))
            reward += self.answer_close_reward * closeness
            if self.is_format_correct:
                reward += self.format_reward
            if self.single_action_reward:
                reward += self.single_action_reward

            answer_info = self._info_answer(success, metrics)
            answer_info["truncated"] = False
            status = (
                f"SUBMISSION RESULT: {'success' if success else 'incorrect'}\n"
                f"position error: {metrics['pos_err_m']:.4f} m\n"
                f"rotation error: {metrics['ang_err_deg']:.2f} degrees"
            )
            return self._full_observation(status), float(reward), True, self._with_metrics(answer_info)

        if self.continuous_actions:
            # Keep the magnitude in the recorded action so the trajectory the model is
            # shown reads back exactly what it asked for, e.g. "move_forward(1.3)".
            magnitudes = [self._parse_magnitude(a)[0] for a in actions]
            action_names = tuple(f"{a.name}({m:g})" for a, m in zip(actions, magnitudes))
        else:
            magnitudes = [None] * len(actions)
            action_names = tuple(a.name for a in actions)
        start_state = self.view_engine.get_state()
        try:
            for a, m in zip(actions, magnitudes):
                self._execute_navigation_action(a.name, m)
            rendered = await self._render_current()
        except Exception:
            # Batch semantics are atomic: a renderer failure must not leave the camera in
            # a partially-applied state that is absent from the returned history.
            self.view_engine.set_state(start_state)
            self._valid_action_turns -= 1
            raise

        pose = self._pose_tuple(self.current_pose6())
        self._trajectory.append(ExplorationFrame(image=rendered, pose=pose, incoming_actions=action_names))
        self._primitive_actions += len(action_names)

        reward = self.per_turn_format_reward if self._last_reply_strict else 0.0
        if len(action_names) == 1 and self.single_action_reward:
            reward += self.single_action_reward

        done = self._turn_limit_reached()
        status = f"NAVIGATION OK: {' | '.join(action_names)}"
        if done:
            status += "\nTURN LIMIT REACHED."
        info = self._with_metrics({"success": False, "truncated": done})
        return self._full_observation(status), float(reward), done, info


__all__ = ["ExplorationFrame", "InteractiveViewPlanning"]
