"""Interactive View Planning under the ViewAgent (paper-era) interface.

This is the default IVP protocol: the one the first-release ViewAgent checkpoints
(``MLL-Lab/viewagent-*-qwen25vl7b``, no longer hosted) were trained and reported with, so they can be
evaluated without a prompt or format shift. It matches the public ViewAgent repo
(``view_suite/envs/*_proxy_task/interactive_view_planning.py`` + ``GymProxyTool``):

- the ``active-exploration pose estimation`` system prompt, with the per-corpus
  ``SUPPORTED ACTIONS`` block (``_paper_action_description``) and ``DISCRETE MODE`` lines;
- replies ``<think>...</think><action>a|b|...</action>`` (think optional), format
  ``action_legacy`` (the instruction text of the released transcripts) or ``eval_mode``
  (the public repo's evaluation text);
- ``answer(tx,ty,tz,rx,ry,rz)`` ends the episode (``submit(...)`` still parses);
- observations for the ``concat`` harness: the reset turn carries the target, initial and
  top-down views with their poses; every later turn carries only ``format: ok`` + the
  current camera pose + the new view (``ProxyToolEnv``'s builders).

What does NOT come from the paper era: the camera itself. Action semantics (the default action space:
movement, step sizes, pitch clamp, no roll), image sizes and scoring are the corpus
mixin's current ones (see ``ACTION_SPACE.md``).

The structured, self-contained-observation protocol used with the ``ivp_history`` harness
lives on as ``<Corpus>IVPStructured`` (``ivp_env.InteractiveViewPlanning``).

``protocol: paper`` (:data:`PAPER_PROTOCOL`) is the paper's IVP protocol
(Sec. 2.2-2.3, App. A.2, B.4, C.1) in this repository's default setting: the 10 actions of the
default action space (no roll), native 256-pixel renders, <= 4 actions a turn, 10 turns including the
answer, inclusive 0.5 m / 30 deg success for every sample, reward 1[success] + 0.1 1[format],
rotation snapping on (``is_snap_every_step: false`` = No-Snap) and ``success_no_submit`` in
every info (``success_criterion: no_submit`` = No-Submit as the headline metric). Keys set
explicitly in the config win over the preset.
"""
from __future__ import annotations

from typing import Any, ClassVar, Dict, Optional, Tuple

from view_agent.envs._common.parse import get_format_instruction
from view_agent.envs._common.proxy_tool_env import ProxyToolEnv

PAPER_FORMATS: Tuple[str, ...] = ("action_legacy", "eval_mode")
_PAPER_ROLL_ACTIONS: Tuple[str, ...] = ("rotate_ccw", "rotate_cw")

#: The paper's IVP protocol in the default setting (the default action space without roll, 256 px).
#: Applied with ``protocol: paper``; every key can still be overridden in the env config.
PAPER_PROTOCOL: Dict[str, Any] = {
    # interface: ReAct <think>..</think><action>a|b|..</action>, answer(tx,ty,tz,rx,ry,rz)
    "format": "action_legacy",
    "action_only_mode": True,
    # camera: the default action space (no key), 0.5 m / 30 deg steps, no roll (10 actions), the data generator's
    # pitch clamp
    "allow_rotate": False,
    "step_translation": 0.5,
    "step_rotation_deg": 30.0,
    "is_discrete": True,
    "is_snap_every_step": True,          # the default discrete interface; false = No-Snap (App. B.4)
    "clamp_pitch": True,
    "pitch_limit_deg": 60.0,
    # turns: <= 4 actions per turn (more = format error, nothing runs), 10 turns incl. the answer
    "max_turns": 10,
    "enforce_max_turns": True,
    "max_actions_per_turn": 4,
    "over_max_actions": "error",
    "atomic_turns": True,
    "pose_readout": "every_turn",
    # success: within 0.5 m AND 30 deg, boundaries included, the same for every sample
    "tol_per_action_len": None,
    "tol_scale_with_step": False,
    "tol_trans_l2_m": 0.5,
    "tol_rot_l2_deg": 30.0,
    "success_inclusive": True,
    "success_criterion": "submit",       # "no_submit" = No-Submit scoring (App. B.4)
    # reward (Eq. 2): 1[success] + 0.1 * 1[every turn well-formed], paid on the answer turn
    "answer_reward": 1.0,
    "format_reward": 0.1,
    "per_turn_format_reward": 0.0,
    "answer_close_reward": 0.0,
    "give_answer_reward": 0.0,
    "single_action_reward": 0.0,
    "turn_bonus_reward": 0.0,
    # images: native 256x256 renders with the row's K re-expressed for 256 pixels
    "render_size": [256, 256],
    "image_size": [256, 256],
    "fix_intrinsics": False,
}
#: ``protocol:`` names.
PROTOCOL_PRESETS: Dict[str, Dict[str, Any]] = {"paper": PAPER_PROTOCOL}


def apply_protocol_preset(env_config: Dict[str, Any]) -> Dict[str, Any]:
    """A copy of ``env_config`` with its ``protocol`` preset filled in (explicit keys win)."""
    config = dict(env_config)
    name = config.get("protocol")
    if name in (None, "", "none"):
        return config
    if name not in PROTOCOL_PRESETS:
        raise ValueError(f"unknown protocol {name!r}; available: {sorted(PROTOCOL_PRESETS)}")
    for key, value in PROTOCOL_PRESETS[name].items():
        config.setdefault(key, list(value) if isinstance(value, list) else value)
    return config


def build_paper_system_prompt(*, tool_instruction: str, max_turns: int, format_name: str,
                              max_actions_per_turn: Optional[int] = None) -> str:
    """``build_system_prompt`` of the public ViewAgent repo (``gym_proxy_tool_prompt.py``).

    ``max_actions_per_turn`` adds one FORMAT RULES line stating the per-turn action budget
    the environment enforces; None leaves the released text byte for byte.
    """
    fmt_instr = get_format_instruction(format_name, action_example="action_1|action_2|action_3...")
    budget_rule = (
        f"- Each turn may contain at most {int(max_actions_per_turn)} actions (answer(...) included); "
        "they run in order and you observe only the view after the last one.\n"
        if max_actions_per_turn else ""
    )
    preface = (
        "You are solving an active-exploration pose estimation task.\n\n"
        "GOAL\n"
        "Predict the TARGET VIEW absolute camera pose (camera-to-world, c2w) "
        "as a 6-DoF vector:\n"
        "[tx, ty, tz, rx, ry, rz]\n\n"
        "- tx, ty, tz are translations in meters\n"
        "- rx, ry, rz are rotations in DEGREES\n"
        "- rotation order is Euler XYZ\n\n"
        "You may explore the 3D scene using the available camera-control actions, then submit a final answer.\n"
        "Your predicted pose should be as close as possible to the target pose. To achieve this, navigate to a view that matches the target view as closely as possible.\n"
        "TURN LIMIT\n"
        f"You must complete the task within {int(max_turns)} turns, "
        "including the final answer.\n\n"
        "OUTPUT FORMAT (STRICT)\n"
        f"{fmt_instr}\n\n"
        "FORMAT RULES\n"
        "- Do NOT output any text outside the expected tags.\n"
        "- Use '|' to separate multiple actions.\n"
        f"{budget_rule}"
        "- Actions must be chosen from the supported action list.\n"
        "- The final response MUST contain exactly one answer(...).\n"
        "- The episode terminates immediately after answer(...).\n"
        "- You may explore first, or answer immediately if confident.\n"
    )
    return (preface + "\n\n" + (tool_instruction or "")).strip()


_ANSWER_DESCRIPTION = (
    "answer(tx, ty, tz, rx, ry, rz), where tx, ty, tz are translation in meters and rx, ry, rz "
    "are rotation in degrees. All arguments must be positional plain numbers. This action is "
    "terminal and no further actions can be taken."
)


class PaperIVP(ProxyToolEnv):
    """IVP with the ViewAgent interface over any corpus mixin (see the module docstring).

    Corpus mixins may override :meth:`_paper_action_description` and
    :meth:`_paper_tool_instruction` to reproduce their own paper-era wording; the
    defaults are the ScanNet / AI2-THOR text.
    """

    SCENE_LABEL: ClassVar[str] = "3D"
    #: Paper-era prompts quote the steps unrounded (``0.5``, ``30.0``); Habitat-GS rounds.
    PAPER_ROUND_STEPS: ClassVar[bool] = False

    def __init__(self, env_config: Dict[str, Any]):
        config = apply_protocol_preset(env_config)
        config.setdefault("action_only_mode", True)   # start at init_view, action-only vocabulary
        config.setdefault("format", "action_legacy")
        if config["format"] not in PAPER_FORMATS:
            raise ValueError(
                f"{type(self).__name__} speaks the ViewAgent interface: format must be one of "
                f"{PAPER_FORMATS} (<think>..</think><action>..</action>), got {config['format']!r}. "
                "The <answer>/graphrl/grail formats belong to the structured env "
                "(<Corpus>IVPStructured)."
            )
        super().__init__(config)

    # ------------------------------------------------------------------ vocabulary
    @property
    def _action_only_allowed(self) -> Tuple[str, ...]:
        # Same actions as the corpus' current camera; the terminal action is spelled answer.
        return tuple("answer" if a == "submit" else a for a in super()._action_only_allowed)

    def _validate_action(self, a):
        # The parser canonicalises answer(...) to submit; validate under the displayed name.
        if a.name == "submit" and self.action_only_mode:
            return None
        return super()._validate_action(a)

    # ------------------------------------------------------------------ prompt
    def _paper_step_t(self) -> str:
        return f"{round(float(self.step_translation), 2)}" if self.PAPER_ROUND_STEPS else f"{float(self.step_translation)}"

    def _paper_step_r(self) -> str:
        return f"{round(float(self.step_rotation_deg), 2)}" if self.PAPER_ROUND_STEPS else f"{float(self.step_rotation_deg)}"

    def _paper_action_description(self) -> Dict[str, str]:
        t, r = self._paper_step_t(), self._paper_step_r()
        # Only when the ScanNet clamp is switched on (the released text has no such clause).
        clamp = (f" (pitch is clamped to +/-{float(self.pitch_limit_deg):g} degrees)"
                 if getattr(self, "clamp_pitch", False) else "")
        return {
            "move_forward": f"move forward on the ground plane by {t} meters.",
            "move_backward": f"move backward on the ground plane by {t} meters.",
            "move_right": f"move right on the ground plane by {t} meters.",
            "move_left": f"move left on the ground plane by {t} meters.",
            "move_up": f"move up by {t} meters.",
            "move_down": f"move down by {t} meters.",
            "turn_left": f"yaw left by {r} degrees.",
            "turn_right": f"yaw right by {r} degrees.",
            "look_up": f"pitch up by {r} degrees{clamp}.",
            "look_down": f"pitch down by {r} degrees{clamp}.",
            "rotate_ccw": f"roll counter clockwise by {r} degrees.",
            "rotate_cw": f"roll clockwise by {r} degrees.",
            "answer": _ANSWER_DESCRIPTION,
        }

    def _paper_supported_actions(self) -> str:
        desc = self._paper_action_description()
        lines = ["SUPPORTED ACTIONS", "-----------------", "Arguments are inside parentheses.", ""]
        lines += [f"- {name} : {desc[name]}" for name in self._action_only_allowed]
        return "\n".join(lines).strip()

    def _paper_tool_instruction(self) -> str:
        """ScanNet / AI2-THOR layout. The missing newline before ``- The episode terminates``
        is verbatim: the released checkpoints were trained on it."""
        instruction = self._paper_supported_actions()
        instruction += (
            "- The episode terminates immediately after calling answer(...).\n"
            "No further actions are allowed.\n"
        )
        if self.is_discrete:
            instruction += (
                "\nDISCRETE MODE\n"
                "-------------\n"
                f"- translation step: {self._paper_step_t()} meters\n"
                f"- rotation step: {self._paper_step_r()} degrees\n"
            )
            if self.is_snap_every_step:
                instruction += (
                    "\n(Note: after every rotation, the Euler angles (rx, ry, rz) are "
                    "rounded to the nearest integer multiples of the rotation step along each axis.)\n"
                )
        return instruction

    async def system_prompt(self) -> Dict[str, Any]:
        return {"obs_str": build_paper_system_prompt(
            tool_instruction=self._paper_tool_instruction(),
            max_turns=self.max_turns,
            format_name=self.format,
            max_actions_per_turn=getattr(self, "max_actions_per_turn", None),
        )}

    # ------------------------------------------------------------------ step
    def _format_error_step(self, msg: str):
        # The public repo's wording for an unparseable reply.
        if msg.startswith("no <answer>"):
            msg = "free_think/actions parse error"
        return super()._format_error_step(msg)


__all__ = ["PAPER_FORMATS", "PAPER_PROTOCOL", "PROTOCOL_PRESETS", "PaperIVP", "apply_protocol_preset",
           "build_paper_system_prompt"]
