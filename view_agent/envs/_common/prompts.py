"""Prompt builders shared by the tool-use environments.

Two layers live here:

- :func:`build_action_space_instruction` renders the ACTION SPACE section. The three
  corpora keep their coordinate-system details local, but the prompt structure stays
  identical, so movement semantics, step sizes and rotation quantisation are described in
  one section rather than three partly overlapping ones.
- :func:`build_system_prompt` / :func:`build_reset_prompt`
  are the legacy pose-estimation prompts used by the proxy tool task.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import List

from view_agent.envs._common.parse import get_format_instruction

_DEFAULT_SIGNATURES = {
    "query_pose": "query_pose(view_name)",
    "select_view": "select_view(view_name)",
    "get_view": "get_view(tx, ty, tz, rx, ry, rz)",
    "submit": "submit(tx, ty, tz, rx, ry, rz)",
}


def build_action_space_instruction(
    *,
    is_discrete: bool,
    continuous_actions: bool = False,
    max_translation_m: float = 3.0,
    max_rotation_deg: float = 90.0,
    integer_rotation_deg: bool = True,
    snap_rotations: bool,
    step_translation: str,
    step_rotation_deg: str,
    mode_description: str,
    coordinate_description: str,
    snap_description: str,
    actions: Sequence[str],
    action_descriptions: Mapping[str, str],
    action_only_mode: bool,
    motion_wildcards: str,
    translation_actions: str = "every move_* action",
    rotation_actions: str = "every rotation action",
    action_signatures: Mapping[str, str] | None = None,
) -> str:
    """Build a compact, mode-aware navigation-tool instruction.

    ``is_discrete`` controls whether the camera implementation may quantize its
    orientation. On its own it does not change the public actions, which stay fixed-step.
    ``continuous_actions`` is what changes them: each navigation action then carries its
    own magnitude (``move_forward(1.3)``) instead of moving one fixed step.
    """

    heading = "ACTION SPACE"

    if snap_rotations:
        snapping = f"enabled; {snap_description}"
    elif is_discrete:
        snapping = (
            "disabled; rotations are not rounded to the rotation-step grid "
            "(`is_snap_every_step=false`)."
        )
    else:
        snapping = (
            "disabled; rotations are not rounded to the rotation-step grid "
            "(`is_discrete=false`)."
        )

    if continuous_actions:
        magnitude_lines = [
            f"- Translation magnitude: {translation_actions} takes how far to move, in meters, "
            f"as its argument: a number greater than 0 and at most {max_translation_m:g}. "
            "There is no fixed step size; choose the distance the view calls for.",
            f"- Rotation magnitude: {rotation_actions} takes how far to turn, in degrees, as its "
            + (f"argument: a WHOLE number from 1 to {max_rotation_deg:g}."
               if integer_rotation_deg else
               f"argument: a number greater than 0 and at most {max_rotation_deg:g}.")
            + (f" A turn of more than {max_rotation_deg:g} degrees takes more than one action."),
            "- Magnitudes are positive; to move or turn the other way use the opposite action.",
            "- A magnitude past its limit is clamped to the limit and the action still runs.",
        ]
    else:
        magnitude_lines = [
            f"- Translation step: {translation_actions} translates {step_translation} meters.",
            f"- Rotation step: {rotation_actions} changes its angle by {step_rotation_deg} degrees.",
        ]

    lines = [
        heading,
        "-" * len(heading),
        f"- Mode semantics: {mode_description}",
        f"- Coordinates: {coordinate_description}",
        *magnitude_lines,
        f"- Rotation snapping: {snapping}",
        "",
        "Actions (arguments are inside parentheses):",
    ]
    signatures = dict(_DEFAULT_SIGNATURES)
    if continuous_actions:
        # Every navigation action gains a required magnitude argument.
        signatures.update({
            name: f"{name}(meters)" if name.startswith("move_") else f"{name}(whole_degrees)"
            for name in actions if name not in _DEFAULT_SIGNATURES
        })
    signatures.update(action_signatures or {})
    lines.extend(
        f"- {signatures.get(name, name)}: {action_descriptions[name]}"
        for name in actions
    )

    if not action_only_mode:
        lines.extend(
            [
                "",
                "ACTION ORDER CONSTRAINTS",
                "------------------------",
                "- Call exactly one of select_view(view_name) or "
                "get_view(tx, ty, tz, rx, ry, rz) before any " + motion_wildcards + ".",
                "- Calling a movement or rotation action before selecting a view is invalid.",
                "- query_pose(view_name) does not select a view.",
            ]
        )

    return "\n".join(lines)


def build_system_prompt(*, tool_instruction: str, max_turns: int, format_name: str = "answer") -> str:
    """System prompt of the active-exploration pose estimation task (ProxyToolEnv)."""
    fmt_instr = get_format_instruction(
        format_name, action_example="action_1|action_2|...",
        action_description="where each action_i is one of the actions listed below, with its arguments.",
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
        "OUTPUT FORMAT\n"
        f"{fmt_instr}\n\n"
        "RULES\n"
        "- Use '|' to separate multiple actions.\n"
        "- Actions must be chosen from the supported action list.\n"
        "- The final response MUST contain exactly one submit(...).\n"
        "- The episode terminates immediately after submit(...).\n"
        "- You may explore first, or answer immediately if confident.\n"
    )
    return (preface + "\n\n" + (tool_instruction or "")).strip()


def build_reset_prompt(question: str, choices: str = "", view_names: List[str] | None = None) -> str:
    """Per-episode prompt: question, choices, and the named views (if any)."""
    lines: List[str] = []
    if question:
        lines.append(question.strip())
    if choices:
        lines.append(choices.strip())
    if view_names:
        lines += ["", "Available named views:", ", ".join(sorted(view_names))]
    return "\n".join(lines).strip()
