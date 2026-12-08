"""The IVP prompt layout, shared by the environment and the history harness.

Built for prefix caching: everything constant within an episode first (system prompt,
TARGET VIEW, TOP-DOWN REFERENCE, EPISODE SETTINGS), then the TRAJECTORY HISTORY in
append-only form (one block per finished turn, inserted by the harness), then what changes
every turn: the CURRENT VIEW, the last action's result and the turn counter.

    TRAJECTORY HISTORY
    turn 1 view
    <image>
    camera pose: [...]
    turn 1 action: move_forward|turn_left
    ...
    CURRENT VIEW (after: turn_left)
    <image>
    camera pose: [...]

Turn k+1's prompt therefore extends turn k's prompt byte for byte through the history, so
a prefix-caching server re-reads the target, the reference and every earlier turn from
cache; only the current view and the tail are new.
"""
from __future__ import annotations

from typing import Optional, Sequence

HISTORY_HEADER = "TRAJECTORY HISTORY"
NO_HISTORY = "(no earlier turns)"
IMAGE = "<image>"


def history_block(turn: int, pose_text: str, action: str) -> str:
    """One finished turn as the harness prints it."""
    return f"turn {turn} view\n{IMAGE}\ncamera pose: {pose_text}\nturn {turn} action: {action or '(none)'}"


def current_block(incoming_actions: Optional[Sequence[str]], pose_text: str) -> str:
    """The view the model acts from, as the environment prints it."""
    how = "initial" if incoming_actions is None else "after: " + " | ".join(incoming_actions)
    return f"CURRENT VIEW ({how})\n{IMAGE}\ncamera pose: {pose_text}"


__all__ = ["HISTORY_HEADER", "IMAGE", "NO_HISTORY", "current_block", "history_block"]
