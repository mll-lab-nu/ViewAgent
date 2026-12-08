"""The camera-control contract every corpus implements.

A manipulator owns the camera pose and knows how one discrete action changes it. The
tool environments never touch coordinate systems themselves: they call ``step(letter)``
with the shared letter vocabulary and read poses back as OpenCV c2w matrices or 6-DoF
vectors. Everything corpus-specific (Z-up vs Y-up, Unity's left-handed frame, Habitat's
body/sensor split) lives behind this interface.

Letter vocabulary::

    w/s  move forward / backward      q/e  turn left / right
    a/d  move left / right            r/f  look up / down
    y/h  move up / down               t/g  roll ccw / cw   (corpora without roll omit these)
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np

# The shared letter -> action-name mapping. Kept here so the prompt, the data
# generators and the environments cannot disagree about what "q" means.
ACTION_NAMES: Dict[str, str] = {
    "w": "move_forward", "s": "move_backward",
    "a": "move_left",    "d": "move_right",
    "y": "move_up",      "h": "move_down",
    "q": "turn_left",    "e": "turn_right",
    "r": "look_up",      "f": "look_down",
    "t": "rotate_ccw",   "g": "rotate_cw",
}
KEYMAP: Dict[str, str] = {name: letter for letter, name in ACTION_NAMES.items()}


class ViewManipulator(ABC):
    """Abstract camera controller. Subclasses hold the pose in whatever form is natural."""

    #: Translation step in metres and rotation step in degrees. Subclasses keep these
    #: current; :meth:`configure_steps` is the only sanctioned way to change them.
    step_t: float
    step_r: float

    # ------------------------------------------------------------------ pose I/O
    @abstractmethod
    def reset(self, initial_extrinsic_c2w: Optional[np.ndarray] = None):
        """Reset to identity or to the given 4x4 c2w. Returns the resulting c2w."""

    @abstractmethod
    def get_pose(self, mode: str = "c2w") -> np.ndarray:
        """Return the 4x4 extrinsic as ``'c2w'`` or ``'w2c'``."""

    @abstractmethod
    def get_se3(self, degrees: bool = True) -> np.ndarray:
        """``[tx, ty, tz, rx, ry, rz]`` of the c2w pose."""

    @abstractmethod
    def set_se3(self, pose6, degrees: bool = True) -> None:
        """Set the c2w pose from ``[tx, ty, tz, rx, ry, rz]``."""

    # ------------------------------------------------------------------ actions
    @abstractmethod
    def step(self, action: str, magnitude: Optional[float] = None):
        """Apply one action letter.

        ``magnitude`` overrides the configured step for this one action: meters for a
        translation letter, degrees for a rotation letter. It is what the continuous
        action space passes (``move_forward(1.3)``); with None the fixed step is used.
        Raises ``ValueError`` on an unsupported letter.
        """

    def apply_sequence(self, actions):
        for a in actions:
            self.step(a)
        return self.get_pose(mode="c2w")

    # ------------------------------------------------------------------ steps
    def configure_steps(
        self,
        step_translation: Optional[float] = None,
        step_rotation_deg: Optional[float] = None,
        pitch_limit_deg: Optional[float] = None,
    ) -> None:
        """Change step sizes at runtime (per-sample steps in Habitat-GS).

        The default writes ``step_t`` / ``step_r`` (degrees) and ``pitch_limit`` when the
        subclass has one. A subclass that caches derived values (radians, say) overrides.
        """
        if step_translation is not None:
            self.step_t = float(step_translation)
        if step_rotation_deg is not None:
            self.step_r = float(step_rotation_deg)
        if pitch_limit_deg is not None and hasattr(self, "pitch_limit"):
            self.pitch_limit = float(pitch_limit_deg)

    # ------------------------------------------------------------------ snapshots
    def get_state(self) -> Any:
        """Opaque snapshot for atomic batches: restore with :meth:`set_state`."""
        return {"c2w": self.get_pose(mode="c2w").copy()}

    def set_state(self, state: Any) -> None:
        self.reset(np.asarray(state["c2w"], dtype=np.float64))


__all__ = ["ACTION_NAMES", "KEYMAP", "ViewManipulator"]
