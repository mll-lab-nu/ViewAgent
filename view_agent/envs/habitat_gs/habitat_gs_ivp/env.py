"""Habitat-GS Interactive View Planning (IVP).

The agent flies a camera around a live Habitat-GS scene to localise an unseen target view,
then submits a 6-DoF camera pose estimate. Multi-turn.

``HabitatGSIVP`` (default) speaks the ViewAgent interface (paper-era prompt with this
corpus' own SUPPORTED ACTIONS / CAMERA MODEL text, ``<think>..</think><action>..</action>``,
``answer(...)``, ``concat`` harness) over the current camera; ``HabitatGSIVPStructured``
is the ``ivp_history`` protocol. The translation step and the success tolerance follow
the per-scene step stored in each row. Scenes are rendered by the Habitat-GS render
service whose URL is read from ``client_url_habitat_gs.txt``.

Run this file directly for an interactive viewer of the structured env (one key = one
turn = one render)::

    python -m view_agent.envs.habitat_gs.habitat_gs_ivp.env --seed 0
"""
from __future__ import annotations

from typing import Dict

from view_agent.envs._common.ivp_demo import _shell_command_to_response  # noqa: F401  (re-export for tests)
from view_agent.envs._common.ivp_env import InteractiveViewPlanning
from view_agent.envs._common.ivp_paper import _ANSWER_DESCRIPTION, PaperIVP
from view_agent.envs.habitat_gs._common.tool_mixin import HabitatGSToolMixin


class HabitatGSIVP(HabitatGSToolMixin, PaperIVP):
    """IVP on Habitat-GS with the ViewAgent interface (default; see ``ivp_paper``).

    Text from the public repo's ``view_suite/habitat_gs/gym_habitat_gs_tool_env.py``.
    """

    PAPER_ROUND_STEPS = True   # per-scene steps are awkward floats; the prompt shows 2 decimals

    def _paper_action_description(self) -> Dict[str, str]:
        t, r = self._paper_step_t(), self._paper_step_r()
        return {
            "move_forward": f"move forward on the ground plane by {t} meters.",
            "move_backward": f"move backward on the ground plane by {t} meters.",
            "move_left": f"strafe left on the ground plane by {t} meters.",
            "move_right": f"strafe right on the ground plane by {t} meters.",
            "move_up": f"move the camera up by {t} meters.",
            "move_down": f"move the camera down by {t} meters.",
            "turn_left": f"turn left by {r} degrees, about the vertical axis.",
            "turn_right": f"turn right by {r} degrees, about the vertical axis.",
            "look_up": f"tilt the camera up by {r} degrees (clamped to +/-{self.pitch_limit_deg}).",
            "look_down": f"tilt the camera down by {r} degrees (clamped to +/-{self.pitch_limit_deg}).",
            "answer": _ANSWER_DESCRIPTION,
        }

    def _paper_tool_instruction(self) -> str:
        instruction = self._paper_supported_actions()
        instruction += (
            "\n- The episode terminates immediately after calling answer(...).\n"
            "No further actions are allowed.\n"
        )
        instruction += (
            "\nCAMERA MODEL\n"
            "------------\n"
            "- Turning is about the vertical axis only, so the horizon stays level.\n"
            "- Forward/backward/left/right move along the ground plane; they are NOT\n"
            "  affected by how far up or down the camera is tilted.\n"
            "- There is no roll action: the camera never rotates about its view axis.\n"
        )
        if self.is_discrete:
            instruction += (
                "\nDISCRETE MODE\n"
                "-------------\n"
                f"- translation step: {float(self.step_translation):.2f} meters\n"
                f"- rotation step: {float(self.step_rotation_deg):.0f} degrees\n"
            )
        return instruction


class HabitatGSIVPStructured(HabitatGSToolMixin, InteractiveViewPlanning):
    """IVP on Habitat-GS with the structured observation protocol (``ivp_history`` harness)."""


__all__ = ["HabitatGSIVP", "HabitatGSIVPStructured"]


if __name__ == "__main__":
    from view_agent.envs._common.ivp_demo import run_ivp_demo

    raise SystemExit(run_ivp_demo(
        HabitatGSIVPStructured,
        default_jsonl="data/viewagent15k_habitat_gs/interactive_view_planning_test.jsonl",
        default_client_url_file="client_url_habitat_gs.txt",
        scene_label="Habitat-GS",
    ))
