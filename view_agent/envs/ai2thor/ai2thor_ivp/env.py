"""AI2-THOR Interactive View Planning (IVP).

The agent flies a camera around a live AI2-THOR scene to localise an unseen target view,
then submits a 6-DoF camera pose estimate. Multi-turn.

``Ai2ThorIVP`` (default) speaks the ViewAgent interface (paper-era prompt,
``<think>..</think><action>..</action>``, ``answer(...)``, ``concat`` harness) over the
current camera; ``Ai2ThorIVPStructured`` is the ``ivp_history`` protocol. Scenes are
rendered on the fly by the AI2-THOR render service whose URL is read from
``client_url_ai2thor.txt``.

Run this file directly for an interactive viewer of the structured env (one key = one
turn = one render)::

    python -m view_agent.envs.ai2thor.ai2thor_ivp.env --seed 0
"""
from __future__ import annotations

from view_agent.envs._common.ivp_env import InteractiveViewPlanning
from view_agent.envs._common.ivp_paper import PaperIVP
from view_agent.envs.ai2thor._common.tool_mixin import Ai2ThorToolMixin, Ai2ThorZupToolMixin


class Ai2ThorIVP(Ai2ThorToolMixin, PaperIVP):
    """IVP on AI2-THOR with the ViewAgent interface (default; see ``ivp_paper``).

    The public repo's AI2-THOR prompt has the ScanNet layout and wording, so the
    ``PaperIVP`` defaults apply unchanged.
    """


class Ai2ThorIVPStructured(Ai2ThorToolMixin, InteractiveViewPlanning):
    """IVP on AI2-THOR with the structured observation protocol (``ivp_history`` harness)."""


class Ai2ThorZupIVP(Ai2ThorZupToolMixin, PaperIVP):
    """IVP on the Z-up AI2-THOR corpus (``examples/build_data_ai2thor``) with the ViewAgent interface.

    The camera, its pose readout and the success test are ScanNet's (``protocol: paper``
    gives the paper's protocol); only the renderer is AI2-THOR's, through the render service.
    """


__all__ = ["Ai2ThorIVP", "Ai2ThorIVPStructured", "Ai2ThorZupIVP"]


if __name__ == "__main__":
    from view_agent.envs._common.ivp_demo import run_ivp_demo

    raise SystemExit(run_ivp_demo(
        Ai2ThorIVPStructured,
        default_jsonl="data/viewagent15k_ai2thor/interactive_view_planning_test.jsonl",
        default_client_url_file="client_url_ai2thor.txt",
        scene_label="AI2-THOR",
    ))
