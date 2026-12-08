"""AI2-THOR Path-to-View (P2V): initial view + action sequence -> pick the resulting view.

Single-turn multiple choice; images are pre-rendered in the JSONL, so no render service
is needed. The class is a registry alias of the scene-agnostic :class:`Path2View`.

Play it yourself::

    python -m view_agent.envs.ai2thor.ai2thor_p2v.env
"""
from __future__ import annotations

from view_agent.envs._common.mcq_env import Path2View


class Ai2ThorP2V(Path2View):
    """Identical behaviour to Path2View; distinct class for registry routing."""


__all__ = ["Ai2ThorP2V"]


if __name__ == "__main__":
    from view_agent.envs._common.mcq_env import play_mcq

    play_mcq(Ai2ThorP2V, default_jsonl="data/viewagent15k_ai2thor/path_to_view_test.jsonl", tag="ai2thor_p2v")
