"""AI2-THOR View-to-Path (V2P): initial + top-down + target view -> pick the action sequence.

Single-turn multiple choice; images are pre-rendered in the JSONL, so no render service
is needed. The class is a registry alias of the scene-agnostic :class:`View2Path`.

Play it yourself::

    python -m view_agent.envs.ai2thor.ai2thor_v2p.env
"""
from __future__ import annotations

from view_agent.envs._common.mcq_env import View2Path


class Ai2ThorV2P(View2Path):
    """Identical behaviour to View2Path; distinct class for registry routing."""


__all__ = ["Ai2ThorV2P"]


if __name__ == "__main__":
    from view_agent.envs._common.mcq_env import play_mcq

    play_mcq(Ai2ThorV2P, default_jsonl="data/viewagent15k_ai2thor/view_to_path_test.jsonl", tag="ai2thor_v2p")
