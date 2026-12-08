"""Habitat-GS View-to-Path (V2P): initial + top-down + target view -> pick the action sequence.

Single-turn multiple choice; images are pre-rendered in the JSONL, so no render service
is needed. The class is a registry alias of the scene-agnostic :class:`View2Path`.

Play it yourself::

    python -m view_agent.envs.habitat_gs.habitat_gs_v2p.env
"""
from __future__ import annotations

from view_agent.envs._common.mcq_env import View2Path


class HabitatGSV2P(View2Path):
    """Identical behaviour to View2Path; distinct class for registry routing."""


__all__ = ["HabitatGSV2P"]


if __name__ == "__main__":
    from view_agent.envs._common.mcq_env import play_mcq

    play_mcq(HabitatGSV2P, default_jsonl="data/viewagent15k_habitat_gs/view_to_path_test.jsonl", tag="habitat_gs_v2p")
