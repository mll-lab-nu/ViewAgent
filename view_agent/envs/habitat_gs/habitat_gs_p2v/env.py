"""Habitat-GS Path-to-View (P2V): initial view + action sequence -> pick the resulting view.

Single-turn multiple choice; images are pre-rendered in the JSONL, so no render service
is needed. The class is a registry alias of the scene-agnostic :class:`Path2View`.

Play it yourself::

    python -m view_agent.envs.habitat_gs.habitat_gs_p2v.env
"""
from __future__ import annotations

from view_agent.envs._common.mcq_env import Path2View


class HabitatGSP2V(Path2View):
    """Identical behaviour to Path2View; distinct class for registry routing."""


__all__ = ["HabitatGSP2V"]


if __name__ == "__main__":
    from view_agent.envs._common.mcq_env import play_mcq

    play_mcq(HabitatGSP2V, default_jsonl="data/viewagent15k_habitat_gs/path_to_view_test.jsonl", tag="habitat_gs_p2v")
