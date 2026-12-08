"""ScanNet View-to-Path (V2P): initial + top-down + target view -> pick the action sequence.

Single-turn multiple choice; images are pre-rendered in the JSONL, so no render service
is needed. The class is a registry alias of the scene-agnostic :class:`View2Path`.

Play it yourself::

    python -m view_agent.envs.scannet.scannet_v2p.env
"""
from __future__ import annotations

from view_agent.envs._common.mcq_env import View2Path


class ScanNetV2P(View2Path):
    """Identical behaviour to View2Path; distinct class for registry routing."""


__all__ = ["ScanNetV2P"]


if __name__ == "__main__":
    from view_agent.envs._common.mcq_env import play_mcq

    play_mcq(ScanNetV2P, default_jsonl="data/viewagent15k_scannet/view_to_path_test.jsonl", tag="scannet_v2p")
