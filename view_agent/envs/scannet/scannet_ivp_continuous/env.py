"""ScanNet IVP with a continuous action space.

Same task, same scenes and the same dataset rows as :class:`ScanNetIVP`; only the control
interface changes. See :mod:`view_agent.envs._common.ivp_continuous` for what the variant
turns on and why. A separate environment rather than a flag on ScanNetIVP so the two
action spaces never share a tag: they produce different rollouts for the same rows and the
comparison is only worth anything if it stays separable.
"""
from __future__ import annotations

from typing import Any, Dict

from view_agent.envs._common.ivp_continuous import continuous_ivp_config
from view_agent.envs.scannet.scannet_ivp.env import ScanNetIVPStructured


class ScanNetIVPContinuous(ScanNetIVPStructured):
    """IVP on ScanNet whose navigation actions take a magnitude."""

    def __init__(self, env_config: Dict[str, Any]):
        super().__init__(continuous_ivp_config(env_config))


__all__ = ["ScanNetIVPContinuous"]
