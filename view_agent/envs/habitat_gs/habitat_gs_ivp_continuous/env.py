"""Habitat-GS IVP with a continuous action space.

Same rows and scenes as :class:`HabitatGSIVP`; see
:mod:`view_agent.envs._common.ivp_continuous` for what the variant changes. The corpus has
a per-scene translation step, so the discrete space it replaces was not even uniform
across scenes; the magnitudes here are plain meters everywhere.
"""
from __future__ import annotations

from typing import Any, Dict

from view_agent.envs._common.ivp_continuous import continuous_ivp_config
from view_agent.envs.habitat_gs.habitat_gs_ivp.env import HabitatGSIVPStructured


class HabitatGSIVPContinuous(HabitatGSIVPStructured):
    """IVP on Habitat-GS whose navigation actions take a magnitude."""

    def __init__(self, env_config: Dict[str, Any]):
        super().__init__(continuous_ivp_config(env_config))


__all__ = ["HabitatGSIVPContinuous"]
