"""AI2-THOR IVP with a continuous action space.

Same rows and scenes as :class:`Ai2ThorIVP`; see
:mod:`view_agent.envs._common.ivp_continuous` for what the variant changes.
"""
from __future__ import annotations

from typing import Any, Dict

from view_agent.envs._common.ivp_continuous import continuous_ivp_config
from view_agent.envs.ai2thor.ai2thor_ivp.env import Ai2ThorIVPStructured


class Ai2ThorIVPContinuous(Ai2ThorIVPStructured):
    """IVP on AI2-THOR whose navigation actions take a magnitude."""

    def __init__(self, env_config: Dict[str, Any]):
        super().__init__(continuous_ivp_config(env_config))


__all__ = ["Ai2ThorIVPContinuous"]
