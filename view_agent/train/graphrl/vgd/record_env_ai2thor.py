"""``RecordingAi2ThorZupIVP``: the AI2-THOR IVP environment (the Z-up corpus of ``examples/build_data_ai2thor``) that also
logs its episodes for View Graph Distillation -- ``record_env.RecordingScanNetIVP`` on AI2-THOR.

The model sees exactly ``Ai2ThorZupIVP`` (ScanNet's camera and default action space in the Z-up world,
renders from an AI2-THOR render service); the episode records and frames follow ``record_env``.

Register for VAGEN with
``+env_registry.Ai2ThorZupIVPRecord=view_agent.train.graphrl.vgd.record_env_ai2thor.RecordingAi2ThorZupIVP``
(``configs/ai2thor_main_method.yaml`` passes it through ``rl.extra``).
"""
from __future__ import annotations

from typing import Any, Dict

from view_agent.envs.ai2thor.ai2thor_ivp.env import Ai2ThorZupIVP
from view_agent.train.graphrl.vgd.record_env import RecordingMixin


class RecordingAi2ThorZupIVP(RecordingMixin, Ai2ThorZupIVP):
    """``Ai2ThorZupIVP`` + episode records for View Graph Distillation."""

    def __init__(self, env_config: Dict[str, Any]):
        super().__init__(env_config)
        self._vgd_init(env_config)


__all__ = ["RecordingAi2ThorZupIVP"]
