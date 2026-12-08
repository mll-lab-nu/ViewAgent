"""ViewAgent context policies (VAGEN harnesses).

A harness owns the agent/environment loop: it decides what the model sees each turn.
P2V and V2P are single-turn and use VAGEN's built-in ``no_concat``. IVP uses
:class:`IVPHistoryHarness`: a fresh ``[system, user]`` pair every turn, with the previous
views, poses and actions appended to the user message.

Importing this package registers ``ivp_history`` with VAGEN, so a config can say
``harness: ivp_history``; the import path ``view_agent.harness.ivp_harness:IVPHistoryHarness``
works without the import (VAGEN resolves it itself).
"""
from vagen.harness import register_harness

from view_agent.harness.ivp_harness import IVPHistoryHarness

register_harness("ivp_history")(IVPHistoryHarness)

__all__ = ["IVPHistoryHarness"]
