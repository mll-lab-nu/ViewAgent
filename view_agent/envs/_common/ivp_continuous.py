"""The continuous-action variant of IVP, shared by the three corpora.

The discrete task moves one fixed step per action (0.5 m / 30 deg on ScanNet and
AI2-THOR, a per-scene step on Habitat-GS), so a target is reached by repeating unit moves
and the camera only ever visits a lattice. Here every navigation action carries its own
magnitude -- ``move_forward(1.3)`` in meters, ``turn_left(47)`` in whole degrees from 1 to
90 -- so the agent has to read a distance and an angle off the images instead of counting
steps, and coming about costs more than one action.

Two settings have to travel with the magnitudes, which is why they live here rather than
in three env classes:

``is_snap_every_step=False``
    In the default action space every discrete rotation is already a multiple of the 30 deg
    step, so rounding to that grid is a no-op and the discrete envs leave it on. Here it
    would quantise ``turn_left(47)`` straight back onto the grid.

``state_success_threshold=False``
    Now the default for every IVP environment, discrete included, so this variant no longer
    differs from the discrete one in what it says about scoring.
"""
from __future__ import annotations

from typing import Any, Dict

#: Applied under whatever the caller passes, so an explicit env config still wins --
#: except for ``continuous_actions``, which defines the variant.
CONTINUOUS_IVP_DEFAULTS: Dict[str, Any] = {
    "is_discrete": False,
    "is_snap_every_step": False,
    "state_success_threshold": False,
}


def continuous_ivp_config(env_config: Dict[str, Any]) -> Dict[str, Any]:
    """The caller's env config with the continuous-action variant applied."""
    return {**CONTINUOUS_IVP_DEFAULTS, **env_config, "continuous_actions": True}


__all__ = ["CONTINUOUS_IVP_DEFAULTS", "continuous_ivp_config"]
