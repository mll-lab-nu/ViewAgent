"""Corpus row schema: the action-space fields stored in the task rows.

Every P2V / V2P / IVP row of a corpus declares, in its ``meta``, the action space it was
generated in. Rows of the default action space carry::

    "ground_plane_movement": true,
    "action_space_version": "ground_plane_v1"

(the rows of the perturb recipe also carry ``action_space_version`` at the top level). These
keys and values are part of the stored data format: the corpora, their archives and the
training rows behind the released checkpoints contain them, so the generators write exactly
these values and the environments and validators compare against them. Rows of the legacy
camera-local corpora carry ``"ground_plane_movement": false`` or no flag. An environment
reports the same two fields in its reset info.
"""
from __future__ import annotations

#: ``meta`` key; ``true`` declares the default action space.
MOVEMENT_FLAG_KEY = "ground_plane_movement"
#: ``meta`` (and row) key naming the action-space version.
ACTION_SPACE_VERSION_KEY = "action_space_version"
#: ``action_space_version`` of the default action space.
DEFAULT_ACTION_SPACE_VERSION = "ground_plane_v1"
#: ``action_space_version`` an environment reports when it runs the legacy camera-local mode.
LEGACY_ACTION_SPACE_VERSION = "legacy_v1"

__all__ = ["ACTION_SPACE_VERSION_KEY", "DEFAULT_ACTION_SPACE_VERSION", "LEGACY_ACTION_SPACE_VERSION",
           "MOVEMENT_FLAG_KEY"]
