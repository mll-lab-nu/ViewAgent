"""Everything the three corpora share.

Layering, bottom up::

    ViewEnv            vagen.envs.GymImageEnv + image resize / obs assembly
    RenderEnv          + a Renderer (hook: _make_renderer)
    ToolEnv            + camera-control vocabulary (hooks: _make_manipulator, prose)
    ProxyToolEnv       + the multi-turn pose-estimation task
    InteractiveViewPlanning  + the IVP observation protocol

    McqEnv -> Path2View / View2Path   single-turn MCQ, no renderer

A corpus contributes a ``ViewManipulator``, a ``Renderer`` and a small mixin with the
prose hooks; its task modules are then one-line subclasses.

Attribute access is lazy on purpose: the render service imports
``view_agent.envs._common.service`` from a Python 3.9 interpreter without VAGEN, and an
eager import here would drag in the environment classes (Python 3.10 syntax, ``vagen``).
"""
from __future__ import annotations

import importlib

_EXPORTS = {
    "ViewEnv": "view_agent.envs._common.base",
    "ExplorationFrame": "view_agent.envs._common.ivp_env",
    "InteractiveViewPlanning": "view_agent.envs._common.ivp_env",
    "ACTION_NAMES": "view_agent.envs._common.manipulator",
    "KEYMAP": "view_agent.envs._common.manipulator",
    "ViewManipulator": "view_agent.envs._common.manipulator",
    "McqEnv": "view_agent.envs._common.mcq_env",
    "Path2View": "view_agent.envs._common.mcq_env",
    "View2Path": "view_agent.envs._common.mcq_env",
    "play_mcq": "view_agent.envs._common.mcq_env",
    "ProxyToolEnv": "view_agent.envs._common.proxy_tool_env",
    "RenderEnv": "view_agent.envs._common.render_env",
    "RemoteRenderer": "view_agent.envs._common.renderer",
    "Renderer": "view_agent.envs._common.renderer",
    "ToolEnv": "view_agent.envs._common.tool_env",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'view_agent.envs._common' has no attribute {name!r}")
    return getattr(importlib.import_module(module), name)
