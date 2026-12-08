"""GraphRL's agent loop: VAGEN main's ``GymLoop`` plus two things it does not have.

1. Episode cap. ``trainer.v1.graphrl.max_concurrent_episodes`` (per worker process; 0 or
   absent = unlimited). Validation hands every prompt x n to the workers at once (560 x 8 =
   4,480 episodes) and each turn asks the render service for a frame; uncapped, the
   service's admission queue overflowed, the env step failed and the episode ended with
   no submit -- half of an epoch-end validation was silently cut to 1-2 turns (2026-09-22).
2. Scripted demo replay. A dataset row with ``demo_responses`` -- or an env config with
   ``demo_mode: true`` whose ``jsonl_path`` rows carry ``demo_responses`` -- is replayed
   through the rollout path by :class:`ScriptedClient` instead of sampling (GraphRLTrainer's
   demo mode, the in-trainer SFT phase).

Both lived in VAGEN's dev/viewagent branch until the submodule was pinned to VAGEN main.
``agent_loop.yaml`` maps the dataset's ``gym_agent`` name to this class, and
``view_agent.train.graphrl.rl.main`` points ``agent_loop_config_path`` at it.

The client swap goes through a context variable rather than a copy of ``GymLoop.run``:
importing this module replaces the ``VerlClient`` name inside ``gym_loop`` with a factory
that builds a ``ScriptedClient`` only while a scripted episode's ``run`` is on the stack.
Each episode runs in its own asyncio task, so concurrent episodes cannot see each
other's script.
"""
from __future__ import annotations

import asyncio
import contextvars
import json
from typing import Any

from vagen.training.agent_loop import gym_loop as _gym_loop
from vagen.training.agent_loop.gym_loop import GymLoop
from vagen.training.agent_loop.verl_client import VerlClient
from view_agent.train.graphrl.rl.scripted_client import ScriptedClient

_SCRIPTED: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar(
    "graphrl_scripted_responses", default=None)
_DEMO_ROWS_CACHE: dict[str, list[dict]] = {}


def _client_factory(*args: Any, **kwargs: Any) -> VerlClient:
    responses = _SCRIPTED.get()
    if responses is None:
        return VerlClient(*args, **kwargs)
    return ScriptedClient(*args, responses=responses, **kwargs)


# Installed once per agent-loop worker process, when hydra instantiates GraphRLGymLoop.
_gym_loop.VerlClient = _client_factory


def scripted_responses(kwargs: dict) -> list[str] | None:
    """Scripted replies for a demonstration prompt, or None for an ordinary rollout.

    The row is the one the environment itself loads for this seed, so the replay and the
    observations cannot disagree.
    """
    if kwargs.get("demo_responses") is not None:
        return list(kwargs["demo_responses"])
    config = kwargs.get("config") or {}
    if not config.get("demo_mode"):
        return None
    path = str(config.get("jsonl_path", ""))
    if not path:
        return None
    rows = _DEMO_ROWS_CACHE.get(path)
    if rows is None:
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        _DEMO_ROWS_CACHE[path] = rows
    row = rows[int(kwargs["seed"]) % len(rows)]
    responses = row.get("demo_responses")
    if not responses:
        raise KeyError(f"demo_mode row {kwargs['seed']} of {path} has no demo_responses")
    return list(responses)


class GraphRLGymLoop(GymLoop):
    """``GymLoop`` with a per-worker episode cap and scripted demo replay."""

    _episode_sems: dict = {}   # (event loop id, size) -> Semaphore: asyncio primitives bind to one loop

    def _episode_slot(self) -> asyncio.Semaphore | None:
        try:
            size = int(self.config.trainer.v1.graphrl.get("max_concurrent_episodes", 0) or 0)
        except Exception:  # noqa: BLE001 -- section absent: no cap
            size = 0
        if size <= 0:
            return None
        key = (id(asyncio.get_running_loop()), size)
        sems = type(self)._episode_sems
        if key not in sems:
            sems[key] = asyncio.Semaphore(size)
        return sems[key]

    async def run(self, sampling_params: dict[str, Any], **kwargs):
        token = _SCRIPTED.set(scripted_responses(kwargs))
        try:
            sem = self._episode_slot()
            if sem is None:
                return await super().run(sampling_params, **kwargs)
            async with sem:
                return await super().run(sampling_params, **kwargs)
        finally:
            _SCRIPTED.reset(token)


__all__ = ["GraphRLGymLoop", "scripted_responses"]
