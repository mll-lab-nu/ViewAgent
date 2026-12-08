"""ScanNet Interactive View Planning (IVP).

The agent flies a camera around a live ScanNet scene to localise an unseen target view,
then submits a 6-DoF camera pose estimate. Multi-turn.

``ScanNetIVP`` (default) speaks the ViewAgent interface the released checkpoints were
trained on -- paper-era system prompt, ``<think>..</think><action>..</action>``,
``answer(...)``, per-turn ``format: ok`` + pose + view for the ``concat`` harness -- over
the current camera (the default action space, see ``ACTION_SPACE.md``).
``ScanNetIVPStructured`` is the self-contained-observation protocol of the
``ivp_history`` harness (``<answer>`` / graphrl / grail formats, ``submit(...)``).
The render service is required (``render_backend: client``); ``local`` and
``habitat`` render in-process from ``scannet_root``.

Run this file directly for an interactive viewer of the structured env (one key = one
turn = one render)::

    python -m view_agent.envs.scannet.scannet_ivp.env --seed 0
"""
from __future__ import annotations

from view_agent.envs._common.ivp_env import InteractiveViewPlanning
from view_agent.envs._common.ivp_paper import PaperIVP
from view_agent.envs.scannet._common.tool_mixin import ScanNetToolMixin
import view_agent.harness  # noqa: F401  registers the ivp_history harness for training rollouts


class ScanNetIVP(ScanNetToolMixin, PaperIVP):
    """IVP on ScanNet with the ViewAgent interface (default; see ``ivp_paper``)."""


class ScanNetIVPStructured(ScanNetToolMixin, InteractiveViewPlanning):
    """IVP on ScanNet with the structured observation protocol (``ivp_history`` harness)."""


__all__ = ["ScanNetIVP", "ScanNetIVPStructured"]


if __name__ == "__main__":
    from view_agent.envs._common.ivp_demo import run_ivp_demo

    raise SystemExit(run_ivp_demo(
        ScanNetIVPStructured,
        default_jsonl="data/viewagent15k_scannet/interactive_view_planning_test.jsonl",
        default_client_url_file="client_url.txt",
        scene_label="ScanNet",
    ))
