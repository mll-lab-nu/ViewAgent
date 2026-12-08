"""ViewAgent environments and their registry.

Three corpora (ScanNet, AI2-THOR, Habitat-GS), three tasks each:

    P2V  Path-to-View            single-turn MCQ   ``<corpus>_p2v``
    V2P  View-to-Path            single-turn MCQ   ``<corpus>_v2p``
    IVP  Interactive View Planning  multi-turn tool use  ``<corpus>_ivp``

plus MindCube (``mindcube``), the external spatial-QA task of the downstream-initialization
experiment (paper Table 7).

``ENV_REGISTRY`` maps a registry name to a dotted class path. Training reaches these
through VAGEN's Hydra ``env_registry`` node (``+env_registry.<Name>=<path>``);
evaluation through :func:`register_with_vagen`, which loads the classes into VAGEN's
runtime registry.
"""
from __future__ import annotations

import importlib
from typing import Dict, Type

ENV_REGISTRY: Dict[str, str] = {
    # --- ScanNet ---
    "ScanNetP2V": "view_agent.envs.scannet.scannet_p2v.env.ScanNetP2V",
    "ScanNetV2P": "view_agent.envs.scannet.scannet_v2p.env.ScanNetV2P",
    "ScanNetIVP": "view_agent.envs.scannet.scannet_ivp.env.ScanNetIVP",
    "ScanNetIVPStructured": "view_agent.envs.scannet.scannet_ivp.env.ScanNetIVPStructured",   # ivp_history protocol
    "ScanNetIVPContinuous": "view_agent.envs.scannet.scannet_ivp_continuous.env.ScanNetIVPContinuous",
    # --- AI2-THOR ---
    "Ai2ThorP2V": "view_agent.envs.ai2thor.ai2thor_p2v.env.Ai2ThorP2V",
    "Ai2ThorV2P": "view_agent.envs.ai2thor.ai2thor_v2p.env.Ai2ThorV2P",
    "Ai2ThorIVP": "view_agent.envs.ai2thor.ai2thor_ivp.env.Ai2ThorIVP",
    "Ai2ThorIVPStructured": "view_agent.envs.ai2thor.ai2thor_ivp.env.Ai2ThorIVPStructured",
    "Ai2ThorIVPContinuous": "view_agent.envs.ai2thor.ai2thor_ivp_continuous.env.Ai2ThorIVPContinuous",
    "Ai2ThorZupIVP": "view_agent.envs.ai2thor.ai2thor_ivp.env.Ai2ThorZupIVP",   # Z-up corpus (examples/build_data_ai2thor)
    # --- Habitat-GS ---
    "HabitatGSP2V": "view_agent.envs.habitat_gs.habitat_gs_p2v.env.HabitatGSP2V",
    "HabitatGSV2P": "view_agent.envs.habitat_gs.habitat_gs_v2p.env.HabitatGSV2P",
    "HabitatGSIVP": "view_agent.envs.habitat_gs.habitat_gs_ivp.env.HabitatGSIVP",
    "HabitatGSIVPStructured": "view_agent.envs.habitat_gs.habitat_gs_ivp.env.HabitatGSIVPStructured",
    "HabitatGSIVPContinuous": "view_agent.envs.habitat_gs.habitat_gs_ivp_continuous.env.HabitatGSIVPContinuous",
    # --- downstream tasks (paper Table 7 / App. D.2) ---
    "MindCube": "view_agent.envs.mindcube.env.MindCube",
}

def all_env_paths() -> Dict[str, str]:
    """Registry names -> dotted class paths."""
    return dict(ENV_REGISTRY)


def get_env_cls(name: str) -> Type:
    """Import and return the environment class registered under ``name``."""
    paths = all_env_paths()
    if name not in paths:
        raise KeyError(f"Unknown env: {name}. Available: {sorted(paths)}")
    module_path, class_name = paths[name].rsplit(".", 1)
    return getattr(importlib.import_module(module_path), class_name)


def hydra_overrides() -> list[str]:
    """``+env_registry.<Name>=<path>`` arguments for a VAGEN training launch."""
    return [f"+env_registry.{name}={path}" for name, path in all_env_paths().items()]


def register_with_vagen() -> None:
    """Load every ViewAgent env into VAGEN's runtime registry (used by evaluation)."""
    from vagen.envs import register_env

    for name in all_env_paths():
        register_env(name, get_env_cls(name))


__all__ = [
    "ENV_REGISTRY",
    "all_env_paths",
    "get_env_cls",
    "hydra_overrides",
    "register_with_vagen",
]
