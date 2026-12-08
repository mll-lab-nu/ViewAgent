"""GraphRL training entrypoint: ``python -m view_agent.train.graphrl.rl.main <hydra overrides>``.

A drop-in for ``python -m vagen.training.main`` (same hydra config, same overrides) that
runs VAGEN main with GraphRL's pieces swapped in, without patching VAGEN itself:

- the V1 trainer is :class:`~view_agent.train.graphrl.rl.trainer.GraphRLTrainer` instead of
  ``VagenPPOTrainerColocateAsync`` (VAGEN's dev/viewagent branch did this with
  ``trainer.v1.trainer_class``);
- the agent loop is :class:`~view_agent.train.graphrl.rl.agent_loop.GraphRLGymLoop`
  (episode cap + scripted demo replay): ``agent_loop_config_path`` is pointed at
  ``agent_loop.yaml`` next to this file.

``vagen.training.main.run_ppo`` accepts a ``task_runner_class``; the runner below is a
``TaskRunnerV1`` whose ``run`` -- executing inside the Ray actor, the process that builds
the trainer -- rebinds the trainer name that ``TaskRunnerV1.run`` imports.
GraphRL options stay under ``+trainer.v1.graphrl.*``.
"""
from __future__ import annotations

import os

import ray
from omegaconf import OmegaConf, open_dict

import vagen.training.main as vagen_main

AGENT_LOOP_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent_loop.yaml")
_AGENT_LOOP_KEY = "actor_rollout_ref.rollout.agent.agent_loop_config_path"


class GraphRLTaskRunnerV1(vagen_main.TaskRunnerV1):
    """``TaskRunnerV1`` that builds ``GraphRLTrainer``."""

    def run(self, config):
        import vagen.training.trainer.v1 as vagen_v1
        from view_agent.train.graphrl.rl.trainer import GraphRLTrainer

        original = vagen_v1.VagenPPOTrainerColocateAsync
        vagen_v1.VagenPPOTrainerColocateAsync = GraphRLTrainer
        try:
            return super().run(config)
        finally:
            vagen_v1.VagenPPOTrainerColocateAsync = original


def _use_graphrl_agent_loop(config) -> None:
    current = OmegaConf.select(config, _AGENT_LOOP_KEY)
    if current and os.path.abspath(str(current)) == AGENT_LOOP_CONFIG:
        return
    if current and not str(current).endswith("vagen/configs/agent_v2.yaml"):
        raise ValueError(f"{_AGENT_LOOP_KEY}={current}: GraphRL needs {AGENT_LOOP_CONFIG} "
                         "(or VAGEN's agent_v2.yaml, which this entrypoint replaces)")
    with open_dict(config):
        OmegaConf.update(config, _AGENT_LOOP_KEY, AGENT_LOOP_CONFIG, force_add=True)
    print(f"[graphrl] {_AGENT_LOOP_KEY}={AGENT_LOOP_CONFIG}")


_vagen_run_ppo = vagen_main.run_ppo


def run_ppo(config, task_runner_class=None) -> None:
    if not bool(config.trainer.get("use_v1", False)):
        raise ValueError("GraphRL runs on VAGEN's V1 trainer: set trainer.use_v1=True")
    _use_graphrl_agent_loop(config)
    if task_runner_class is None:
        task_runner_class = ray.remote(num_cpus=1)(GraphRLTaskRunnerV1)
    return _vagen_run_ppo(config, task_runner_class=task_runner_class)


def main() -> None:
    # vagen_main.main is the hydra-decorated entry (config resolved relative to VAGEN's
    # module, overrides from sys.argv); it calls the module-level run_ppo at the end.
    vagen_main.run_ppo = run_ppo
    vagen_main.main()


if __name__ == "__main__":
    main()
