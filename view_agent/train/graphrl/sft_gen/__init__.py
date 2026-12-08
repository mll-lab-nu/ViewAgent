"""Demonstration builders (SFT data from trajectory pools) and their registry.

Every algorithm reads a trajectory pool (``_common.pool``; built from an evaluation dump
or a verl rollout dump), writes a LLaMA-Factory dataset directory and reports stats.
The three fixed algorithms of the paper are one builder each plus flags:

  her            random K episodes; goal = the view at turn N-1, submit at turn N
  her_cur        the same with ``--bands`` (K split across short/medium/long)
  her_cur_graph  half her_cur, half ``graph`` (sibling goals from the scene's
                       union view graph), merged
  graph                graph goals only
  nemi            the original target, prefix cut at the closest turn, submit
  graph_nemi      near-miss with the prefix stitched from the prompt's union view graph
  scene_nemi      near-miss over the whole scene (any rollout x any target); borrowed prefixes
                       get target-agnostic reasoning, masks.json marks those spans

    python -m view_agent.train.graphrl.sft_gen <algorithm> --pool ... --jsonl ... --k 1024 --out ...
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class AlgorithmSpec:
    name: str
    module: str            # dotted module with a main()
    description: str
    extra_argv: tuple = () # arguments the registry adds for this variant


ALGORITHMS: dict[str, AlgorithmSpec] = {
    "her": AlgorithmSpec("her", "view_agent.train.graphrl.sft_gen.hindsight.build",
                               "random K episodes, goal = view at turn N-1 (HER-final)"),
    "her_cur": AlgorithmSpec("her_cur", "view_agent.train.graphrl.sft_gen.hindsight.build",
                                   "her with K split by band weights (--bands, default 80,10,10)"),
    "graph": AlgorithmSpec("graph", "view_agent.train.graphrl.sft_gen.graph.build",
                           "goals another trajectory of the scene reached; random draw; --bands",
                           ("--method", "graph", "--sibling-only", "--rank", "none", "--group-by", "scene", "--goal-cap", "8")),
    "nemi": AlgorithmSpec("nemi", "view_agent.train.graphrl.sft_gen.nearmiss.build",
                               "original target, prefix cut at the closest turn (<= 2 units), submit"),
    "graph_nemi": AlgorithmSpec("graph_nemi", "view_agent.train.graphrl.sft_gen.nearmiss.build",
                                     "near-miss whose prefix is a path in the prompt's union view graph (stitched rollouts)",
                                     ("--graph", "--stitch")),
    "scene_nemi": AlgorithmSpec("scene_nemi", "view_agent.train.graphrl.sft_gen.nearmiss.build",
                                     "near-miss over the scene: any rollout x any target it passed near; borrowed prefixes get "
                                     "target-agnostic reasoning (masks.json marks the spans)", ("--graph",)),
    "her_cur_graph": AlgorithmSpec("her_cur_graph", "view_agent.train.graphrl.sft_gen.__main__",
                                         "half her_cur + half graph, merged (the full method)"),
    "her_nemi_graph": AlgorithmSpec("her_nemi_graph", "view_agent.train.graphrl.sft_gen.relabel.build",
                                    "reach demos relabelled over the SCENE view graph of several RL rounds (--pools) + "
                                    "near-miss demos on stitched prefixes; reasoning rewritten by a Qwen server (--rewrite-url)"),
    "her_nemi": AlgorithmSpec("her_nemi", "view_agent.train.graphrl.sft_gen.relabel.build",
                              "the no-graph baseline of her_nemi_graph: random trajectory, random start/end turns", ("--no-graph",)),
}

__all__ = ["ALGORITHMS", "AlgorithmSpec"]
