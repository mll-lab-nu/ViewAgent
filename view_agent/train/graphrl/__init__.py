"""GraphRL: hindsight demonstration construction, LLaMA-Factory SFT, and the verl-side
rl -> sft -> rl loop for the interactive view planning task.

  sft_gen/   demonstration builders (hindsight, graph, nearmiss; _common shared parts)
  sft/       LLaMA-Factory SFT config and launchers
  rl/        GraphRLTrainer (verl V1), demo export, phase launcher, loop driver
  eval/      pass@k tables, behaviour diagnostics, HTML viewer, spot checks
  collect/   pass@8 collection of the base model (D0) and evaluation runs
"""
