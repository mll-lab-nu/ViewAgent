"""Downstream GRPO from a start checkpoint (paper Table 7 / App. D.2): single-turn P2V + V2P or MindCube.

``splits``     held-out validation slices of the train splits (scene / image-group disjoint), committed in splits/
``env_yamls``  the VAGEN env-spec yamls of a run (train rows + held-out slice)
``configs/``   VGD-controller configs: one GRPO stage (final_rl) with the paper's hyperparameters, plateau stop
"""
