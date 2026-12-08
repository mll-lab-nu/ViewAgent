# GraphRL

Hindsight demonstration construction, SFT, and the verl-side `rl -> sft -> rl` loop for
interactive view planning (ScanNet). Layout mirrors `VAGEN/vagen`:

```
graphrl/
  sft_gen/            demonstration builders (SFT data from trajectory pools)
    _common/          pool schema + converters (eval dump, verl rollout dump -> frame cache
                      paths), render_pool (fill missing frames, concurrent), planner
                      distances (nav), union view graph, prompt encoding, LF export
    hindsight/        goal = own view at turn N-1, submit at N; --bands = curriculum
    graph/            goals other trajectories reached (scene-level union graph)
    nearmiss/         original target, prefix cut at the closest turn, submit
    templates/        Qwen-generated reasoning banks for the submit turn (prev/here/near)
    mix.py            merge builder outputs; __main__.py: `python -m ...sft_gen <algo>`
  sft/                LLaMA-Factory config + launcher (lf_sft.yaml, launch_sft.sh)
  rl/                 GraphRLTrainer (verl V1): degenerate-group filter + replay bank,
                      demo mode (advantage +1 = NLL), pass@1/pass@8 cadence; demos.py
                      (pool -> demos.jsonl with rendered goals), run_rl.sh, loop.sh
  eval/               pass_at_k, diag_eval, diag_reach, viewer, spotcheck
  collect/            D0 collection (base model pass@8) and eval-split pass@8 runs
```

Pipeline of the earlier IVP recipes (their one-click launchers are not part of this release):

1. `collect_d0.sh`      pass@8 rollouts of the base model on half the train scenes -> pool
2. `build_sft_data.sh`  `<algorithm>` -> LLaMA-Factory dataset (+ viewer page)
3. `sft.sh`             LLaMA-Factory full SFT on the 8-GPU box
4. `eval_pass8.sh`      pass@8 on the eval split (strict rule), pools + diagnostics
5. `rl_loop.sh`         rl epoch -> demos (bands stage) -> in-trainer SFT -> ... -> rl
   `rl_epoch.sh`        pipeline B: one epoch, pool over the frame cache, then 2-4 on it

Frames: `view_agent/envs/_common/frame_cache.py`. With `config.frame_cache` (set by
`rl/make_configs.py`) the environments store each rendered current view once per (scene, pose);
pools from RL dumps point at those files, nothing is re-rendered per trajectory.
Box layout (8 x 80 GB: one 80-worker render service across all GPUs, ~10 GB per card, 70 GB for
training) and machine setup: `docs/TRAINING_SETUP.md`.

Fixed algorithms (paper): `her`, `her_cur` (bands 80/10/10 -> 10/80/10 ->
10/10/80), `her_cur_graph` (the full method). `graph`, `nemi` and `graph_nemi` are variants; graph_nemi is the candidate full method.
