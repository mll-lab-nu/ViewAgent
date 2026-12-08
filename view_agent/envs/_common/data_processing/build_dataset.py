"""One command that builds the P2V / V2P / IVP data for one corpus.

    python -m view_agent.envs._common.data_processing.build_dataset \
        --corpus ai2thor --src_root data/<source corpus> --out_root data/<new corpus>

This is the whole generation pipeline, and it is the same code path used to build
the released benchmark.  Everything it needs is passed on the command line or read
from environment variables listed under "Assets" below -- it holds no keys, hosts
or account-specific paths.

What it does, per scene, in three stages:

  pairs    simulate a walk through the scene, sample pairs of frames along it,
           and keep a pair when the greedy planner (paper Alg. 2) reaches the
           second frame from the first in `--plan_len_min .. --plan_len_max`
           primitive actions.  Both views are rendered here.
  options  render the three distractors for each kept pair and write one row per
           task.  The ground-truth action sequence is the plan; the distractors
           are perturbations of it.
  merge    concatenate per-scene shards into
           {interactive_view_planning,path_to_view,view_to_path}_{split}.jsonl

Stages are resumable: each scene writes a shard, and a re-run skips shards that
already exist, so an interrupted build continues where it stopped.

Difficulty.  Bands are reported by the unified view distance
d = sqrt((position offset / translation step)^2 + (rotation offset / rotation step)^2),
but d is an outcome, not a knob, so the row pool is drawn stratified by plan
length (`--plan_len_min/--plan_len_max`) and banded afterwards by
`view_agent.eval.band_by_distance`.

Source corpus.  `--src_root` supplies, per scene, the train/dev/test assignment,
the top-down reference image with its pose and intrinsics, the camera intrinsics
and the translation step.  Keeping them fixed is what makes a rebuild comparable
with the released data and keeps the splits scene-disjoint.  Top-down references
in the released corpora went through a manual pass
(`view_agent.envs.habitat_gs._common.data_processing.review_top_down`) to drop
views that show nothing usable; reusing the source corpus inherits that review
rather than repeating it.

Assets each corpus needs (set before running):
  ai2thor      AI2-THOR / ProcTHOR houses; the renderer runs in-process.
  habitat_gs   HABITAT_GS_SOURCE_ROOT -> the Gaussian-splat scene corpus.
  scannet      SCANNET_SCANS -> ScanNet `scans/` with <scene>_vh_clean.ply, and
               SCANNET_WALK_POINTS -> per-scene released camera positions.

Optional post-processing, in this order, both operating on an already-built
corpus:
  filter_degenerate     drops samples whose initial view already satisfies the
                        success criterion (geometric, no model involved).
  filter_low_semantic   asks a multimodal model to drop samples whose initial or
                        target view carries no localizable content (a blank wall,
                        a bare floor).  Needs an API key in the environment; see
                        that module's own docstring.
"""
from __future__ import annotations

import sys

from view_agent.envs._common.data_processing.generate_view_pairs import main

if __name__ == "__main__":
    sys.exit(main())
