# Build the ScanNet corpus

ViewSuite-5K rebuilt to the paper's construction recipe (App. A.3 / Table 9) in the default setting: Habitat-Sim mesh
renders at a native 256 x 256 (intrinsics = the paper's 512 px K x 0.5, same field of view), the default action
space (move forward / backward / left / right, up / down along world Z, yaw, pitch within +-60 deg, no roll;
0.5 m / 30 deg steps with snapping). Every pair gives a Path-to-View, a View-to-Path and an Interactive View
Planning row. This is the data of every ScanNet experiment (`eval_zero_shot`, `eval_checkpoint`, `scannet_main_method`, `downstream_grpo`).

| | |
|---|---|
| Paper | App. A.3, Table 9 (construction), Table 1 / Sec. 2 (the three tasks) |
| Output | `data/scannet_first_build` (first build) and `data/scannet` (`SCANNET_CORPUS`; canonical options: training and every evaluation); `{path_to_view,view_to_path,interactive_view_planning}_{train,dev,test}.jsonl`, per-scene images, `dataset_manifest.json`, `validation.json` |
| Size | 3,419 / 378 / 530 pairs (train / dev / test), 193 / 22 / 29 scenes (ViewSuite-5K's scene split) |
| Hardware / time (ours) | 4-5 GPUs with Habitat-Sim: pairs 6 min (50 workers), canonical options 6 min, full re-render check 18 min |
| Software | the Habitat-Sim env of `scripts/install_service.sh scannet` (`HABITAT_PY`) for rendering steps; the repo env otherwise |

## Steps

```bash
export HABITAT_PY=<python of the habitat env>
bash examples/build_data_scannet/run.sh rerender      # released ViewSuite-15K (Open3D) -> Habitat re-render (needs the ScanNet render service)
bash examples/build_data_scannet/run.sh walk_points   # per-scene camera positions of that corpus
bash examples/build_data_scannet/run.sh pairs         # -> data/scannet_first_build
bash examples/build_data_scannet/run.sh reoptions     # -> data/scannet (hard-linked copy, new P2V / V2P options)
bash examples/build_data_scannet/run.sh validate      # validation.json + option_bias.json in the canonical corpus
```

1. **rerender** (`view_agent/envs/scannet/_common/data_processing/regen_viewsuite_habitat.py --stage base`): every
   image of the released ViewSuite-15K (default `data/viewagent15k_scannet_open3d`) re-rendered by Habitat-Sim at its
   own camera -> `data/viewagent15k_scannet_habitat`. Its scene split, reviewed top-down views and per-scene counts
   are what the new corpus keeps.
2. **walk_points** (`build_walk_points.py`): the camera positions of that corpus per scene (`SCANNET_WALK_POINTS`).
   The simulated capture walks move between them (raw ScanNet `.sens` poses are not part of the release).
3. **pairs** (`generate_view_pairs --corpus scannet --profile paper`): capture walks, frame pairs with the
   paper's gap mixture (0.3 / 0.5 / 0.2), target snapping on the lattice anchored at the initial pose (rotations
   first, <= 12 rotation / 10 translation steps per axis), pair filters (not the initial pose, not inside the
   0.5 m / 30 deg threshold, plan length 2-10), image filters (void > 0.7 by depth, pixel std < 10), three
   perturbation distractors per pair (ceil(0.3 l) positions, replace / remove / insert 0.6 / 0.2 / 0.2), rows.
4. **reoptions** (`--stage reoptions`): the first build's V2P options gave the answer away by their text (a logistic
   model of option features picked it 95.8% of the time). Every option is redrawn as a canonical plan, exchangeable
   with the answer; pairs, answers, IVP rows and all initial / target / top-down images stay byte-identical.
5. **validate** (`validate_corpus --canonical_options --render_sample -1`; `option_bias_check`): schema, replay of
   every ground truth and option from the stored initial camera, paper filters, canonical options, scene split, and
   a pixel comparison of every stored image with a fresh render. Then the text-only shortcut battery.

## Expected result (our build)

- `validation.json`: ok, every IVP ground truth and every option replays to its stored pose; 21,879 / 21,879 stored
  images re-render bit-identically.
- Test split: 530 pairs; the evaluation tables (`view_agent.eval.paper_table`) split them into Short / Long (unified
  view distance d < 3 / >= 3) = 187 / 343, as the paper (the build's own statistics count 188 / 342).
- Option-bias battery on the canonical corpus (chance 25%, gate 30%): every text rule 21-31%; over the gate:
  dev `longest` 30.7%, `learned` 35.7% (dev) / 31.3% (test). The residual comes from the render gates rejecting
  long-translation distractors more often. The first build had `typical_bigram` 84-88% and `learned` 96-98%.

Known differences from the paper: frames are interpolations between released cameras, not video frames (distances
were calibrated on 24 scenes: d mean 3.64 vs the release's 3.83); no roll actions; up / down move along world Z.

## The 50K corpus (scaling studies)

The paper's construction yields about 55K view pairs over the released scenes; within each scene the pairs were split
1:10 into ViewSuite-5K (the benchmark above) and ViewSuite-50K, reserved for scaling studies (paper Sec. 2.2,
App. A.1). No experiment of the paper trains or evaluates on it. `run_50k.sh` builds the 50K part on the benchmark's
recipe, next to the benchmark and without touching it:

| | |
|---|---|
| Output | `data/scannet_50k` (`SCANNET_50K`): the three task files per split, images, `scene_plan.json`, `dataset_manifest.json`, `validation.json`, `option_bias.json`, `overlap.json`, `SHA256SUMS` |
| Size | 50,390 pairs: train / dev / test 41,310 / 3,780 / 5,300, each a P2V, a V2P and an IVP row (151,170 task instances; with the benchmark 54,717 pairs and 164,151 instances); 232 / 22 / 29 scenes; 252,233 images, 19.8 GB |
| Scenes | 283: the benchmark's 244 with its scene split, plus the 39 released scenes outside it (training). Three released scenes ship no sample, hence no camera to walk between, and are left out |
| Pairs per scene | 10 x the benchmark's; for the 39 added scenes 10 x their released samples |
| Differences from the benchmark run | seed 1 instead of 0, 20 simulated capture walks per scene instead of 2 (the same number of pairs per walk), no pair identical to a benchmark pair (`--exclude_corpus`); P2V / V2P distractors drawn from this corpus's own answers |
| Hardware / time (ours) | 5 GPUs with Habitat-Sim, shared with other jobs; 6 workers (10 for 12 min): pairs 72 min, canonical options 42 min (4 min of it the distractor sampler over 50,390 answers), validation with a 10,000-image re-render 23 min |

```bash
bash examples/build_data_scannet/run_50k.sh check       # 3 benchmark scenes regenerated: rows and images equal the first build's
bash examples/build_data_scannet/run_50k.sh plan        # scene_plan.json: 283 scenes, 50,390 pairs
bash examples/build_data_scannet/run_50k.sh scenes      # pairs, distractors, rows; merge
bash examples/build_data_scannet/run_50k.sh reoptions   # canonical, exchangeable P2V / V2P options
bash examples/build_data_scannet/run_50k.sh validate    # validation.json (re-render of RENDER_SAMPLE images) + option bias
bash examples/build_data_scannet/run_50k.sh overlap     # overlap.json: repeats of benchmark pairs
bash examples/build_data_scannet/run_50k.sh checksums   # SHA256SUMS
```

## Expected result (50K corpus, our build)

- `validation.json`: ok; every ground truth and every option replays to its stored pose (251,950 sequences), the scene
  split equals the plan's, 10,000 / 10,000 sampled stored images re-render bit-identically.
- No pair equals a benchmark pair; 57 (0.1%) have both cameras within 0.25 m / 15 deg of one (`overlap.json`).
- Unified view distance d mean 3.647 / 3.670 / 3.605 (train / dev / test; benchmark 3.660 / 3.662 / 3.603), Short
  (d < 3) 36.5% / 35.6% / 37.5%, plan length mean 5.59 / 5.72 / 5.59.
- Option-bias battery (chance 25%, gate 30%): every text rule 20-31%. As on the benchmark, two exceed the gate on dev:
  `longest` 30.9% (benchmark 30.7%) and `learned` 34.0% (benchmark 35.7%); test `learned` is 29.3% (benchmark 31.3%).
