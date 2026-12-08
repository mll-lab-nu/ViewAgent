# Build the Habitat-GS corpus

The paper's Habitat-GS corpus (App. F.2), regenerated in the default setting with the paper-era sampler: 129 3D Gaussian
Splatting scenes (64 InteriorGS interiors and 65 scenes reconstructed by the Habitat-GS authors, many of them outdoor;
see [Scenes](#scenes)), rasterized by gsplat (CUDA only) at 256 x 256 with a 90 deg FOV. Per scene the translation step
is clamp(navmesh diagonal / 46, 0.25, 8) m (quoted in every prompt), success is within 1 step and 30 deg; ground truth
is a random sequence of 3-10 of the eight planar actions (no up / down, no roll); every view a sample shows is screened
by a VLM recognisability judge (the paper's rubric).

| | |
|---|---|
| Paper | App. F.2, Table 32 (zero-shot only in the paper; `habitat_gs_main_method` also trains on it) |
| Scenes | [`scenes.tsv`](scenes.tsv): the 129 scene ids with their source, folder, corpus split and file digests |
| Output | `data/habitat_gs` (`HABITAT_GS_CORPUS`): train 3,580 / dev 409 / test 235 pairs per task; `splits.json` = train 100 / dev 12 / test 17 scenes |
| Hardware / time (ours) | 1 GPU (gsplat): 8,256 sample slots (129 x 64) in 33 min; the judge cost about $31 (GPT-5.1, reasoning none) |
| Software | the gsplat render env (`view_agent/envs/habitat_gs/scripts/install_env.sh`, `SPLAT_PY`); an OpenAI-compatible endpoint for the judge (`OPENAI_BASE_URL`, `OPENAI_API_KEY`) |

## Scenes

This repository ships no scene data. The 129 scenes are the GS dataset of
[Habitat-GS](https://github.com/zju3dv/habitat-gs) (Hugging Face `RukawaY/gs_scenes`; our build used revision
`ed92c666`), which `view_agent/envs/habitat_gs/scripts/download_data.sh service` downloads to `data/gs_scenes`
(`HABITAT_GS_ROOT`):

- `scene01`-`scene65` (65; `scene01`-`scene55` in `train/`, `scene56`-`scene65` in `val/`): the Habitat-GS authors'
  own reconstructions.
- `interior_<id>` (64; 55 in `train/`, 9 in `val/`): converted copies, with navmesh, of InteriorGS scenes
  (`interior_0007_840137` is InteriorGS `0007_840137`). Read and accept the InteriorGS Terms of Use
  ([InteriorGS](https://github.com/manycore-research/InteriorGS)) before you download or use them.

The code reads each scene as `<upstream_dir>/<scene_id>/<scene_id>.gs.ply` (3DGS) and `<scene_id>.navmesh` below that
root. [`scenes.tsv`](scenes.tsv) lists every scene with its source, source id, folder, corpus split and the sha256 of
the two files our corpus was built from. `sceneNN` in the evaluation tables and corpus statistics labels the id pattern
of `scene01`-`scene65` (`scene` + two digits), not the SceneNN dataset.

## Steps

```bash
bash view_agent/envs/habitat_gs/scripts/download_data.sh service     # the 129 scenes -> data/gs_scenes (InteriorGS terms first, see Scenes)
export SPLAT_PY=<python of the gsplat env>
bash examples/build_data_habitat_gs/run.sh scenes              # 64 slots per scene: step, top-down, views (gsplat)
bash examples/build_data_habitat_gs/run.sh judge_ivp           # VLM judge: initial + target views
bash examples/build_data_habitat_gs/run.sh judge_distractors   # ... distractors of the samples that passed
bash examples/build_data_habitat_gs/run.sh repair              # replacement candidates for filtered distractors
bash examples/build_data_habitat_gs/run.sh judge_repair        # ... judged in rounds
bash examples/build_data_habitat_gs/run.sh select              # splits.json + verdicts -> jsonl files (test: first 24 slots)
bash examples/build_data_habitat_gs/run.sh validate            # validate_paper_corpus (+ option_bias_check)
bash examples/build_data_habitat_gs/run.sh dev100              # the dev-100 subset file (committed: configs/habitat_gs_dev100.json)
```

`splits.json`: test = the corpus's own `val/` scenes (19) minus `scene62` (8.0 m step) and `scene64` (0.25 m), which lie
outside the paper's test step range 0.37-4.31 m; dev = those two + 6 `interior_*` and 4 `scene01`-`scene55` scenes of
`train/` (`random.Random(0)` shuffle of the sorted lists); train = the other 100.

## Expected result (our build)

- Judge keep rate 58.7% for initial + target (paper 60.5%); with the repaired distractors 55.6% of samples kept. Our
  judge is stricter per view than the paper's description (its literal rule would keep about 20%), hence the repair.
- Validation: ground truth and option replay error <= 6e-14; no sample is solved by doing nothing; the step rule holds
  in 127 / 127 scenes; scene-disjoint splits; 450 / 450 stored views re-render pixel-identically through the service;
  235 / 235 test ground truths succeed in the real env + service.
- V2P text-only rules on train: 24.1-27.8% (chance 25%). Test S / L (ground truth <= 5 / >= 6 actions) = 81 / 154
  (paper 64 / 134 of 198: our test split is regenerated, so only trends compare).
