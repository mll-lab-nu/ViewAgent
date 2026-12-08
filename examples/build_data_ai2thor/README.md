# Build the AI2-THOR corpus

The paper's AI2-THOR corpus (App. F.1) rebuilt in the default setting: 120 iTHOR FloorPlans (30 per room type),
scene-disjoint 84 / 18 / 18 (`scene_split.json`, seed 20261114), 14 pairs per scene, the App. A.3 recipe with
ScanNet's camera -- the default action space, 0.5 m / 30 deg, no roll, pitch within +-60 -- in a right-handed Z-up world
(`world = (x_u, z_u, y_u)` of Unity's coordinates), 256 x 256 renders, canonical P2V / V2P options.

| | |
|---|---|
| Paper | App. F.1, Table 31 (data of the AI2-THOR rows of Table 4 / Table 31) |
| Output | `data/ai2thor` (`AI2THOR_CORPUS`): P2V / V2P / IVP train 1,176 / dev 252 / test 252 rows per task |
| Hardware | CPU: AI2-THOR CloudRendering on Mesa's lavapipe (no GPU graphics context); ~160 ms per frame per controller |
| Software | an env with ai2thor 5.0 (`view_agent/envs/ai2thor/scripts/install_env.sh`), lavapipe (`AI2THOR_LVP_ICD`) |

## Steps

```bash
export AI2THOR_PY=<python with ai2thor> AI2THOR_RENDER_BACKEND=lavapipe AI2THOR_LVP_ICD=<lvp_icd json>
bash examples/build_data_ai2thor/run.sh pairs        # generate_view_pairs --corpus ai2thor_zup --profile paper_ai2thor
bash examples/build_data_ai2thor/run.sh reoptions    # canonical, exchangeable P2V / V2P options
bash examples/build_data_ai2thor/run.sh validate     # validate_corpus_zup (+ option_bias_check)
```

Then the render services of the training and evaluation runs (`examples/setup/start_render_service_ai2thor.sh`):
train + dev scenes for VGD training, the 18 test scenes for test evaluation. Build the scene lists from
`scene_split.json` as shown in that script's header.

## Expected result (our build)

- 1,176 / 252 / 252 rows per task; test IVP ground truth 4.30 actions on average (paper 4.25); Short (ground truth
  <= 2 actions) / Long = 28 / 224 test rows (paper 38 / 214; Short is a small sample).
- Validation: schema, replay, plan length, canonical options and splits pass. Unity is deterministic within a process
  but not bit-exact across processes (a few edge pixels, mean |diff| ~0.01 / 255), so the re-render check is
  tolerant. Known render quirks: mirror reflections in FloorPlan423 (test) / FloorPlan425 (dev) depend on render
  history; FloorPlan29's oven clock changes.
- Option-bias battery: every text rule <= 29.2%, learned 31.7% on dev.

Library: `view_agent/envs/ai2thor/README.md` ("Z-up setup").
