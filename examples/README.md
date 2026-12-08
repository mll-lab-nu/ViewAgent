# Examples: one folder per experiment

Every folder is one function of the paper's experiments in this repository's default setting (ScanNet scenes rendered
with Habitat-Sim at 256 x 256, the default action space without roll, Qwen2.5-VL-7B-Instruct, one software stack). Each has a
README (purpose, paper table, hardware and time, our result, exact steps) and a `run.sh` (or one with steps). Run
everything from the repository root. Library code lives in `view_agent/`; the VGD experiment configs live in
`view_agent/train/graphrl/vgd/configs/`. This release has the main method on the three corpora, the corpus builders,
the evaluations and the downstream study; the ablations, training baselines and other studies of the paper are not
part of it.

Our results are single runs in this setting. The renderer, action space and multiple-choice options differ from the
paper's, so the numbers show whether the paper's findings hold here; they are not a like-for-like comparison.

| folder | what it does | paper | GPUs / time (our runs) | our result |
|---|---|---|---|---|
| [`setup`](setup/README.md) | install, software stack, data / model download, render services, checks | - | - | - |
| [`build_data_scannet`](build_data_scannet/README.md) | the ScanNet corpus: re-render, pairs, P2V / V2P / IVP rows, canonical options, validation, option-bias check | App. A.3, Table 9 | 4-5 GPUs (Habitat-Sim): pairs 6 min, options 6 min, re-render check 18 min | 3,419 / 378 / 530 pairs; validation passes |
| [`build_data_ai2thor`](build_data_ai2thor/README.md) | the AI2-THOR corpus (120 iTHOR scenes, Z-up) | App. F.1 | CPU (lavapipe) | 1,176 / 252 / 252 per task |
| [`build_data_habitat_gs`](build_data_habitat_gs/README.md) | the Habitat-GS corpus (129 3DGS scenes, VLM judge) | App. F.2 | 1 GPU (gsplat): 33 min + VLM judge (about $31) | 3,580 / 409 / 235 per task |
| [`eval_zero_shot`](eval_zero_shot/README.md) | zero-shot evaluation of API and open-weight models on the three corpora | Table 2, Table 31, Table 32 | 1 x 8 GPUs per open-weight model | ScanNet IVP: Gemini 3.1 Pro 24.0, GPT-5.1 12.3, Qwen2.5-VL-7B 0.4 |
| [`eval_checkpoint`](eval_checkpoint/README.md) | evaluate any checkpoint on test / dev -> paper-format table (S / L / All, No-Submit) | all result tables | 1 x 8 GPUs, 10-30 min | - |
| [`scannet_main_method`](scannet_main_method/README.md) | View Graph Distillation: 3 x (PPO -> view graph -> SFT) -> final PPO; also with the InternVL3-8B backbone | Table 3 "Our Method"; Table 4, Table 25 (InternVL3-8B) | 1 x 8 H200, about 36 h; InternVL3-8B 2 x 8 H100, about 23 h | IVP 66.3 / 50.1 / **55.8** (paper 47.7); InternVL3-8B **67.2** |
| [`ai2thor_main_method`](ai2thor_main_method/README.md) | VGD on AI2-THOR (paper protocol), then the final-RL continuation | Table 31, Table 4 | 2 x 8 H100, 4.3 h + 9 h | IVP **56.7** (paper 61.1); + final RL **76.6** |
| [`habitat_gs_main_method`](habitat_gs_main_method/README.md) | VGD on Habitat-GS (beyond the paper) | - (Table 32 is zero-shot only) | 2 x 8 H100 | IVP **66.4** (best zero-shot 23.0) |
| [`downstream_grpo`](downstream_grpo/README.md) | GRPO on P2V + V2P or MindCube from Base vs Ours | Table 7, Table 26 | 1 x 8 H100, 8-11 h per run | post: Ours > Base on all three (+7.9 / +10.8 / +8.9) |

IVP numbers are success rates (%), Short / Long / All on the test split (ScanNet: 530 pairs, Short = unified view
distance d < 3). The table in the root README lists every row next to the paper's number.
