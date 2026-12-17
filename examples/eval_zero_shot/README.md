# Zero-shot evaluation: API and open-weight models

The zero-shot rows of the paper on the three corpora: ScanNet (Table 2), AI2-THOR (the zero-shot rows of
Table 31) and Habitat-GS (Table 32). Every test row of P2V, V2P and IVP; IVP under the paper's protocol
(protocol `paper`: ReAct prompts, at most 4 actions per turn, 10 turns including the answer, success within 0.5 m and
30 deg inclusive; Habitat-GS: 1 scene step and 30 deg).

| | |
|---|---|
| Paper | Table 2 (ScanNet), Table 31 (AI2-THOR), Table 32 (Habitat-GS) |
| Hardware / time | API models: no GPU (the render service for IVP); open-weight: one node of 8 GPUs per model (Qwen2.5-VL-72B: 2 servers of TP 4); the 7B base: 1 GPU (`run_base_model.sh`) or 8 (`../eval_checkpoint`) |
| Sampling | open-weight / self-served: temperature 0, top_p 1, repetition_penalty 1.0 (SGLang otherwise applies the model's generation_config, 1.05 for Qwen2.5-VL), 1,024 tokens per call; API: reasoning effort medium, up to 32,768 completion tokens per call, temperature 0 / top_p 1 where the provider accepts them |

## Steps

```bash
# API models (OpenRouter by default; any OpenAI-compatible endpoint with OPENAI_BASE_URL + OPENAI_API_KEY)
OPENROUTER_API_KEY=... bash examples/eval_zero_shot/run_api.sh scannet <Gemini 3.1 Pro id of the endpoint>
SAMPLING=provider OPENROUTER_API_KEY=... bash examples/eval_zero_shot/run_api.sh scannet <GPT-5.1 id>   # no sampling params
bash examples/eval_zero_shot/run_api.sh ai2thor <model id>       # AI2THOR_RENDER_URL: the 18 test scenes
bash examples/eval_zero_shot/run_api.sh habitat_gs <model id>    # HABITAT_GS_RENDER_URL

# open-weight models: pinned revision, profile of server / request settings, one node of 8 GPUs
bash examples/eval_zero_shot/run_openweight.sh qwen25vl72b       # also qwen3vl32b, glm46v (python openweight/model_profile.py --list)

# the base model (Qwen2.5-VL-7B-Instruct)
GPU=0 bash examples/eval_zero_shot/run_base_model.sh               # one GPU; CONFIG=... for the other corpora
bash examples/eval_checkpoint/run.sh models/Qwen2.5-VL-7B-Instruct --corpus ai2thor   # or 8 GPUs, any corpus

# random references (no model, no render service)
python examples/eval_zero_shot/random_nav_ai2thor.py data/ai2thor exps/eval/random_nav_ai2thor.json --seeds 5
python examples/eval_zero_shot/random_nav_habitat_gs.py data/habitat_gs/interactive_view_planning_test.jsonl exps/eval/random_nav_habitat_gs.json --seeds 5

# one Table-2-style table next to the paper's rows
python examples/eval_zero_shot/openweight/combine.py --row "Qwen2.5-VL-72B=exps/eval/ow_qwen25vl72b/paper_table.json" --row ...
```

Every run writes `paper_table.md` / `.json` (P2V / V2P / IVP Short / Long / All, IVP No-Submit) and a manifest of the
stack and the sampling. AI2-THOR tables use the paper's Table 31 split (Short = ground truth of at most 2 actions,
`view_agent.eval.paper_table --short_by gt_len`), Habitat-GS
tables `view_agent.eval.paper_table_habitat_gs` (Short = at most 5 actions).

## Expected result (ours vs arXiv v1)

"ours" is what this code produces on the released data; these are the numbers of the ICLR 2027 camera-ready paper
(main results table and the AI2-THOR / Habitat-GS appendix tables). One difference: Qwen2.5-VL-72B P2V is 34.9 here
(strict answer parsing) and 35.1 in the paper, which also accepts alternative answer forms for that model.
"arXiv v1" is the first preprint (old setting and data), kept for reference only.

ScanNet, test (530 per task; Short / Long by view distance d < 3 / >= 3); P2V / V2P / IVP All and Overall (the mean):

| model | ours P2V / V2P / IVP | ours Overall | arXiv v1 P2V / V2P / IVP | arXiv v1 Overall |
|---|---|---|---|---|
| Gemini 3.1 Pro | 44.7 / 45.1 / 24.0 | 37.9 | 48.9 / 49.4 / 21.3 | 39.9 |
| GPT-5.1 | 44.5 / 35.8 / 12.3 | 30.9 | 44.0 / 40.0 / 6.2 | 30.1 |
| GLM-4.6V (the paper's answer refinement) | 36.0 / 32.3 / 2.5 | 23.6 | 27.8 / 30.2 / 4.0 | 20.7 |
| Qwen3-VL-32B | 37.5 / 31.1 / 1.3 | 23.3 | 27.4 / 33.0 / 1.5 | 20.6 |
| Qwen2.5-VL-72B | 34.9 / 30.8 / 0.4 | 22.0 | 28.9 / 32.1 / 1.1 | 20.7 |
| Qwen2.5-VL-7B | 28.5 / 27.9 / 0.4 | 18.9 | 29.4 / 24.3 / 2.5 | 18.7 |

AI2-THOR, test (252 per task; Short / Long = 28 / 224); IVP S / L / All:

| model | ours P2V / V2P | ours IVP | arXiv v1 IVP (Overall) |
|---|---|---|---|
| Gemini 3.1 Pro | 56.7 / 55.6 | 57.1 / 36.6 / 38.9 | 21.1 / 15.9 / 16.7 (54.2) |
| GPT-5.1 | 52.4 / 48.0 | 57.1 / 14.7 / 19.4 | not in arXiv v1 |
| Qwen2.5-VL-7B | 28.6 / 22.2 | 3.6 / 0.0 / 0.4 | 13.2 / 4.2 / 5.6 |
| random (5 seeds) | 25.6 / 24.6 | 11.4 / 0.4 / 1.6 | 10.5 / 5.4 / 6.2 |

Habitat-GS, test (235 per task; Short / Long = 81 / 154; the arXiv v1 split had 198):

| model | ours P2V / V2P | ours IVP | arXiv v1 P2V / V2P / IVP (Overall) |
|---|---|---|---|
| Gemini 3.1 Pro | 73.6 / 74.5 | 27.2 / 20.8 / 23.0 | 74.2 / 68.7 / 16.7 (53.2) |
| GPT-5.1 | 66.4 / 58.3 | 13.6 / 8.4 / 10.2 | not in arXiv v1 |
| Qwen2.5-VL-7B | 28.9 / 26.0 | 0.0 / 0.0 / 0.0 | 39.4 / 27.3 / 0.5 (22.4) |
| random navigation (5 seeds) | - | 0.25 / 0.65 / 0.51 | IVP 1.0 |

The planning gap holds on all three corpora: every model's P2V / V2P is far above its IVP. P2V / V2P options were
regenerated (canonical, exchangeable distractors), so those columns do not compare point by point with arXiv v1.

## Files

| file | what |
|---|---|
| `run_api.sh`, `api_eval.py` | API models on a test split (the key reaches the client only, never the printed config) |
| `run_openweight.sh`, `openweight_models.yaml`, `openweight/` (`model_profile.py`, `download.py`, `thinking_budget.py`, `effective_config.py`, `response_stats.py`, `box_refine.py`) | open-weight models: pinned revisions, per-model server / request settings, thinking budget, the request settings actually used, per-call statistics, the paper's GLM-4.6V answer refinement |
| `openweight/combine.py` | per-model paper tables -> one Table-2-style table with the paper's rows |
| `run_base_model.sh` | the base model (or any checkpoint) on one GPU (serve, evaluate, stop) |
| `frontier_api_models.yaml` | the API models and settings of our frontier rows |
| `random_nav_ai2thor.py`, `random_nav_habitat_gs.py` | random-navigation reference rows |
| `suite/` | the nine-task evaluation suite of the released benchmark (API models, local checkpoints, released checkpoints) |
