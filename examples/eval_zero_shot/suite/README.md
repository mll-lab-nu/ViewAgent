# Evaluating models on the ViewAgent benchmark

Nine tasks (ScanNet, AI2-THOR, Habitat-GS x P2V, V2P, IVP) on the test splits of the released
corpora, through VAGEN's evaluator. Multiple models and tasks from one yaml, in two
scenarios. Both assume one box with 8 GPUs; the yamls carry the GPU lists.

| scenario | yaml | what runs where |
|---|---|---|
| **API models** (OpenRouter, any OpenAI-compatible API) | `configs/api_models.yaml` | render services on the local GPUs, one worker per test scene; every model's jobs in parallel against the API |
| **Our checkpoints** | `configs/local_models.yaml` | render services first (small), then each model in turn served by SGLang data-parallel over the GPUs, evaluated, stopped |

```bash
bash examples/eval_zero_shot/suite/run_suite.sh examples/eval_zero_shot/suite/configs/api_models.yaml              # foreground
bash examples/eval_zero_shot/suite/run_suite.sh examples/eval_zero_shot/suite/configs/local_models.yaml --detach   # background, log path printed
bash examples/eval_zero_shot/suite/run_suite.sh CONFIG --plan                                      # what would run, no side effects
bash examples/eval_zero_shot/suite/run_suite.sh CONFIG --limit 10 --tasks ai2thor_ivp              # smoke test (tag gets _limit10)
```

The shell scripts only source `.env` and call `python -m view_agent.eval.suite`; the logic
is in `view_agent/eval/suite.py` (jobs, repair pass, tables), `services.py` (render
services) and `serve.py` (SGLang).

## 0. One-time setup

```bash
cp .env.example .env            # VIEWAGENT_ROOT, OPENROUTER_API_KEY (or OPENAI_BASE_URL + OPENAI_API_KEY), HF_TOKEN
conda create -n viewagent python=3.12 -y && conda activate viewagent
bash scripts/install.sh         # view_agent + VAGEN, editable, into this env
for c in scannet ai2thor habitat_gs; do bash view_agent/envs/$c/scripts/download_data.sh client; done
```

P2V and V2P need nothing else. IVP renders on the fly and needs the three render
services, each in its own conda env (`view_agent/envs/<corpus>/scripts/install_env.sh`),
their scene data, and the interpreter / data-root variables in `.env`:

```bash
for c in scannet ai2thor habitat_gs; do bash view_agent/envs/$c/scripts/download_data.sh service; done
# .env: HABITAT_PY, AI2THOR_PY, HABITAT_GS_PY, SCANNET_ROOT, HABITAT_GS_ROOT
```

Local checkpoints additionally need `sglang` (`pip install "sglang[all]"`, usually in its
own env: point `SGLANG_PY` in `.env`, or `serve.python` in the yaml, at that interpreter).

## 1. The suite yaml

```yaml
mode: api | local
tasks: [scannet, ai2thor, habitat_gs]      # corpus names, or task ids like scannet_ivp
limit: null                                # rows per task; smoke tests
services: {gpus: [0..7], workers: {}, reuse_running: true}   # null = already running elsewhere
serve:  {gpus: [0..7], data_parallel: 8, tensor_parallel: 1, port: 8311, ...}   # local only
run:    {max_jobs: 40, max_concurrency: 20, repair: true, models_in_parallel: false}
overrides: []                              # VAGEN CLI overrides for every model
models:
  - {model: google/gemini-3.8-flash, overrides: [default_chat_config.extra_body.reasoning.effort=low]}   # api
  - {path: /ckpts/step_200/actor/huggingface, name: qwen3vl-8b-step200, serve: {tensor_parallel: 2}}    # local
```

`--models`, `--tasks`, `--limit`, `--overrides` on the command line replace the yaml's
values, which is what `eval_model.sh <model> [tasks...]` and `models/*.sh` do.

**Render services.** Each service instance keeps one scene resident per worker and
routes requests by scene id inside the instance, so its worker count is the number of
distinct test scenes (ScanNet 29, AI2-THOR 18, Habitat-GS 16; read from the test jsonl at
start). That gives every scene exactly one render process per instance, so parallelism
comes from `services.replicas`: R identical instances per service, each spanning all GPUs
and holding every scene, and the client spreads requests over them by load
(`least_inflight`; `RENDER_ROUTE_POLICY=scene_hash` restores the old sticky-by-scene
routing for sharded deployments). Measured on one scene with 32 concurrent envs, 3
instances render about 3x faster than 1. Presets for 8 x 80 GB: `api` = 4/4/3 (GPUs free,
~12 GB per GPU), `local` = 2/2/2 (next to SGLang at 0.85, ~7 GB per GPU); resident VRAM per
worker is ~0.22 GB (ScanNet), ~0.3 GB (AI2-THOR), ~1.05 GB (Habitat-GS). Other boxes: pass
a dict, e.g. `replicas: {scannet: 3, ai2thor: 3, habitat_gs: 2}` on 4 GPUs. Instance i of a
service listens on its base port + 10 i. `python -m view_agent.eval.services
plan|start|status|stop` does this by hand; `launch_services.sh` / `stop_services.sh` wrap
it. A deployment whose `client_url*.txt` lists the right number of healthy URLs is reused.

**SGLang.** `serve.data_parallel` replicas of the checkpoint (default one per GPU), with
`mem_fraction_static` 0.85 so the render services fit alongside. IVP prompts carry up to
12 images and fit `context_length` 32768. The OpenRouter `reasoning` block is dropped for
local servers. Per-model `serve:` overrides the suite's (e.g. `tensor_parallel: 2` for a model
that does not fit one card).

**Jobs.** Per model and corpus, an MCQ job (P2V + V2P) and an IVP job, all launched
at once as detached `python -m view_agent.eval` processes; `run.max_jobs` episodes and
`run.max_concurrency` requests in flight per job. VAGEN resumes from disk, so rerunning
the same tag continues where it stopped; the repair pass reruns each job once so
episodes that ended in an empty reply (a rate-limited API answering 200 with no
content) are redone.

## 2. Read the results

```
exps/eval/<tag>/                          one per model (tag = model id with / and : -> _)
├── summary_table.md, summary_table.json  Short / Long / All per task (+ per action length)
├── _logs/                                one log per job, pids, sglang.log for local models
├── _configs/                             the generated per-job yamls
└── <corpus>/tag_<corpus>_<task>/         VAGEN rollouts: summary.json, <timestamp>-<id>/
    ├── sft.json                          the exchange AND the training format: one LLaMA-Factory
    │                                     sharegpt sample per conversation (no_concat: one per
    │                                     turn) with messages[role/content, <image> markers],
    │                                     images[paths], meta{success, finish_reason, ...}
    ├── transcript.txt                    the same exchange, human-readable (text only)
    ├── images/<sha1>.png                 each frame stored once (target/reference reused per turn)
    └── metrics.json, assistant_texts.json
exps/eval/_suites/<suite name>/
├── comparison.md, comparison.json        models x tasks
└── suite.log
```

```bash
bash examples/eval_zero_shot/suite/status.sh <tag>                                  # progress + interim table of one model
bash examples/eval_zero_shot/suite/stop.sh <tag>                                    # kill its jobs; rerun the suite to resume
python -m view_agent.eval.summarize exps/eval/<tag> [--short-max 5] # regenerate a table
```

Short = ground-truth action length <= 5, Long = the rest.

## Per-model entry points

| script | notes |
|---|---|
| `eval_model.sh <model> [tasks...]` | one API model, the api_models suite with the model list replaced |
| `models/gemini_3_8_flash.sh` | OpenRouter; `reasoning.effort: low` (default thinking burns up to 8k tokens a turn), 256px images |
| `models/openai_compatible.sh <name> [tasks...]` | a server you already run, SGLang or vLLM (`OPENAI_BASE_URL`, optional `OPENAI_API_KEY`, `MAX_TOKENS`); drops the OpenRouter-only fields |

## What the model sees

- **P2V / V2P**: one user turn with the images, answered as `<answer>X</answer>` (the letter, any case)
  (VAGEN's `no_concat` harness).
- **IVP**: the ViewAgent interface the released checkpoints were trained on
  (`ScanNetIVP` / `Ai2ThorIVP` / `HabitatGSIVP`, `view_agent/envs/_common/ivp_paper.py`) under
  `harness: concat`, one growing conversation. The system prompt is the paper-era one; the first
  user turn holds the target, initial and top-down views with their poses; every later turn holds
  `format: ok`, the current camera pose and the new view. Replies are
  `<think>..</think><action>turn_left|move_forward</action>` (think optional, `format: action_legacy`)
  and end with `<action>answer(tx,ty,tz,rx,ry,rz)</action>`. Up to 10 turns.
- Decoding: temperature 0, `max_tokens` 8192 (reasoning models spend it on hidden thinking;
  a low cap comes back as an empty reply). Images 256x256.
- Backend: VAGEN main's single backend, OpenRouter's request format (`run.backend: openrouter`,
  `backends.openrouter.*` in `_base.yaml`); a self-hosted SGLang/vLLM server or a proxy
  (LiteLLM, e.g. for the Azure gpt-6-astra deployment: `AZURE_PROXY_BASE_URL` in
  `view_agent/eval/run_all.py`) is reached through `backends.openrouter.base_url`.
- Prompt caching: only the provider's automatic caching (VAGEN main sends no cache breakpoints);
  `usage.include` makes each reply carry its billed cost. Local SGLang servers cache prefixes on their own.

P2V / V2P read only the `<answer>` section. The structured IVP protocol (`*IVPStructured`,
`harness: ivp_history`, `<answer>` / graphrl / grail formats) is the GRAIL training recipe's, not the
evaluation default.
