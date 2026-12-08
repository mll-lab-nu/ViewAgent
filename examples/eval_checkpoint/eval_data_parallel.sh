#!/usr/bin/env bash
# Test-split evaluation of one HF checkpoint on ONE host, data parallel over its GPUs: P2V / V2P / IVP, every test row
# once, under the protocol of the single-GPU base-model launcher (examples/eval_zero_shot/run_base_model.sh) -- same config
# (view_agent/eval/configs/scannet_test.yaml: ReAct, greedy, top_p 1, 1024 tokens per call, IVP protocol paper
# concat, 10 turns including the answer, <= 4 actions per turn, inclusive 0.5 m / 30 deg), same SGLang settings per
# server (TP 1, bf16, mem fraction 0.7, context 32768), same per-evaluator concurrency, local tokenizer/processor.
# Differences: one SGLang server per GPU with the fa3 attention backend in eager mode (as the VGD rollouts:
# vgd/launch/rl.sh), and the rows split round-robin by seed over one evaluator per server (data_parallel_shards.py plan); the
# shards are merged into one dump (data_parallel_shards.py merge) and the paper table is written from it.
#
#   MODEL_PATH=/path/to/hf_dir EVAL_TAG=<name> bash examples/eval_checkpoint/eval_data_parallel.sh
#   LIMIT=16 ...                  # smoke: the first 16 seeds of every task (LIMIT >= number of GPUs)
# Env: MODEL_PATH (required), EVAL_TAG (default: basename of MODEL_PATH), SERVED_MODEL (default: EVAL_TAG),
#      EVAL_CORPUS (the corpus root CONFIG reads; default SCANNET_CORPUS, else data/scannet), EVAL_GPUS (0,1,...,7),
#      BASE_PORT (20000), PORT_STRIDE (1000), NCCL_PORT_OFFSET (500),
#      RENDER_URL, PY,
#      OUT (default $VIEWAGENT_ROOT/exps/eval/$EVAL_TAG), CONFIG, SGLANG_ATTN (fa3; empty = SGLang's default),
#      SGLANG_EXTRA (default with fa3: --disable-cuda-graph), CHAT_TEMPLATE (InternVL: the checkpoint's chat_template.jinja;
#      see below), MEM_FRACTION (0.7), LIMIT, KEEP_SERVER=1,
#      REP_PENALTY (1.0; empty = the server's default), PAPER_TABLE_MODULE (view_agent.eval.paper_table),
#      SERVER_TP (1), EVALS_PER_SERVER (1), CONTEXT_LENGTH (32768), EVAL_OVERRIDES, SERVER_URLS (see below).
# Larger models (all optional; the defaults above are unchanged):
#   SERVER_TP=k         GPUs per SGLang server: EVAL_GPUS is grouped into consecutive blocks of k (TP k), one server each
#   EVALS_PER_SERVER=m  evaluators per server (m * servers shards for data_parallel_shards.py plan/merge; evaluator j -> server j % S)
#   CONTEXT_LENGTH      --context-length of every server
#   EVAL_OVERRIDES      extra Hydra overrides for every evaluator, one per line, appended after the repetition_penalty one
#                       (e.g. default_chat_config.max_tokens=32768, +default_chat_config.chat_template_kwargs={...})
#   SERVER_URLS         comma-separated OpenAI base URLs of servers started elsewhere (e.g. one SGLang across 2 hosts):
#                       no server is started or stopped here; MODEL_PATH still names the local tokenizer/processor
# REP_PENALTY: every request carries repetition_penalty explicitly. With sampling_defaults=model, SGLang's chat endpoint
# fills unset fields from the model's generation_config.json (Qwen2.5-VL: repetition_penalty 1.05). SGLang 0.5.3 (the
# base eval) parses that value but has no repetition penalizer, so it never applied; 0.5.13 does apply it,
# to every token already generated, and the second "<" of a reply then loses to a bare "action>" or an untagged list:
# first-turn IVP replies in the paper format drop from 410 to 172-213 of 530 (a diagnostic run). 1.0 keeps the
# protocol of the base eval and of the RL rollouts (verl sends repetition_penalty 1.0).
# Output: $OUT/rollouts/tag_<task>/<rollout>/ + summary.json (VAGEN's dump layout), $OUT/paper_table.md and
#         .json, $OUT/audit_summary.json, $OUT/eval_manifest.json, $OUT/logs/; per-evaluator dumps in $OUT/shards/
#         (a rerun with the same OUT resumes them: resume=skip_completed).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export VIEWAGENT_ROOT="${VIEWAGENT_ROOT:-$REPO}"
export PYTHONPATH="$REPO:$REPO/VAGEN${PYTHONPATH:+:$PYTHONPATH}"
export RENDER_TLS_NO_VERIFY="${RENDER_TLS_NO_VERIFY:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"   # as the base eval: local files only
PY="${PY:-$(command -v python3)}"
export PATH="$(dirname "$PY"):$PATH"
MODEL_PATH="${MODEL_PATH:?MODEL_PATH=<HF model dir>}"; MODEL_PATH="$(readlink -f "$MODEL_PATH")"
[ -f "$MODEL_PATH/config.json" ] || { echo "no config.json in $MODEL_PATH" >&2; exit 1; }
export EVAL_TAG="${EVAL_TAG:-$(basename "$MODEL_PATH")}"
export SERVED_MODEL="${SERVED_MODEL:-$EVAL_TAG}"
export EVAL_CORPUS="$(readlink -f "${EVAL_CORPUS:-${SCANNET_CORPUS:-$VIEWAGENT_ROOT/data/scannet}}")"
CONFIG="${CONFIG:-view_agent/eval/configs/scannet_test.yaml}"
REP_PENALTY="${REP_PENALTY-1.0}"
REQ_OVR=(); [ -n "$REP_PENALTY" ] && REQ_OVR=("+default_chat_config.repetition_penalty=$REP_PENALTY")   # -> extra_body
EVAL_OVR=(); if [ -n "${EVAL_OVERRIDES:-}" ]; then while IFS= read -r o; do [ -n "$o" ] && EVAL_OVR+=("$o"); done <<< "$EVAL_OVERRIDES"; fi
# EVAL_GPUS, not GPUS: a cluster launcher may export GPUS=<count> for the training launchers
IFS=, read -r -a GPU_LIST <<< "${EVAL_GPUS:-0,1,2,3,4,5,6,7}"; S=${#GPU_LIST[@]}
SERVER_TP="${SERVER_TP:-1}"; EVALS_PER_SERVER="${EVALS_PER_SERVER:-1}"; CONTEXT_LENGTH="${CONTEXT_LENGTH:-32768}"
SERVER_GPUS=("${GPU_LIST[@]}")   # GPUs of each server, comma-separated
if [ "$SERVER_TP" != 1 ]; then
  (( S % SERVER_TP == 0 )) || { echo "SERVER_TP=$SERVER_TP does not divide the ${S} GPUs of EVAL_GPUS" >&2; exit 1; }
  SERVER_GPUS=(); for k in $(seq 0 $((S / SERVER_TP - 1))); do
    g=("${GPU_LIST[@]:$((k * SERVER_TP)):$SERVER_TP}"); SERVER_GPUS+=("$(IFS=,; echo "${g[*]}")"); done
  S=${#SERVER_GPUS[@]}
fi
URLS=(); if [ -n "${SERVER_URLS:-}" ]; then IFS=, read -r -a URLS <<< "$SERVER_URLS"; S=${#URLS[@]}; fi
NE=$((S * EVALS_PER_SERVER))   # evaluators = data_parallel_shards shards
BASE_PORT="${BASE_PORT:-20000}"; PORT_STRIDE="${PORT_STRIDE:-1000}"; LIMIT="${LIMIT:-}"
# servers 1000 ports apart and below the ephemeral range, each with its NCCL/TCPStore port pinned NCCL_PORT_OFFSET above
# its HTTP port (--nccl-port), so neighbouring servers cannot pick the same one and no outgoing connection can take it
# first. Unpinned, SGLang 0.5.13 picks a free ephemeral port, releases it and binds it again at startup, and another
# process can take it in between (EADDRINUSE: one server of eight failed that way on a job host).
port() { echo $((BASE_PORT + $1 * PORT_STRIDE)); }
NCCL_PORT_OFFSET="${NCCL_PORT_OFFSET:-500}"
SGLANG_ATTN="${SGLANG_ATTN-fa3}"
if [ -n "$SGLANG_ATTN" ]; then SGLANG_EXTRA="${SGLANG_EXTRA---disable-cuda-graph} --attention-backend $SGLANG_ATTN"; else SGLANG_EXTRA="${SGLANG_EXTRA-}"; fi
# CHAT_TEMPLATE: the chat template the servers apply. SGLang picks a built-in conversation template from the model PATH for
# some families (any path containing "internvl": internvl-2-5, which moves the images to the front of the message and
# adds its own system prompt), while the training rollouts and the SFT data use the checkpoint's own template. Default:
# the checkpoint's chat_template.jinja for those families (model_type internvl), nothing (SGLang's choice) otherwise.
if [ -z "${CHAT_TEMPLATE+x}" ]; then
  CHAT_TEMPLATE=""
  if [ -f "$MODEL_PATH/chat_template.jinja" ] && \
     [ "$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1])).get("model_type", ""))' "$MODEL_PATH/config.json")" = internvl ]; then
    CHAT_TEMPLATE="$MODEL_PATH/chat_template.jinja"
  fi
fi
[ -n "$CHAT_TEMPLATE" ] && SGLANG_EXTRA="$SGLANG_EXTRA --chat-template $CHAT_TEMPLATE"
OUT="${OUT:-$VIEWAGENT_ROOT/exps/eval/$EVAL_TAG}"; mkdir -p "$OUT/logs" "$OUT/shards"; OUT="$(readlink -f "$OUT")"
cd "$REPO"
ts() { date -u +%FT%TZ; }
# the stack check (view_agent/utils/stack_check.py, requirements/): STACK_CHECK_STRICT=1 stops here on a mismatch,
# before any server starts; the manifest records the check either way
if [ "${STACK_CHECK_STRICT:-0}" = 1 ]; then
  PYTHONPATH="$REPO/VAGEN/verl:$PYTHONPATH" "$PY" -m view_agent.utils.stack_check --strict \
    || { echo "stack mismatch (STACK_CHECK_STRICT=1)" >&2; exit 1; }   # verl: the VAGEN/verl submodule
fi
T0=$(date +%s); echo "[eval_data_parallel $(ts)] model=$MODEL_PATH tag=$EVAL_TAG served=$SERVED_MODEL corpus=$EVAL_CORPUS gpus=${EVAL_GPUS:-0,1,2,3,4,5,6,7} limit=${LIMIT:-none} repetition_penalty=${REP_PENALTY:-server default} out=$OUT"
[ "$SERVER_TP$EVALS_PER_SERVER$CONTEXT_LENGTH" = 1132768 ] && [ -z "${SERVER_URLS:-}${EVAL_OVERRIDES:-}" ] || \
  echo "[eval_data_parallel $(ts)] servers=$S tp=$SERVER_TP evaluators=$NE context=$CONTEXT_LENGTH urls=${SERVER_URLS:-local} overrides=${#EVAL_OVR[@]}"

# ---- one SGLang server per GPU (options BEFORE the positional model path: serve.py's REMAINDER takes the rest) ------
cleanup() {
  [ "${KEEP_SERVER:-0}" = 1 ] || [ -n "${SERVER_URLS:-}" ] && return
  for k in $(seq 0 $((S - 1))); do
    "$PY" -m view_agent.eval.serve --port $(port $k) --log "$OUT/logs/sglang_$(port $k).log" stop >/dev/null 2>&1 || true
  done
}
trap cleanup EXIT
pids=()
TPARG=(); [ "$SERVER_TP" != 1 ] && TPARG=(--tp "$SERVER_TP")
for k in $(seq 0 $((S - 1))); do
  [ -n "${SERVER_URLS:-}" ] && break
  # shellcheck disable=SC2086
  "$PY" -m view_agent.eval.serve --name "$SERVED_MODEL" --gpus "${SERVER_GPUS[$k]}" --dp 1 "${TPARG[@]}" --port $(port $k) \
      --mem-fraction-static "${MEM_FRACTION:-0.7}" --context-length "$CONTEXT_LENGTH" --python "$PY" \
      --log "$OUT/logs/sglang_$(port $k).log" "$MODEL_PATH" -- $SGLANG_EXTRA --nccl-port $(( $(port $k) + NCCL_PORT_OFFSET )) \
      > "$OUT/logs/serve_$k.out" 2>&1 &
  pids+=($!)
done
for k in "${!pids[@]}"; do
  wait "${pids[$k]}" || { echo "SGLang server $k failed; see $OUT/logs/sglang_$(port $k).log" >&2; tail -20 "$OUT/logs/sglang_$(port $k).log" >&2; exit 1; }
done
T1=$(date +%s); echo "[eval_data_parallel $(ts)] $S servers ready in $((T1 - T0)) s"
url() { if [ -n "${SERVER_URLS:-}" ]; then echo "${URLS[$1]}"; else echo "http://127.0.0.1:$(port $1)/v1"; fi; }

# ---- one evaluator per server, rows round-robin by seed --------------------------------------------------------------
NTOK=$("$PY" -c "import yaml,sys; print(len(yaml.safe_load(open(sys.argv[1]))['envs']))" "$CONFIG")
pids=()
for k in $(seq 0 $((NE - 1))); do
  "$PY" "$REPO/examples/eval_checkpoint/data_parallel_shards.py" plan --config "$CONFIG" --corpus "$EVAL_CORPUS" \
      --shards "$NE" --shard "$k" ${LIMIT:+--limit "$LIMIT"} > "$OUT/logs/plan_$k.txt" || exit 1
  mapfile -t PLAN < "$OUT/logs/plan_$k.txt"
  TOKS=(); for i in $(seq 0 $((NTOK - 1))); do TOKS+=("envs.$i.tokenizer=$MODEL_PATH"); done   # sizing assets from the local dir
  OPENAI_BASE_URL="$(url $((k % S)))" \
    "$PY" -m view_agent.eval --config "$CONFIG" "corpus=$EVAL_CORPUS" "experiment.dump_dir=$OUT/shards/s$k" \
      "${PLAN[@]}" "${TOKS[@]}" "${REQ_OVR[@]}" "${EVAL_OVR[@]}" > "$OUT/logs/eval_shard$k.log" 2>&1 &
  pids+=($!)
done
RC=0
for k in "${!pids[@]}"; do
  if ! wait "${pids[$k]}"; then RC=1; echo "evaluator $k failed; see $OUT/logs/eval_shard$k.log" >&2; tail -5 "$OUT/logs/eval_shard$k.log" >&2; fi
done
T2=$(date +%s); echo "[eval_data_parallel $(ts)] evaluators finished in $((T2 - T1)) s (rc $RC)"

# ---- merge, audit, paper table ---------------------------------------------------------------------------------------
"$PY" "$REPO/examples/eval_checkpoint/data_parallel_shards.py" merge "$OUT" --config "$CONFIG" --corpus "$EVAL_CORPUS" \
    --model "$SERVED_MODEL" ${LIMIT:+--limit "$LIMIT"} || RC=1
# PAPER_TABLE_MODULE: the table of the corpus (default the ScanNet one; Habitat-GS: view_agent.eval.paper_table_habitat_gs,
# whose Short / Long follow the GT path length -- the ScanNet distance bands are undefined on its rows)
"$PY" -m "${PAPER_TABLE_MODULE:-view_agent.eval.paper_table}" "$OUT/rollouts" --json "$OUT/paper_table.json" > "$OUT/paper_table.md" || RC=1
T3=$(date +%s)
# the manifest records the stack (env name, versions) and the sampling every request carried, resolved from the config
# and the overrides exactly as the evaluator resolves them; the same line heads paper_table.md
MANIFEST_OVR="$(printf '%s\n' "corpus=$EVAL_CORPUS" "${REQ_OVR[@]}" "${EVAL_OVR[@]}")" \
"$PY" - "$OUT/eval_manifest.json" "$CONFIG" <<PYEOF || true
import hashlib, json, os, re, sys, importlib.metadata as md
cfg = sys.argv[2]; root = os.environ["EVAL_CORPUS"]
files = {}
for f in ("path_to_view_test.jsonl", "view_to_path_test.jsonl", "interactive_view_planning_test.jsonl"):
    p = os.path.join(root, f)
    if os.path.isfile(p):
        b = open(p, "rb").read(); files[f] = {"sha256": hashlib.sha256(b).hexdigest(), "rows": b.count(b"\n")}
ver = {}
for pkg in ("sglang", "torch", "transformers", "verl", "flashinfer-python", "openai", "numpy", "Pillow"):
    try: ver[pkg] = md.version(pkg)
    except Exception: pass
sampling = {}
try:
    from omegaconf import OmegaConf
    from vagen.evaluation.cli import _load_config, _parse_env_specs
    ovr = [o for o in os.environ.get("MANIFEST_OVR", "").splitlines() if o]
    c = OmegaConf.to_container(_load_config(os.path.abspath(cfg), ovr), resolve=True)
    for spec in _parse_env_specs(c):
        cc = spec.chat_config or {}
        sampling[str(spec.tag_id)] = {k: cc.get(k) for k in ("temperature", "top_p", "repetition_penalty", "top_k", "max_tokens")}
except Exception as exc:
    sampling = {"error": repr(exc)}
m = re.search(r"--sampling-defaults[ =](\S+)", "$SGLANG_EXTRA")
server_defaults = m.group(1) if m else "model (SGLang default: a field the request leaves unset comes from generation_config)"
env_name = os.environ.get("VA_CONDA_ENV") or os.path.basename((os.environ.get("CONDA_DEFAULT_ENV") or os.environ.get("CONDA_PREFIX") or "").rstrip("/")) or None
import subprocess
try:                                       # the output of: python -m view_agent.utils.stack_check --json
    r = subprocess.run([sys.executable, "-m", "view_agent.utils.stack_check", "--json"], capture_output=True, text=True, timeout=300,
                       env=dict(os.environ, PYTHONPATH="$REPO/VAGEN/verl:" + os.environ.get("PYTHONPATH", "")))
    pinned = json.loads(r.stdout) if r.returncode == 0 else {"error": (r.stderr or "").strip()[-500:]}
except Exception as exc:
    pinned = {"error": repr(exc)}
json.dump({
    "conda_env": env_name, "python": sys.executable, "request_sampling": sampling, "stack_check": pinned,
    "stack_check_strict": os.environ.get("STACK_CHECK_STRICT", "0") == "1",
    "server_sampling_defaults": None if "${SERVER_URLS:-}" else server_defaults,
    "code_revision": os.environ.get("CODE_REVISION", ""), "model_path": "$MODEL_PATH", "served_model": "$SERVED_MODEL",
    "eval_tag": "$EVAL_TAG", "corpus": root, "test_files": files, "config": cfg, "limit": "${LIMIT}" or None,
    "gpus": "${EVAL_GPUS:-0,1,2,3,4,5,6,7}", "servers": $S, "tensor_parallel": $SERVER_TP,
    "data_parallel": "one server per GPU" if "$SERVER_TP" == "1" and not "${SERVER_URLS:-}" else "$S server(s) x TP$SERVER_TP",
    "evaluators": $NE, "server_urls": "${SERVER_URLS:-}" or None, "eval_overrides": os.environ.get("EVAL_OVERRIDES", "").splitlines(),
    "request_repetition_penalty": float("$REP_PENALTY") if "$REP_PENALTY" else None,
    "sglang_extra_args": "$SGLANG_EXTRA", "mem_fraction_static": float("${MEM_FRACTION:-0.7}"), "context_length": $CONTEXT_LENGTH,
    "render_url": os.environ.get("RENDER_URL", ""), "render_tls_no_verify": os.environ.get("RENDER_TLS_NO_VERIFY"),
    "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"), "software_versions": ver,
    "seconds": {"servers": $T1 - $T0, "evaluate": $T2 - $T1, "merge_table": $T3 - $T2, "total": $T3 - $T0},
}, open(sys.argv[1], "w"), indent=2)
keys = ("temperature", "top_p", "repetition_penalty")
if "error" in sampling or not sampling:
    samp = f"request sampling unresolved ({sampling.get('error', 'no envs')})"
else:
    per = {t: ", ".join(f"{k} {d.get(k)}" for k in keys) for t, d in sampling.items()}
    samp = ("every request: " + next(iter(per.values()))) if len(set(per.values())) == 1 else \
        "requests per task: " + "; ".join(f"{t}: {v}" for t, v in per.items())
pins = ("stack check: " + ("ok" if not pinned.get("mismatches") else "MISMATCH " + "; ".join(pinned["mismatches"]))
        if "error" not in pinned else "stack check: not run")
head = (f"> stack: env {env_name or '?'} (sglang {ver.get('sglang', '?')}, torch {ver.get('torch', '?')}, "
        f"transformers {ver.get('transformers', '?')}); {pins}; {samp}\n")
pt = os.path.join(os.path.dirname(sys.argv[1]), "paper_table.md")
if os.path.isfile(pt):
    lines = open(pt).read().splitlines(True)
    k = 1 if lines and lines[0].startswith("#") else 0
    open(pt, "w").write("".join(lines[:k] + (["\n"] if k else []) + [head] + lines[k:]))
PYEOF
cat "$OUT/paper_table.md"
echo "[eval_data_parallel $(ts)] done in $((T3 - T0)) s: servers $((T1 - T0)) s, evaluate $((T2 - T1)) s, merge $((T3 - T2)) s (rc $RC)"
exit $RC
