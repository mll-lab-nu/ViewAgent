#!/usr/bin/env bash
# Local smoke of the View Graph Distillation pipeline (no cluster):
#   tests    unit + golden tests (no GPU, no render service)
#   collect  random-policy episodes on N_SCENES train scenes against the render service
#   graph    persistent graph + round snapshot + replay validity (merged and chain variants)
#   data     SFT datasets: random_graph (merged), traj_relabel (chains), success_only (success graph)
#   sft      a short LLaMA-Factory run on the merged-graph dataset (SMALL_MODEL, $GPUS)
#   full     the controller end to end, graph variant: PPO 2 steps with recording + graph daemon ->
#            graph -> data -> SFT (skipped while the policy has no multi-edge paths) -> final PPO
#   full_rg  the controller end to end, random_graph variant: PPO 2 steps + random collector ->
#            graph -> data -> LLaMA-Factory SFT from the RL weights -> final PPO from the SFT
#            model -> best dev step (ckpt_keeper)
#
#   SMOKE=/tmp/vgd_smoke GPUS=4,5 STAGES="tests collect graph data sft" bash launch/smoke.sh
set -euo pipefail
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)
SMOKE=${SMOKE:-/tmp/vgd_smoke}
STAGES=${STAGES:-"tests collect graph data sft"}
PY=${PY:-python3}                                  # numpy/scipy/PIL/yaml + LLaMA-Factory deps (transformers, deepspeed, flash-attn)
VAGEN_PY=${VAGEN_PY:-python3}                      # verl + sglang (full stage only)
GPUS=${GPUS:-0,1}
SRC=${SRC:-$R/data/scannet}   # the ScanNet corpus (protocol: paper rows)
N_SCENES=${N_SCENES:-3}; EPISODES=${EPISODES:-60}
CLIENT_URL=${CLIENT_URL:-http://127.0.0.1:10100}
SMALL_MODEL=${SMALL_MODEL:-Qwen/Qwen2.5-VL-3B-Instruct}
export RENDER_TLS_NO_VERIFY=1 DISABLE_VERSION_CHECK=1 PYTHONPATH="$R:$R/VAGEN${PYTHONPATH:+:$PYTHONPATH}"
export LF_CLI=${LF_CLI:-"$PY -m llamafactory.cli"}
EXP=$SMOKE/exps/smoke_random_graph
mkdir -p "$SMOKE/data" "$SMOKE/cfg"
has() { [[ " $STAGES " == *" $1 "* ]]; }

if has tests; then
  "$PY" -m pytest -q "$R/view_agent/train/graphrl/vgd/tests"
fi

"$PY" - "$SRC" "$SMOKE" "$N_SCENES" <<'EOF'
import json, sys
src, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = [json.loads(l) for l in open(f"{src}/interactive_view_planning_train.jsonl")]
scenes = list(dict.fromkeys(r["scene_id"] for r in rows))[:n]
with open(f"{out}/data/train_subset.jsonl", "w") as f:
    for r in rows:
        if r["scene_id"] in scenes:
            f.write(json.dumps(r) + "\n")
with open(f"{out}/data/dev_subset.jsonl", "w") as f:
    for l in open(f"{src}/interactive_view_planning_dev.jsonl").readlines()[:8]:
        f.write(l)
EOF
cat > "$SMOKE/cfg/smoke.yaml" <<EOF
inherit: $R/view_agent/train/graphrl/vgd/configs/base.yaml
experiment: {name: smoke_random_graph, root: $SMOKE/exps}
model: $SMALL_MODEL
cluster: {nnodes: 1, gpus_per_node: $(tr ',' '\n' <<<"$GPUS" | wc -l), vagen_python: $VAGEN_PY}
data:
  train_jsonl: $SMOKE/data/train_subset.jsonl
  dev_jsonl: $SMOKE/data/dev_subset.jsonl
  dataset_root: $SRC
  client_url: $CLIENT_URL
  dev_subset_file: null
  dev_subset: 4
variant: random_graph
distill:
  random_collect: {episodes_per_iter: $EPISODES, concurrency: 16}
EOF
"$PY" -c "
from pathlib import Path
from view_agent.train.graphrl.vgd.controller import load_config, finalize_config, Pipeline
Pipeline(finalize_config(load_config(Path('$SMOKE/cfg/smoke.yaml')))).write_configs()"

if has collect; then
  "$PY" -m view_agent.train.graphrl.vgd.random_collect --config "$EXP/config.yaml" --iteration 0 --out "$EXP/trajectories/random_iter0"
fi
if has graph; then
  "$PY" -m view_agent.train.graphrl.vgd.graph_update --graph "$EXP/graph" --traj "$EXP/trajectories/random_iter0" \
      --tag iter0 --snapshot iter0 --validity --env-config "$EXP/configs/env_config.json"
  "$PY" -m view_agent.train.graphrl.vgd.graph_update --graph "$EXP/graph_chain" --traj "$EXP/trajectories/random_iter0" \
      --no-merge --tag iter0 --snapshot iter0 --validity --env-config "$EXP/configs/env_config.json"
fi
if has data; then
  "$PY" -m view_agent.train.graphrl.vgd.sft_build --config "$EXP/config.yaml" --iteration 0 --out "$EXP/iter_000/sft_data" --graph "$EXP/graph/snapshots/iter0"
  sed 's/^variant: random_graph/variant: traj_relabel/' "$EXP/config.yaml" > "$SMOKE/cfg/resolved_traj.yaml"
  "$PY" -m view_agent.train.graphrl.vgd.sft_build --config "$SMOKE/cfg/resolved_traj.yaml" --iteration 0 --out "$EXP/iter_000/sft_data_traj" --graph "$EXP/graph_chain/snapshots/iter0"
  # success_only: a graph of the successful episodes only (random play rarely has any) + their demos
  "$PY" -m view_agent.train.graphrl.vgd.graph_update --graph "$EXP/graph_success" --traj "$EXP/trajectories/random_iter0" \
      --success-only --tag iter0 --snapshot iter0
  sed 's/^variant: random_graph/variant: success_only/' "$EXP/config.yaml" > "$SMOKE/cfg/resolved_succ.yaml"
  "$PY" -m view_agent.train.graphrl.vgd.sft_build --config "$SMOKE/cfg/resolved_succ.yaml" --iteration 0 --out "$EXP/iter_000/sft_data_succ" \
      --graph "$EXP/graph_success/snapshots/iter0" --traj "$EXP/trajectories/random_iter0"
  "$PY" -m view_agent.train.graphrl.vgd.report --exp "$EXP"
fi
if has sft; then
  CUDA_VISIBLE_DEVICES=$GPUS "$PY" -m view_agent.train.graphrl.vgd.launch_sft --model "$SMALL_MODEL" --data "$EXP/iter_000/sft_data" \
      --out "$EXP/iter_000/sft" --epochs 2 --nnodes 1 --gpus-per-node "$(tr ',' '\n' <<<"$GPUS" | wc -l)" --launcher local \
      --grad-accum 2 --override logging_steps=2
fi
if has full; then
  CUDA_VISIBLE_DEVICES=$GPUS "$VAGEN_PY" -m view_agent.train.graphrl.vgd.controller --config "$SMOKE/cfg/smoke.yaml" \
      experiment.name=smoke_full variant=graph schedule.iterations=1 rl.steps=2 rl.train_batch=8 rl.mini_batch=8 \
      rl.micro_batch_per_gpu=1 rl.max_response_length=4096 rl.gpu_memory_utilization=0.35 rl.save_freq=2 rl.test_freq=2 \
      rl.val_before_train=false final_rl.steps=2 sft.epochs=1 sft.global_batch=4 distill.planning.per_scene=5
fi
if has full_rg; then
  CUDA_VISIBLE_DEVICES=$GPUS "$VAGEN_PY" -m view_agent.train.graphrl.vgd.controller --config "$SMOKE/cfg/smoke.yaml" \
      experiment.name=smoke_full_rg variant=random_graph schedule.iterations=1 rl.steps=2 rl.train_batch=8 rl.mini_batch=8 \
      rl.micro_batch_per_gpu=1 rl.max_response_length=4096 rl.gpu_memory_utilization=0.35 rl.save_freq=2 rl.test_freq=2 \
      rl.val_before_train=false final_rl.steps=2 final_rl.val_before_train=true sft.epochs=1 sft.global_batch=4 \
      distill.planning.per_scene=5 distill.random_collect.episodes_per_iter=$EPISODES
fi
