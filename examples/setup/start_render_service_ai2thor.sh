#!/usr/bin/env bash
# AI2-THOR render service of the default setting (Ai2ThorZupIVP; examples/build_data_ai2thor, eval_zero_shot,
# eval_checkpoint, ai2thor_main_method): 256 x 256 renders, 90 deg FOV, one resident AI2-THOR controller per listed
# scene. CPU lavapipe by default, so no GPU graphics context is opened
# (view_agent/envs/ai2thor/README.md, "Z-up setup").
#
#   SCENES=<file | comma list> PORT=8823 bash examples/setup/start_render_service_ai2thor.sh    # start, background
#   SCENES=... PORT=8823 bash examples/setup/start_render_service_ai2thor.sh stop
# Scene lists from the split of examples/build_data_ai2thor (one scene per line):
#   python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); print("\n".join(s["train"]+s["dev"]))' \
#     examples/build_data_ai2thor/scene_split.json > exps/ai2thor_scenes_train_dev.txt     # training (train + dev)
#   ... print("\n".join(s["test"])) ... > exps/ai2thor_scenes_test.txt                        # test evaluation
# Env: AI2THOR_PY (python with ai2thor 5.0 + view_agent), AI2THOR_RENDER_BACKEND (lavapipe | vulkan),
#      AI2THOR_LVP_ICD (lavapipe's ICD json; Mesa built with -Dvulkan-drivers=swrast), LP_NUM_THREADS (2),
#      HOST (127.0.0.1), PORT (8823), TLS=1 (HTTPS with TLS_KEY / TLS_CERT; clients set RENDER_TLS_NO_VERIFY=1 for a
#      self-signed pair), MAX_PROCESS (1), MAX_WORKERS (controller slots per process, default #scenes + 1),
#      MAX_INFLIGHT (concurrent renders, 0 = unlimited), WARM=0 (size the slots but load no scene at start; then
#      warm_scenes_ai2thor.sh loads them in waves). Log and pid: exps/render_ai2thor/svc_<port>.{log,pid}.
# Throughput we measured with lavapipe: ~160 ms and ~0.37 CPU-s per frame per controller, ~1 GB RSS per controller.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO"
[ -f .env ] && { set -a; . ./.env; set +a; }
PORT=${PORT:-8823}; HOST=${HOST:-127.0.0.1}; TLS=${TLS:-0}
D=$REPO/exps/render_ai2thor; mkdir -p "$D"
if [ "${1:-}" = stop ]; then
  [ -s "$D/svc_$PORT.pid" ] && kill -TERM "$(cat "$D/svc_$PORT.pid")" 2>/dev/null && echo "stopped :$PORT (check that no thor-CloudRendering child is left)"
  exit 0
fi
PY=${AI2THOR_PY:-python3}
SCENES=${SCENES:?SCENES=<scene file or comma list>}
MAX_PROCESS=${MAX_PROCESS:-1}
if [ -f "$SCENES" ]; then SCENES=$(readlink -f "$SCENES"); N=$(wc -w < "$SCENES"); else N=$(tr ',' '\n' <<<"$SCENES" | grep -c .); fi
MAX_WORKERS=${MAX_WORKERS:-$(( (N + MAX_PROCESS - 1) / MAX_PROCESS + 1 ))}
WARM_ARGS=(--warm_scenes="$SCENES"); [ "${WARM:-1}" = 0 ] && WARM_ARGS=()
TLS_ARGS=(); [ "$TLS" = 1 ] && TLS_ARGS=(--ssl_keyfile="${TLS_KEY:?TLS_KEY}" --ssl_certfile="${TLS_CERT:?TLS_CERT}")
PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" AI2THOR_RENDER_BACKEND=${AI2THOR_RENDER_BACKEND:-lavapipe} \
LP_NUM_THREADS=${LP_NUM_THREADS:-2} UNIFIED_MAX_INFLIGHT=${MAX_INFLIGHT:-0} \
nohup "$PY" -m view_agent.envs.ai2thor._common.service.service --host="$HOST" --port="$PORT" \
    --width=256 --height=256 --fieldOfView=90 --gpu_ids=0 --max_process="$MAX_PROCESS" \
    --max_workers="$MAX_WORKERS" "${WARM_ARGS[@]}" "${TLS_ARGS[@]}" > "$D/svc_$PORT.log" 2>&1 &
echo $! > "$D/svc_$PORT.pid"
echo "started pid $(cat "$D/svc_$PORT.pid") on $HOST:$PORT (tls $TLS), $N scenes, $((MAX_PROCESS * MAX_WORKERS)) slots; log $D/svc_$PORT.log"
echo "health: curl -s$([ "$TLS" = 1 ] && echo k) http$([ "$TLS" = 1 ] && echo s)://$HOST:$PORT/health"
