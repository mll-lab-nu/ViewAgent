#!/usr/bin/env bash
# Standard render-service test: re-render 12 stored dataset views (render_check_views.json: train / eval / test
# x 2 scenes x initial+target view) through the running service and compare them pixel-wise with the dataset PNGs.
# /health only proves the balancer answers; this proves the frames are right. Run from the repo root
# after start_render_service_scannet.sh; exit code 1 when any view fails. Side-by-side images: exps/render_check/.
#   bash examples/setup/check_render_service.sh
#   MAX_DIFF=8 MIN_STD=8 bash .../check_render_service.sh      # thresholds (mean |render - dataset| on 0-255; grey std)
set -euo pipefail
[ -d VAGEN ] && [ -d view_agent ] || { echo "run from the repo root" >&2; exit 1; }
R=$PWD; [ -f .env ] && { set -a; . ./.env; set +a; }
export VIEWAGENT_ROOT=$R PYTHONPATH=$R/VAGEN:${PYTHONPATH:-}
# skip fixture scenes that are not downloaded here; a host without any scans dir (e.g. a cluster worker) checks all 12
SCANS=${SCANNET_ROOT:-$R/data/viewagent_scannet/scans}; SCANS_ARG=(); [ -d "$SCANS" ] && SCANS_ARG=(--scans-dir "$SCANS")
curl -sfk -m 5 "$(cat client_url.txt)/health" >/dev/null || { echo "render service not answering ($(cat client_url.txt 2>/dev/null))" >&2; exit 1; }
${VIEWAGENT_PY:-python} -m view_agent.train.graphrl.eval.render_check --root "$R" --client-url-file "$R/client_url.txt" \
    --render-token "${RENDER_SERVICE_TOKEN:-}" --out "$R/exps/render_check" --max-diff "${MAX_DIFF:-8}" --min-std "${MIN_STD:-8}" \
    "${SCANS_ARG[@]}" "$@"
