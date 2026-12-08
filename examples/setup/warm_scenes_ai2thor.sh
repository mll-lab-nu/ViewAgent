#!/usr/bin/env bash
# Load scenes into a running AI2-THOR render service in small waves (one empty render request per scene).
#   URL=http://127.0.0.1:8823 SCENES=exps/ai2thor_scenes_train_dev.txt PAR=8 bash examples/setup/warm_scenes_ai2thor.sh
set -euo pipefail
URL=${URL:?service url}; SCENES=${SCENES:?scene file}; PAR=${PAR:-8}
t0=$(date +%s)
xargs -P "$PAR" -I{} sh -c 'curl -sk -m 600 -o /dev/null -w "{} %{http_code} %{time_total}s\n" -F "meta={\"scene_id\":\"{}\",\"tasks\":[]}" "$0/render"' "$URL" < "$SCENES"
echo "warmed $(wc -w < "$SCENES") scenes in $(( $(date +%s) - t0 )) s"
