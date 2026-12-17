#!/usr/bin/env bash
# Habitat-GS data for ViewAgent.
#
#   bash download_data.sh client    # P2V / V2P / IVP tasks with their pre-rendered views (default)
#   bash download_data.sh tasks     # tasks without images (text, cameras, per-image hashes, re-render script)
#   bash download_data.sh render    # tasks + re-render the views locally (needs `service` and a CUDA GPU)
#   bash download_data.sh service   # gs_scenes splat corpus for the render service (~30 GB)
#   bash download_data.sh all       # client + service
#
# The corpus ends up in $VIEWAGENT_ROOT/data/habitat_gs (the default HABITAT_GS_CORPUS): a link to the downloaded
# package's corpus/ folder. IVP also needs the render service (`service`).
#
# The splat corpus (RukawaY/gs_scenes) is served in place rather than unpacked, so it is a repo snapshot, not a
# tarball: data/gs_scenes/{train,val}/... + *.scene_dataset_config.json. It is the Habitat-GS GS dataset:
# scene01-scene65 are the Habitat-GS authors' own reconstructions; the 64 interior_* scenes are converted copies
# (with navmesh) of InteriorGS scenes, so read and accept the InteriorGS Terms of Use
# (https://github.com/manycore-research/InteriorGS) before downloading or using them, or the views rendered from
# them. The corpus repository (tasks + pre-rendered views in its corpus.tar.gz) is gated under those terms:
# request access on its Hugging Face page, then `hf auth login` or export HF_TOKEN. Override the scenes'
# destination with HABITAT_GS_ROOT.
set -euo pipefail
_ENV_FILE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && git rev-parse --show-toplevel 2>/dev/null || echo "${VIEWAGENT_ROOT:-.}")/.env"
[ -f "$_ENV_FILE" ] && source "$_ENV_FILE"
: "${VIEWAGENT_ROOT:?set VIEWAGENT_ROOT to the repo root, e.g. export VIEWAGENT_ROOT=/path/to/ViewAgent}"
PY="${PY:-python}"
WHAT="${1:-client}"
DATA="$VIEWAGENT_ROOT/data"
GS_ROOT="${HABITAT_GS_ROOT:-$DATA/gs_scenes}"
CORPUS_REPO=MLL-Lab/ViewSuite-Habitat-GS   # gated: tasks, plus corpus.tar.gz = tasks + pre-rendered views

verify() {  # verify <dir>: every file listed in <dir>/SHA256SUMS is present and intact
    (cd "$1" && sha256sum -c --quiet SHA256SUMS) || {
        echo "download incomplete or damaged: $1 (re-run the same command to resume)" >&2; exit 1; }
}
hf_get() {  # hf_get <repo> <dir>: the repository without its corpus.tar.gz (a few dozen files), checked
    "$PY" -m view_agent.utils.download_snapshot_hf --repo="$1" --out="$DATA/$2" --ignore=corpus.tar.gz
    verify "$DATA/$2"
}
hf_tar() {  # hf_tar <repo> <dir>: the repository's corpus.tar.gz, unpacked to <dir>/corpus and checked
    "$PY" -m view_agent.utils.download_targz_hf --repo="$1" --files=corpus.tar.gz --out="$DATA/$2"
    verify "$DATA/$2/corpus"
}
link_corpus() {  # link_corpus <package dir>: data/habitat_gs -> <package dir>/corpus
    if [ -e "$DATA/habitat_gs" ] && [ ! -L "$DATA/habitat_gs" ]; then
        echo "$DATA/habitat_gs exists and is not a link (a corpus you built?): move it, then re-run" >&2; exit 2
    fi
    ln -sfn "$1/corpus" "$DATA/habitat_gs"
    echo "corpus: $DATA/habitat_gs -> $DATA/$1/corpus"
}
client()  { hf_tar "$CORPUS_REPO" ViewSuite-Habitat-GS; link_corpus ViewSuite-Habitat-GS; }
tasks()   { hf_get "$CORPUS_REPO" ViewSuite-Habitat-GS; link_corpus ViewSuite-Habitat-GS; }
service() {
    echo "Note: this includes converted copies of 64 InteriorGS scenes (interior_*). Read and accept the" \
         "InteriorGS Terms of Use first: https://github.com/manycore-research/InteriorGS" >&2
    "$PY" -m view_agent.utils.download_snapshot_hf \
        --repo=RukawaY/gs_scenes --revision=ed92c666c45c16750b8bb062a835aac21326f51e \
        --allow="train/**,val/**,*.scene_dataset_config.json,README.md" \
        --out="$GS_ROOT"
}
render() {
    tasks
    [ -d "$GS_ROOT/train" ] || { echo "no scenes at $GS_ROOT: run '$0 service' first" >&2; exit 2; }
    PYTHONPATH="$VIEWAGENT_ROOT${PYTHONPATH:+:$PYTHONPATH}" "${HABITAT_GS_PY:-$PY}" \
        "$DATA/ViewSuite-Habitat-GS/render/render_images.py" \
        --out "$DATA/ViewSuite-Habitat-GS/corpus" --gs-root "$GS_ROOT" --gpu "${GPU:-0}"
}

case "$WHAT" in
    client)  client ;;
    tasks)   tasks ;;
    render)  render ;;
    service) service ;;
    all)     client; service ;;
    *) echo "usage: $0 [client|tasks|render|service|all]" >&2; exit 2 ;;
esac
