#!/usr/bin/env bash
# ScanNet data for ViewAgent.
#
#   bash download_data.sh client     # P2V / V2P / IVP tasks with their pre-rendered views (default)
#   bash download_data.sh tasks      # tasks without images (text, cameras, per-image hashes, re-render script)
#   bash download_data.sh render     # tasks + re-render the views locally (needs `service` and the habitat env)
#   bash download_data.sh service    # ScanNet scene meshes for the render service (~32 GB)
#   bash download_data.sh all        # client + service
#
# The corpus ends up in $VIEWAGENT_ROOT/data/scannet (the default SCANNET_CORPUS): a link to the downloaded
# package's corpus/ folder. P2V / V2P read the pre-rendered views; IVP also needs the render service (`service`).
#
# The views are Habitat-Sim renders of ScanNet meshes, so the corpus repository (tasks + pre-rendered views in its
# corpus.tar.gz) and the meshes are gated under the ScanNet Terms of Use: request access on their Hugging Face pages,
# then `hf auth login` or export HF_TOKEN. `render` downloads the corpus repository without corpus.tar.gz and rebuilds
# every view from the stored cameras, checking it against the stored pixel hash (other GPUs / drivers can differ
# slightly; the script reports any difference).
set -euo pipefail
_ENV_FILE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && git rev-parse --show-toplevel 2>/dev/null || echo "${VIEWAGENT_ROOT:-.}")/.env"
[ -f "$_ENV_FILE" ] && source "$_ENV_FILE"
: "${VIEWAGENT_ROOT:?set VIEWAGENT_ROOT to the repo root, e.g. export VIEWAGENT_ROOT=/path/to/ViewAgent}"
PY="${PY:-python}"
WHAT="${1:-client}"
DATA="$VIEWAGENT_ROOT/data"
CORPUS_REPO=MLL-Lab/ViewSuite-ScanNet   # gated: tasks, plus corpus.tar.gz = tasks + pre-rendered views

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
link_corpus() {  # link_corpus <package dir>: data/scannet -> <package dir>/corpus
    if [ -e "$DATA/scannet" ] && [ ! -L "$DATA/scannet" ]; then
        echo "$DATA/scannet exists and is not a link (a corpus you built?): move it, then re-run" >&2; exit 2
    fi
    ln -sfn "$1/corpus" "$DATA/scannet"
    echo "corpus: $DATA/scannet -> $DATA/$1/corpus"
}
client()  { hf_tar "$CORPUS_REPO" ViewSuite-ScanNet; link_corpus ViewSuite-ScanNet; }
tasks()   { hf_get "$CORPUS_REPO" ViewSuite-ScanNet; link_corpus ViewSuite-ScanNet; }
service() {  # -> data/viewagent_scannet/scans/<scene_id>/
    "$PY" -m view_agent.utils.download_targz_hf \
        --repo=MLL-Lab/viewsuite --files=viewagent_scannet.tar.gz --out="$DATA"
}
render() {
    tasks
    local scans="$DATA/viewagent_scannet/scans"
    [ -d "$scans" ] || { echo "no meshes at $scans: run '$0 service' first" >&2; exit 2; }
    PYTHONPATH="$VIEWAGENT_ROOT${PYTHONPATH:+:$PYTHONPATH}" "${HABITAT_PY:-$PY}" \
        "$DATA/ViewSuite-ScanNet/render/render_images.py" \
        --out "$DATA/ViewSuite-ScanNet/corpus" --scans "$scans" --gpu "${GPU:-0}"
}

case "$WHAT" in
    client)  client ;;
    tasks)   tasks ;;
    render)  render ;;
    service) service ;;
    all)     client; service ;;
    *) echo "usage: $0 [client|tasks|render|service|all]" >&2; exit 2 ;;
esac
