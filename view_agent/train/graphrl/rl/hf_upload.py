"""Download ViewAgent checkpoints from a Hub collection repo (``<namespace>/viewagent``, a folder per model).

UPLOADS ARE DISABLED: pushing to the Hugging Face Hub is not allowed for this project (organization policy).
``upload_dir`` and ``rename_folder`` raise ``HubUploadDisabled``; keep checkpoints on local or shared storage.
Only ``--download`` works.


    python -m view_agent.train.graphrl.rl.hf_upload --dir ~/runs/nemi_e2 --name nemi_sft_epoch_2 --note "..."
    python -m view_agent.train.graphrl.rl.hf_upload --download nemi_sft_e2 --repo owner/viewagent   # -> exps/models/nemi_sft_e2

Folder names: ``<algo>[_variant]_<stage>_e<k>[_final|_best]`` with stage sft|rl: ``nemi_sft_e0`` (SFT
from the D0 rollouts), ``nemi_rl_e1_final`` / ``_best`` (RL stage 1), ``scene_nemi_sft_e1`` (SFT after
RL stage 1) ... Algorithms: her, her_cur, her_cur_graph, graph, nemi, graph_nemi, scene_nemi. The repo holds
checkpoints only (HF weights + processor files per folder; no README, no model cards). Repo: --repo (the scripts pass HF_REPO from .env), default "viewagent" under the token's user. LLaMA-Factory's README.md,
trainer logs and checkpoint-*/ folders are skipped.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

IGNORE = ["checkpoint-*/*", "global_step_*/*", "*.log", "trainer_log.jsonl", "README.md", "MODELCARD.md", "training_args.bin", "*.png", "*.json.bak"]


class HubUploadDisabled(RuntimeError):
    """Raised by every write to the Hugging Face Hub: uploads are not allowed (organization policy)."""


HUB_UPLOADS_DISABLED = ("Uploading to the Hugging Face Hub is disabled for this project (organization policy); "
                        "keep checkpoints on local or shared storage. Downloads still work.")


def repo_id(repo: str | None = None, namespace: str | None = None) -> str:
    """The collection repo: ``repo`` as ``owner/name``, or ``name`` under ``namespace`` (default: the
    token's user). Callers pass it explicitly (the shell scripts read HF_REPO from .env and hand it over)."""
    repo = repo or "viewagent"
    if "/" in repo:
        return repo
    return f"{namespace or HfApi().whoami()['name']}/{repo}"


def rename_folder(api: HfApi, rid: str, old: str, new: str) -> None:
    """Disabled: a rename is a commit to the Hub."""
    raise HubUploadDisabled(HUB_UPLOADS_DISABLED)


def upload_dir(directory: str, name: str, note: str = "", namespace: str | None = None, private: bool = False,
               repo: str | None = None, retries: int = 4) -> str:
    """Disabled: uploading to the Hugging Face Hub is not allowed (organization policy)."""
    raise HubUploadDisabled(HUB_UPLOADS_DISABLED)


def download_model(name: str, namespace: str | None = None, repo: str | None = None,
                   local_root: str | None = None) -> str:
    """Fetch one folder of the collection; returns the local model directory."""
    rid = repo_id(repo, namespace)
    root = local_root or os.path.join("exps", "models")
    snapshot_download(rid, allow_patterns=[f"{name}/*"], local_dir=root)
    path = os.path.join(root, name)
    if not os.path.isfile(os.path.join(path, "config.json")):
        raise FileNotFoundError(f"{rid}/{name} has no config.json (folder missing on the Hub?)")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", help="checkpoint folder to upload")
    ap.add_argument("--name", help="folder name in the collection, e.g. nemi_sft_epoch_2")
    ap.add_argument("--note", default="")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--download", metavar="NAME", help="fetch this folder to ~/models/viewagent/NAME and print the path")
    ap.add_argument("--rename", nargs=2, metavar=("OLD", "NEW"), help="rename a folder inside the collection (server-side copy)")
    ap.add_argument("--repo", default="viewagent", help="collection repo, owner/name (the scripts pass HF_REPO from .env) or a name under the token's user")
    args = ap.parse_args()
    if args.download:
        print(download_model(args.download, repo=args.repo))
    elif args.rename:
        raise SystemExit(HUB_UPLOADS_DISABLED)
    else:
        if not (args.dir and args.name):
            ap.error("--dir and --name are required to upload")
        raise SystemExit(HUB_UPLOADS_DISABLED)


if __name__ == "__main__":
    main()
