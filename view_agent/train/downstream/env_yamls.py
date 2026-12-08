"""VAGEN env-spec yamls of the downstream GRPO runs (paper Table 7 / App. D.2, Table 26).

    python -m view_agent.train.downstream.env_yamls --task p2v_v2p --corpus <ScanNet corpus> --out-dir <dir>
    python -m view_agent.train.downstream.env_yamls --task mindcube --corpus <MindCube root> --out-dir <dir>

writes ``<dir>/train_<task>.yaml`` (the rows that train) and ``<dir>/val_<task>.yaml`` (the held-out slice of
the train split, :mod:`view_agent.train.downstream.splits`) and prints their paths as JSON. The VGD controller
runs them as its final RL stage (``env.train_yaml`` / ``env.val_yaml``; configs in ``configs/``).

Every row is one single-turn episode of the task's evaluation environment, so the training prompt is the
evaluation prompt (images, system prompt, format instruction):

- ``p2v_v2p``: ScanNetP2V + ScanNetV2P exactly as ``view_agent/eval/configs/scannet_dev.yaml``
  (native 256 x 256 renders, ``action_legacy`` = the paper's App. A.6 prompt,
  ``<think>..</think><action>answer(x)</action>``, no snapping note), trained jointly from the same split;
  reward 0.1 x format + 0.9 x answer (App. D.2);
- ``mindcube``: :class:`view_agent.envs.mindcube.env.MindCube` (512 x 512, ``eval_mode``), reward
  0.2 x format + 0.8 x answer.

Format = a parseable single ``answer(x)`` in the first ``<action>`` block; answer = its first character equals
the key case-insensitively (only checked with a valid format) -- :class:`McqEnv`'s rule, the one the evaluation
scores with. ``response_length_per_turn`` 2048 as the paper's env yamls (the turn's cap is the smaller of it and
``data.max_response_length``: 2000 for P2V / V2P, 4000 for MindCube). No stop strings: generation ends at EOS or
the cap, as in the evaluation (VAGEN's default stop ``</answer>`` is not a tag of these formats).

A row is selected by its seed (the env reads row ``seed % rows``). V2P seeds are offset by a multiple of the file's
row count so that P2V and V2P episodes stay distinct in the validation dumps (``env_seed``), which the checkpoint
keeper averages per seed: P2V row i has seed i, V2P row i has seed i + 1000 * rows.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import yaml

from view_agent.train.downstream.splits import (MINDCUBE_TRAIN, P2V_TRAIN, SPLIT_DIR, UNIT_FNS, V2P_TRAIN,
                                                check_parallel, load_split, partition, read_rows)

SEED_OFFSET_FACTOR = 1000
RESPONSE_LENGTH_PER_TURN = 2048

TASKS: Dict[str, Dict[str, Any]] = {
    "p2v_v2p": {
        "split": "scannet_p2v_v2p.json",
        # (registry name, data_source, train file, seed offset index)
        "envs": [("ScanNetP2V", "p2v", P2V_TRAIN, 0), ("ScanNetV2P", "v2p", V2P_TRAIN, 1)],
        "config": {"image_size": [256, 256], "format": "action_legacy", "is_snap_every_step": False,
                   "format_reward": 0.1, "answer_reward": 0.9},
    },
    "mindcube": {
        "split": "mindcube.json",
        "envs": [("MindCube", "mindcube", MINDCUBE_TRAIN, 0)],
        "config": {"image_size": [512, 512], "format": "eval_mode", "format_reward": 0.2, "answer_reward": 0.8},
        "dataset_root": True,
    },
}


def _spec(name: str, source: str, seeds: List[int], config: Dict[str, Any]) -> Dict[str, Any]:
    return {"name": name, "data_source": source, "n_envs": len(seeds), "seed_list": seeds, "max_turns": 1,
            "response_length_per_turn": RESPONSE_LENGTH_PER_TURN, "stop_strings": [], "config": config}


def build_specs(task: str, corpus: Path, split_file: Path | None = None, verify: bool = True) -> Dict[str, Any]:
    """{"train": {"envs": [...]}, "val": {"envs": [...]}, "rows": {...}} for ``task`` on ``corpus``."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}: one of {sorted(TASKS)}")
    t = TASKS[task]
    corpus = Path(corpus).resolve()
    split = load_split(split_file or SPLIT_DIR / t["split"], corpus, verify=verify)
    unit = UNIT_FNS[split["unit"]]
    train_envs, val_envs, rows, files = [], [], {}, []
    for name, source, rel, k in t["envs"]:
        path = corpus / rel
        data = read_rows(path)
        files.append(data)
        tr, va = partition(data, split["heldout_units"], unit)
        off = k * SEED_OFFSET_FACTOR * len(data)
        cfg = {"jsonl_path": str(path), **copy.deepcopy(t["config"])}
        if t.get("dataset_root"):
            cfg["dataset_root"] = str(corpus)
        train_envs.append(_spec(name, source, [i + off for i in tr], copy.deepcopy(cfg)))
        val_envs.append(_spec(name, source, [i + off for i in va], copy.deepcopy(cfg)))
        rows[source] = {"train": len(tr), "val": len(va), "file_rows": len(data)}
    for other in files[1:]:      # P2V + V2P: one held-out slice of the same view pairs
        check_parallel(files[0], other)
    return {"train": {"envs": train_envs}, "val": {"envs": val_envs}, "rows": rows, "split": split["name"]}


def write_yamls(task: str, corpus: Path, out_dir: Path, split_file: Path | None = None) -> Dict[str, Any]:
    specs = build_specs(task, corpus, split_file)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for kind in ("train", "val"):
        p = out_dir / f"{kind}_{task}.yaml"
        tmp = p.with_suffix(".yaml.tmp")
        tmp.write_text(yaml.safe_dump(specs[kind], sort_keys=False, width=200, default_flow_style=None))
        tmp.replace(p)
        paths[kind] = str(p.resolve())
    return {**paths, "rows": specs["rows"], "split": specs["split"]}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--split", type=Path, default=None, help="split json (default: splits/<task's split>)")
    a = ap.parse_args(argv)
    print(json.dumps(write_yamls(a.task, a.corpus, a.out_dir, a.split)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
