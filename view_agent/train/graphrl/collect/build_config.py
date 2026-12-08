"""Build the VAGEN evaluation config that collects the pass@N trajectory pool (D0).

    python -m view_agent.train.graphrl.collect.build_config \
        --jsonl data/viewagent15k_scannet/interactive_view_planning_train.jsonl \
        --scene-fraction 0.5 --repeats 8 --out view_agent/train/graphrl/collect/configs/d0_scannet_half_pass8.yaml

Why a generated file: the env maps a seed to a dataset row as ``seed % n_rows``, and the
evaluation runner keys resume on ``(env, seed, tag_id, model)``. Sampling one row eight
times therefore needs eight DISTINCT seed values that all land on the same row, i.e.
``row + k * n_rows`` -- a ``seed: [min, max, limit]`` directive would reuse the seed value
and collide on resume. The list is written inline as ``seed_list`` (n_rows/2 * 8 ints).

Scene subset: rows are sorted by ``scene_id`` and contiguous per scene, so the first half
of the scenes is the row prefix ``[0, cut)``; the cut is placed on a scene boundary.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def scene_prefix_cut(jsonl: Path, fraction: float) -> tuple[int, int, int]:
    scenes = [json.loads(line)["scene_id"] for line in open(jsonl)]
    order = sorted(set(scenes))
    assert scenes == sorted(scenes), "rows must be sorted by scene_id (contiguous per scene)"
    n_keep = max(1, round(len(order) * fraction))
    if n_keep >= len(order):
        return len(scenes), len(order), len(scenes)
    first_dropped = order[n_keep]
    cut = scenes.index(first_dropped)
    return cut, n_keep, len(scenes)


def build(jsonl: Path, fraction: float, repeats: int, tag: str, base_rel: str) -> dict:
    cut, n_scenes, n_rows = scene_prefix_cut(jsonl, fraction)
    seed_list = [row + k * n_rows for row in range(cut) for k in range(repeats)]
    rel_jsonl = str(jsonl)
    return {
        "defaults": [base_rel],
        "_collect": {
            "note": f"rows [0,{cut}) = first {n_scenes} scenes of {jsonl.name}; {repeats} episodes per row; "
                    f"seed = row + k*{n_rows} so every episode has its own resume key",
            "rows": cut, "scenes": n_scenes, "repeats": repeats, "n_rows_total": n_rows,
        },
        # Sampling for a policy rollout, not a deterministic evaluation: verl's rollout defaults.
        "default_chat_config": {"temperature": 1.0, "top_p": 1.0, "max_tokens": 1536, "extra_body": None},
        "run": {"backend": "openrouter", "base_seed": 0, "max_concurrent_jobs": 128,
                "resume": "skip_completed", "live_summary": True},
        "backends": {"openrouter": {"base_url": "http://127.0.0.1:8311/v1", "api_key": "EMPTY",
                                "model": "qwen3-vl-8b-instruct",
                                "max_concurrency": 128, "max_retries": 8}},
        "envs": [{
            "name": "ScanNetIVPStructured",
            "n_envs": len(seed_list),
            "tag_id": "scannet_ivp_train",
            "seed_list": seed_list,
            "split": "train",
            "max_turns": 10,
            "harness": "ivp_history",
            "response_length_per_turn": 1536,
            "config": {
                "jsonl_path": "${fileroot}/" + rel_jsonl,
                "client_url_file_path": "${fileroot}/client_url.txt",
                "image_size": [256, 256],
                "format": "graphrl",             # the training knob: perception/reasoning/answer, strict format credit
                "max_turns": 10,
                "max_actions_per_turn": 4,
            },
        }],
        "experiment": {"dump_dir": "${fileroot}/exps/collect/${eval_tag}/scannet", "default_max_turns": 10},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default="data/viewagent15k_scannet/interactive_view_planning_train.jsonl")
    ap.add_argument("--scene-fraction", type=float, default=0.5)
    ap.add_argument("--repeats", type=int, default=8)
    ap.add_argument("--tag", default="d0_scannet_half_pass8")
    ap.add_argument("--out", default="view_agent/train/graphrl/collect/configs/d0_scannet_half_pass8.yaml")
    ap.add_argument("--base", default="../../../../eval/configs/suite/_base", help="defaults entry, relative to --out's dir")
    ap.add_argument("--shards", type=int, default=1,
                    help="also write N shard configs (interleaved seed_list slices) so N client processes can "
                         "share one server and one dump dir; the evaluation client is single-process and "
                         "CPU-bound, and its live summary grows with the number of finished episodes")
    args = ap.parse_args()
    cfg = build(Path(args.jsonl), args.scene_fraction, args.repeats, args.tag, args.base)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, width=200)
    print(f"{out}: {cfg['_collect']}")
    if args.shards > 1:
        seeds = cfg["envs"][0]["seed_list"]
        for i in range(args.shards):
            part = dict(cfg)
            part["envs"] = [dict(cfg["envs"][0])]
            part["envs"][0]["seed_list"] = seeds[i::args.shards]
            part["envs"][0]["n_envs"] = len(part["envs"][0]["seed_list"])
            part["run"] = {**cfg["run"], "live_summary": False}
            shard_out = out.with_name(f"{out.stem}_shard{i}of{args.shards}{out.suffix}")
            with open(shard_out, "w") as f:
                yaml.safe_dump(part, f, sort_keys=False, width=200)
            print(f"{shard_out}: {part['envs'][0]['n_envs']} episodes")


if __name__ == "__main__":
    main()
