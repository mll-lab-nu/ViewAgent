"""Env yamls for the GraphRL loop (VAGEN training datasets).

    python -m view_agent.train.graphrl.rl.make_configs --out exps/rl/configs --bands 60,20,20

Writes:
  train_uniform.yaml   the D0 half of the ScanNet train scenes (rows [0, 2281) of the train
                       jsonl), every prompt once per epoch (+ random repeats up to --n-train);
                       train_b<weights>.yaml when --bands gives short,medium,long weights
  val_eval.yaml        the 560-row eval split, one prompt per row (n is set at run time)
  val_test.yaml        the 300-row test split; val_eval_test.yaml = both in one validation pass
  demo_<name>.yaml     a demonstration set: config.demo_mode + config.jsonl_path = the demo
                       jsonl written by demos.py (rows carry demo_responses)
Every spec: max_turns 10, 1536 tokens per turn, format graphrl, images 256x256, rewards
success 1.0 + turn bonus (1 - turns/10), format 0.1 (all turns strict).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import yaml

from view_agent.train.graphrl.sft_gen.graph.build import BAND_NAMES, band_of

TRAIN_JSONL = "data/viewagent15k_scannet/interactive_view_planning_train.jsonl"
EVAL_JSONL = "data/viewagent15k_scannet/interactive_view_planning_eval.jsonl"
TEST_JSONL = "data/viewagent15k_scannet/interactive_view_planning_test.jsonl"
HALF_ROWS = 2281            # first 96 of the 192 train scenes (the D0 half)


def env_config(jsonl: str, root: str, demo_mode: bool = False, dataset_root: str | None = None,
               frame_cache: bool = True) -> dict:
    cfg = {
        "jsonl_path": f"{root}/{jsonl}",
        "client_url_file_path": f"{root}/client_url.txt",
        "image_size": [256, 256],
        "format": "graphrl",
        "max_actions_per_turn": 4,
        "format_reward": 0.1,
        "per_turn_format_reward": 0.0,
        "answer_reward": 1.0,
        "turn_bonus_reward": 1.0,
        "answer_close_reward": 0.0,
        "give_answer_reward": 0.0,
    }
    if frame_cache:
        # every rendered current view is kept once per (scene, pose) -> pools need no re-render
        cfg["frame_cache"] = f"{root}/exps/rl/frames"
        cfg["frame_cache_max_gb"] = 20          # stop writing new frames past this size (dedup keeps it small anyway)
    if demo_mode:
        cfg["demo_mode"] = True
    if dataset_root:
        # Rows keep the source corpus' relative image paths; the environment resolves them
        # against dataset_root instead of the (demo) jsonl's own folder.
        cfg["dataset_root"] = dataset_root
    return cfg


def spec(name: str, n_envs: int, seed_list: list[int], jsonl: str, root: str, data_source: str,
         demo_mode: bool = False, dataset_root: str | None = None, frame_cache: bool = True) -> dict:
    return {"envs": [{
        "name": "ScanNetIVPStructured", "n_envs": n_envs, "data_source": data_source, "seed_list": seed_list,
        "max_turns": 10, "response_length_per_turn": 1536,
        "config": env_config(jsonl, root, demo_mode, dataset_root, frame_cache),
    }]}


def band_weighted_rows(rows: list[dict], weights: dict[str, float], n: int, rng: random.Random) -> list[int]:
    by_band = {b: [i for i, r in enumerate(rows) if band_of(r["view_distance"]) == b] for b in BAND_NAMES}
    out: list[int] = []
    for b in BAND_NAMES:
        want = int(round(n * weights[b]))
        pool = by_band[b]
        if not pool:
            continue
        reps = (want + len(pool) - 1) // len(pool)
        draw = [i for _ in range(reps) for i in pool]
        rng.shuffle(draw)
        out.extend(draw[:want])
    rng.shuffle(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="exps/rl/configs")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[4]), help="repo root on the training box")
    ap.add_argument("--bands", default="uniform",
                    help="'uniform' (default): every prompt of the D0 half once per epoch, shuffled, topped up with "
                         "random repeats to --n-train; or short,medium,long weights (band-weighted draws with repeats)")
    ap.add_argument("--n-train", type=int, default=HALF_ROWS, help="prompts per epoch")
    ap.add_argument("--demo-jsonl", default=None, help="write demo_<name>.yaml for this demo jsonl (path on the box)")
    ap.add_argument("--demo-name", default="demo")
    ap.add_argument("--demo-rows", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-frame-cache", action="store_true", help="pure-RL runs: do not store rollout frames")
    ap.add_argument("--suffix", default="", help="appended to the train yaml name, e.g. _nocache")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    rows = [json.loads(l) for l in open(TRAIN_JSONL, encoding="utf-8")][:HALF_ROWS]
    if args.bands == "uniform":
        # all prompts, no band weighting; extra draws only to make the epoch a round number of steps
        seeds = list(range(len(rows)))
        extra = max(0, args.n_train - len(seeds))
        seeds += [rng.randrange(len(rows)) for _ in range(extra)]
        rng.shuffle(seeds)
        seeds = seeds[: args.n_train]
        tag = "uniform"
    else:
        w = [float(x) for x in args.bands.split(",")]
        weights = {b: x / sum(w) for b, x in zip(BAND_NAMES, w)}
        seeds = band_weighted_rows(rows, weights, args.n_train, rng)
        tag = "b" + "".join(str(int(round(100 * weights[b]))) for b in BAND_NAMES)
    p = out / f"train_{tag}{args.suffix}.yaml"
    yaml.safe_dump(spec("train", len(seeds), seeds, TRAIN_JSONL, args.root, "scannet_ivp_train",
                        frame_cache=not args.no_frame_cache), p.open("w"), sort_keys=False, width=200)
    print(p, len(seeds), "prompts/epoch, bands", {b: sum(band_of(rows[i]["view_distance"]) == b for i in seeds) for b in BAND_NAMES})

    n_eval = sum(1 for _ in open(EVAL_JSONL, encoding="utf-8"))
    ev = spec("val", n_eval, list(range(n_eval)), EVAL_JSONL, args.root, "scannet_ivp_eval", frame_cache=False)
    p = out / "val_eval.yaml"
    yaml.safe_dump(ev, p.open("w"), sort_keys=False, width=200)   # eval-split frames are never used for SFT data
    print(p, n_eval, "prompts")
    n_test = sum(1 for _ in open(TEST_JSONL, encoding="utf-8"))
    te = spec("val", n_test, list(range(n_test)), TEST_JSONL, args.root, "scannet_ivp_test", frame_cache=False)
    p = out / "val_test.yaml"
    yaml.safe_dump(te, p.open("w"), sort_keys=False, width=200)
    print(p, n_test, "prompts")
    # both splits in one validation pass: metrics come out per data_source
    # (val-aux/scannet_ivp_eval/... and val-aux/scannet_ivp_test/...); the best checkpoint is picked on eval only
    p = out / "val_eval_test.yaml"
    yaml.safe_dump({"envs": ev["envs"] + te["envs"]}, p.open("w"), sort_keys=False, width=200)
    print(p, n_eval + n_test, "prompts (eval + test)")

    if args.demo_jsonl:
        n = args.demo_rows or sum(1 for _ in open(args.demo_jsonl.replace(args.root + "/", ""), encoding="utf-8"))
        p = out / f"demo_{args.demo_name}.yaml"
        d = spec("demo", n, list(range(n)), "", args.root, f"demo_{args.demo_name}", demo_mode=True)
        d["envs"][0]["config"]["jsonl_path"] = args.demo_jsonl
        yaml.safe_dump(d, p.open("w"), sort_keys=False, width=200)
        print(p, n, "demonstrations")


if __name__ == "__main__":
    main()
