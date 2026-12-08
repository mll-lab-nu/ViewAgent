"""Random-policy baseline on the nine test tasks, run offline through the real environments.

    python -m view_agent.eval.random_baseline --seeds 5 --json exps/eval/random_policy/summary.json

No model and no render service. The policy never looks at an observation, so each IVP
environment runs with ``_render_current`` replaced by a blank frame: camera motion, action
parsing and pose grading are the environments' own code, only the pixels are missing.

Policy:

- **P2V / V2P**: answer a letter drawn uniformly from the question's options (always 4).
- **IVP**: draw the number of navigation turns uniformly from ``0 .. max_turns - 1``; on each
  of them take ``1 .. max_actions_per_turn`` navigation actions drawn uniformly from the
  environment's navigation set; then ``submit`` the current camera pose. Every episode
  therefore submits within the turn limit.

Short / Long use the same ground-truth action length as ``summarize.py``
(``gt_action_len``); Short is ``<= 5``. ``short_d`` / ``long_d`` split by the paper's unified view
distance instead (``analysis.pair_geometry``; Short is d < 3). Results are averaged over ``--seeds`` policy seeds
(dataset rows are always all of them) and reported with their standard deviation.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from view_agent.envs import get_env_cls
from view_agent.eval.analysis import SHORT_D, pair_geometry
from view_agent.eval.summarize import gt_action_len

CORPORA = {
    "scannet": ("viewagent15k_scannet", "ScanNet"),
    "ai2thor": ("viewagent15k_ai2thor", "Ai2Thor"),
    "habitat_gs": ("viewagent15k_habitat_gs", "HabitatGS"),
}
TASK_FILES = {"p2v": "path_to_view_test.jsonl", "v2p": "view_to_path_test.jsonl",
              "ivp": "interactive_view_planning_test.jsonl"}
TASK_CLASS = {"p2v": "P2V", "v2p": "V2P", "ivp": "IVP"}
SHORT_MAX = 5
MAX_TURNS = 10
MAX_ACTIONS_PER_TURN = 4


def _rows(jsonl: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in open(jsonl, encoding="utf-8") if line.strip()]


def _env(corpus: str, task: str, jsonl: Path):
    cls = get_env_cls(f"{CORPORA[corpus][1]}{TASK_CLASS[task]}")
    config: Dict[str, Any] = {"jsonl_path": str(jsonl), "image_size": [256, 256], "format": "answer"}
    if task == "ivp":
        config.update({"client_url": "http://127.0.0.1:9", "max_turns": MAX_TURNS,
                       "max_actions_per_turn": MAX_ACTIONS_PER_TURN})
    env = cls(config)
    if task == "ivp":
        size = tuple(getattr(env, "image_size", None) or (256, 256))

        async def blank(width: Optional[int] = None, height: Optional[int] = None) -> Image.Image:
            return Image.new("RGB", (int(size[0]), int(size[1])))

        env._render_current = blank  # the policy is blind; everything else is the real env
    return env


async def _mcq_episode(env, idx: int, rng: random.Random) -> bool:
    await env.reset(seed=idx)
    letter = rng.choice("ABCD")
    _obs, _reward, _done, info = await env.step(f"<answer>{letter}</answer>")
    return bool(info.get("success"))


async def _ivp_episode(env, idx: int, rng: random.Random) -> Tuple[bool, int]:
    await env.reset(seed=idx)
    actions = list(env.NAVIGATION_ACTIONS)
    nav_turns = rng.randrange(0, MAX_TURNS)          # 0..9, leaves the last turn for submit
    for _ in range(nav_turns):
        batch = [rng.choice(actions) for _ in range(rng.randint(1, MAX_ACTIONS_PER_TURN))]
        _obs, _r, done, _info = await env.step("<answer>" + "|".join(batch) + "</answer>")
        if done:
            return False, nav_turns
    pose = env.current_pose6()
    blob = ",".join(f"{float(v):.4f}" for v in pose)
    _obs, _r, _done, info = await env.step(f"<answer>submit({blob})</answer>")
    return bool(info.get("success")), nav_turns + 1


async def run_task(root: Path, corpus: str, task: str, seed: int) -> Dict[str, Any]:
    jsonl = root / "data" / CORPORA[corpus][0] / TASK_FILES[task]
    rows = _rows(jsonl)
    ivp_rows = {r["sample_id"]: r for r in _rows(jsonl.with_name(TASK_FILES["ivp"]))}
    env = _env(corpus, task, jsonl)
    rng = random.Random(f"{seed}-{corpus}-{task}")
    short, long_, turns = [], [], []
    short_d, long_d = [], []
    try:
        for idx, row in enumerate(rows):
            if task == "ivp":
                ok, t = await _ivp_episode(env, idx, rng)
                turns.append(t)
            else:
                ok = await _mcq_episode(env, idx, rng)
            length = gt_action_len(row)
            (short if length is not None and length <= SHORT_MAX else long_).append(ok)
            d = pair_geometry(ivp_rows[row["sample_id"]], corpus)["unified_dist"]
            (short_d if d < SHORT_D else long_d).append(ok)
    finally:
        await env.close()
    rate = lambda xs: 100.0 * sum(xs) / len(xs) if xs else None
    return {"n": len(rows), "n_short": len(short), "n_long": len(long_),
            "short": rate(short), "long": rate(long_), "all": rate(short + long_),
            "short_d": rate(short_d), "long_d": rate(long_d), "n_short_d": len(short_d),
            "avg_turns": statistics.mean(turns) if turns else 1.0}


async def main_async(root: Path, seeds: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {"policy": __doc__.split("Policy:")[1].split("Short / Long")[0].strip(),
                           "seeds": seeds, "tasks": {}}
    for corpus in CORPORA:
        for task in TASK_FILES:
            runs = [await run_task(root, corpus, task, s) for s in range(seeds)]
            agg: Dict[str, Any] = {k: runs[0][k] for k in ("n", "n_short", "n_long")}
            for key in ("short", "long", "all", "short_d", "long_d", "avg_turns"):
                vals = [r[key] for r in runs if r[key] is not None]
                agg[key] = statistics.mean(vals) if vals else None
                agg[f"{key}_std"] = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            out["tasks"][f"{corpus}_{task}"] = agg
            print(f"{corpus}_{task:3s} n={agg['n']:3d} S={agg['short']:.1f}±{agg['short_std']:.1f} "
                  f"L={agg['long']:.1f}±{agg['long_std']:.1f} All={agg['all']:.1f}±{agg['all_std']:.1f} "
                  f"turns={agg['avg_turns']:.2f}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5, help="policy seeds to average")
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("VIEWAGENT_ROOT", ".")))
    ap.add_argument("--json", type=Path, default=None, help="write the summary here")
    args = ap.parse_args()
    summary = asyncio.run(main_async(args.root.resolve(), args.seeds))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=2))
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
