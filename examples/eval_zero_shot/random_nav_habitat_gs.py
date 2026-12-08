"""Random-navigation reference point for Habitat-GS IVP (paper Table 32: "Random navigation explores
for the full budget and submits a randomly chosen visited pose").

Through the real env (HabitatGSIVP, protocol paper, tol_scale_with_step) with a blank renderer -- the
policy never looks at the images and success depends on poses only. Per episode: 9 turns of 4
uniformly random movement/rotation actions from the env's own action list (the cap is 4 actions a
turn, the answer included, and 10 turns including the answer), then turn 10 answers a pose drawn
uniformly from the visited (observed) poses: the initial one and the one after each turn.

    PYTHONPATH=<repo>:<repo>/VAGEN python examples/eval_zero_shot/random_nav_habitat_gs.py <ivp test jsonl> <out.json> [--seeds 5]
"""
import argparse
import asyncio
import collections
import json
import random

from PIL import Image

from view_agent.envs.habitat_gs.habitat_gs_ivp.env import HabitatGSIVP


class Blank:
    def set_scene(self, s):
        pass

    async def render_image_from_cam_param(self, K, c2w, w, h):
        return Image.new("RGB", (w, h))

    async def close(self):
        pass


def fmt(p):
    return ",".join(f"{x:.6f}" for x in p)


async def episode(cfg, idx, rng):
    env = HabitatGSIVP(dict(cfg))
    env.renderer = Blank()
    await env.reset(seed=idx)
    moves = [a for a in env._action_only_allowed if a not in ("answer", "submit")]
    visited = [list(map(float, env.current_pose6()))]
    for _ in range(9):
        acts = [rng.choice(moves) for _ in range(4)]
        obs, rew, done, info = await env.step(f"<think>random</think><action>{'|'.join(acts)}</action>")
        assert not done and "error" not in info, (idx, info)
        visited.append(list(map(float, env.current_pose6())))
    pick = rng.choice(visited)
    obs, rew, done, info = await env.step(f"<action>answer({fmt(pick)})</action>")
    return bool(info.get("success")), moves


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("out")
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.jsonl) if l.strip()]
    cfg = {"protocol": "paper", "tol_scale_with_step": True, "jsonl_path": a.jsonl,
           "client_url": "http://127.0.0.1:9"}
    per_seed = []
    moves = None
    for seed in range(a.seeds):
        rng = random.Random(seed)
        res = collections.defaultdict(list)
        for idx, r in enumerate(rows):
            ok, moves = await episode(cfg, idx, rng)
            n = len(r["meta"]["gt_action_seq_letters"])
            res["all"].append(ok)
            res["short" if n <= 5 else "long"].append(ok)
            res["interior" if r["scene_id"].startswith("interior_") else "sceneNN"].append(ok)
        per_seed.append({k: {"n": len(v), "success": sum(v), "rate": round(100 * sum(v) / max(1, len(v)), 2)}
                         for k, v in res.items()})
        print(json.dumps({"seed": seed, **{k: v["rate"] for k, v in per_seed[-1].items()}}), flush=True)
    mean = {k: round(sum(s[k]["rate"] for s in per_seed) / len(per_seed), 2) for k in per_seed[0]}
    out = {"jsonl": a.jsonl, "rows": len(rows), "seeds": a.seeds, "actions": moves,
           "policy": "9 turns x 4 uniform random actions, then answer a uniformly drawn visited pose "
                     "(initial + after each turn)", "per_seed": per_seed, "mean_rate": mean}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({"mean_rate": mean}))


if __name__ == "__main__":
    asyncio.run(main())
