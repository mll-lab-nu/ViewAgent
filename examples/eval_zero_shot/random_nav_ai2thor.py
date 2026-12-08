"""Random reference rows for AI2-THOR (Table 31 / Table 4); paper: "Random navigation explores for the full
budget and submits a randomly chosen visited pose".

IVP through the real env (Ai2ThorZupIVP, protocol paper) with a blank renderer -- the policy never
looks at images and success depends on poses only. Per episode: 9 turns of 4 uniformly random
movement/rotation actions from the env's own action list, then turn 10 answers a pose drawn
uniformly from the visited poses (the initial one and the one after each turn).
P2V / V2P: a uniformly random letter (4 options).
Short / Long: ground-truth length <= 2 / > 2 actions (paper App. F.1). Mean over --seeds.

    PYTHONPATH=<repo>:<repo>/VAGEN python examples/eval_zero_shot/random_nav_ai2thor.py <corpus_root> <out.json> [--seeds 5]
"""
import argparse
import asyncio
import collections
import json
import random
from pathlib import Path

from PIL import Image

from view_agent.envs.ai2thor.ai2thor_ivp.env import Ai2ThorZupIVP

LETTERS = "ABCD"


class Blank:
    def set_scene(self, s):
        pass

    async def render_image_from_cam_param(self, K, c2w, w, h):
        return Image.new("RGB", (w, h))

    async def close(self):
        pass


def fmt(p):
    return ",".join(f"{x:.6f}" for x in p)


async def ivp_episode(cfg, idx, rng):
    env = Ai2ThorZupIVP(dict(cfg))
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
    await env.close()
    return (bool(info.get("success")), bool(info.get("success_no_submit"))), moves


def band(n):
    return "short" if n <= 2 else "long"


def rates(res):
    return {k: {"n": len(v), "success": sum(v), "rate": round(100 * sum(v) / max(1, len(v)), 2)} for k, v in res.items()}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    root = Path(a.root)
    ivp_jsonl = str(root / "interactive_view_planning_test.jsonl")
    ivp_rows = [json.loads(l) for l in open(ivp_jsonl) if l.strip()]
    mcq = {t: [json.loads(l) for l in open(root / f"{f}_test.jsonl") if l.strip()]
           for t, f in (("p2v", "path_to_view"), ("v2p", "view_to_path"))}
    cfg = {"protocol": "paper", "jsonl_path": ivp_jsonl, "client_url": "http://127.0.0.1:9"}
    out = {"root": str(root), "seeds": a.seeds, "short": "gt_len<=2", "tasks": {}}
    moves = None
    for task in ("p2v", "v2p", "ivp"):
        per_seed = []
        for seed in range(a.seeds):
            rng = random.Random(1000 * seed + {"p2v": 1, "v2p": 2, "ivp": 3}[task])
            res = collections.defaultdict(list)
            rows = ivp_rows if task == "ivp" else mcq[task]
            for idx, r in enumerate(rows):
                if task == "ivp":
                    (ok, ok_ns), moves = await ivp_episode(cfg, idx, rng)
                    n = len(r["gt_action_seq"])
                    res["no_submit_all"].append(ok_ns)
                    res["no_submit_" + band(n)].append(ok_ns)
                else:
                    ok = rng.choice(LETTERS) == r["gt_answer"]
                    n = len(r["meta"]["gt_action_seq_letters"])
                res["all"].append(ok)
                res[band(n)].append(ok)
            per_seed.append(rates(res))
            print(json.dumps({"task": task, "seed": seed, **{k: v["rate"] for k, v in per_seed[-1].items()}}), flush=True)
        mean = {k: round(sum(s[k]["rate"] for s in per_seed) / len(per_seed), 2) for k in per_seed[0]}
        out["tasks"][task] = {"per_seed": per_seed, "mean_rate": mean,
                              "n": {k: per_seed[0][k]["n"] for k in per_seed[0]}}
    out["ivp_actions"] = moves
    out["policy"] = {"ivp": "9 turns x 4 uniform random actions, then answer a uniformly drawn visited pose "
                            "(initial + after each turn)", "p2v_v2p": "uniform random letter of 4"}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({t: v["mean_rate"] for t, v in out["tasks"].items()}))


if __name__ == "__main__":
    asyncio.run(main())
