"""Live end-to-end smoke of the paper IVP protocol (``protocol: paper``) against a
running ScanNet render service. Not collected by pytest (needs the service).

Scripted policies drive ``ScanNetIVP`` exactly as the evaluator does (``env.step(text)``):

  gt      replay the row's ``gt_action_seq`` in turns of <= 4 actions, then answer the pose
          read back from the last observation TEXT (4/2-decimal readout, as a model would
          copy it). Only rows whose replay in the default action space reproduces the stored target are
          used (the 512 ViewSuite corpus is camera-local 6-DoF; ~43% of its rows coincide).
          Expected: every episode succeeds.
  random  random 1-4 actions for 9 turns, then answer a randomly chosen observed pose
          (the paper's Random Response baseline); one turn has 5 actions to exercise the
          over-budget format error live.

Per episode it also renders the initial pose and (gt) the final pose and compares them with
the stored initial / target images at 256 px: a small mean |diff| means the row K was
re-expressed for 256 pixels correctly and the target is reachable in this renderer.

    RENDER_TLS_NO_VERIFY=1 PYTHONPATH=$PWD:$PWD/VAGEN python -m view_agent.envs.scannet.tests.live_ivp_paper_protocol \\
        --jsonl <viewsuite15k-habitat>/interactive_view_planning_test.jsonl \\
        --client-url https://localhost:8813 --episodes 6 --out /tmp/ivp_smoke.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import time
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from view_agent.envs._common.manipulator import ACTION_NAMES
from view_agent.envs.scannet._common.manipulator import ViewManipulator
from view_agent.envs.scannet.scannet_ivp.env import ScanNetIVP

_NUM = r"(-?\d+(?:\.\d+)?)"
POSE_RE = re.compile(rf"\[tx={_NUM}, ty={_NUM}, tz={_NUM}, rx={_NUM}°, ry={_NUM}°, rz={_NUM}°\]")
NAV = ["move_forward", "move_backward", "move_left", "move_right", "move_up", "move_down",
       "turn_left", "turn_right", "look_up", "look_down"]


def poses_in(text: str) -> List[List[float]]:
    return [[float(x) for x in m.groups()] for m in POSE_RE.finditer(text)]


def gp_consistent(row: Dict[str, Any], pitch_limit: float = 60.0) -> bool:
    """Whether replaying gt_action_seq with the env's camera reaches the stored target
    using only the 10 actions of the default action space (a roll pair that cancels out does not count)."""
    if set(row.get("gt_action_seq") or []) & {"t", "g"}:
        return False
    vm = ViewManipulator(0.5, 30.0, "Z", True, True, True, pitch_limit_deg=pitch_limit)
    vm.reset(np.asarray(row["image_detail"]["init_view"]["c2w_extrinsics"], dtype=np.float64))
    for a in row.get("gt_action_seq") or []:
        vm.step(a)
    return bool(np.allclose(vm.get_pose("c2w"), np.asarray(row["image_detail"]["target_view"]["c2w_extrinsics"]),
                            atol=1e-5))


def act(names: List[str]) -> str:
    return "<think>scripted</think><action>" + "|".join(names) + "</action>"


def answer(pose: List[float]) -> str:
    return act(["answer(" + ", ".join(f"{x:g}" for x in pose) + ")"])


def mean_abs_diff(a: Image.Image, b: Image.Image) -> float:
    b = b.resize(a.size, Image.Resampling.LANCZOS) if b.size != a.size else b
    return float(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)).mean())


async def run_episode(env: ScanNetIVP, seed: int, policy: str, rng: random.Random, row: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    obs, info = await env.reset(seed)
    target_img, init_img = obs["multi_modal_input"]["<image>"][:2]
    rec: Dict[str, Any] = {"policy": policy, "seed": seed, "sample_id": info.get("sample_id"),
                           "gt_len": len(row.get("gt_action_seq") or []),
                           "obs_sizes": sorted({im.size for im in obs["multi_modal_input"]["<image>"]})}
    rec["init_render_vs_stored"] = mean_abs_diff(await env._render_current(), init_img)
    observed = poses_in(obs["obs_str"])[:1]                    # the initial pose from the reset text
    rewards, turns, frame_std, sizes, errors = [], 0, [], set(), []
    done = False

    async def step(text: str):
        nonlocal turns, done
        o, r, d, i = await env.step(text)
        turns += 1
        rewards.append(r)
        done = d
        for im in o["multi_modal_input"]["<image>"]:
            sizes.add(im.size)
            frame_std.append(float(np.asarray(im, dtype=np.float32).std()))
        if "error" in i:
            errors.append(i["error"])
        found = poses_in(o["obs_str"])
        if found and o["obs_str"].startswith("format: ok"):
            observed.append(found[-1])
        return o, r, d, i

    if policy == "gt":
        names = [ACTION_NAMES[c] for c in row.get("gt_action_seq") or []]
        for k in range(0, len(names), 4):
            await step(act(names[k:k + 4]))
        rec["target_render_vs_stored"] = mean_abs_diff(await env._render_current(), target_img)
        o, r, d, i = await step(answer(observed[-1]))
    else:
        for t in range(9):
            n = 5 if t == 4 else rng.randint(1, 4)              # turn 5: over budget -> format error
            await step(act([rng.choice(NAV) for _ in range(n)]))
        o, r, d, i = await step(answer(rng.choice(observed)))
    rec.update(turns=turns, done=done, reward=round(float(sum(rewards)), 4), success=bool(i.get("success")),
               success_submit=bool(i.get("success_submit")), success_no_submit=bool(i.get("success_no_submit")),
               pos_err_m=i.get("pos_err_m"), ang_err_deg=i.get("ang_err_deg"), errors=errors,
               frame_sizes=sorted(sizes), min_frame_std=round(min(frame_std), 2) if frame_std else None,
               renders=len(frame_std), seconds=round(time.time() - t0, 2))
    return rec


async def main_async(args) -> int:
    rows = [json.loads(line) for line in open(args.jsonl)]
    consistent = [i for i, r in enumerate(rows) if gp_consistent(r)]
    rng = random.Random(args.seed)
    gt_idx = rng.sample(consistent, min(args.episodes, len(consistent)))
    rnd_idx = rng.sample(range(len(rows)), min(args.episodes, len(rows)))
    config = {"protocol": "paper", "jsonl_path": args.jsonl, "client_url": args.client_url}
    if args.no_snap:
        config["is_snap_every_step"] = False
    env = ScanNetIVP(config)
    results = []
    try:
        wanted = set(args.policies.split(","))
        for policy, idxs in (("gt", gt_idx), ("random", rnd_idx)):
            if policy not in wanted:
                continue
            for idx in idxs:
                rec = await run_episode(env, idx, policy, rng, rows[idx])
                results.append(rec)
                print(json.dumps(rec), flush=True)
    finally:
        await env.close()
    gt = [r for r in results if r["policy"] == "gt"]
    rnd = [r for r in results if r["policy"] == "random"]
    summary = {
        "rows": len(rows), "gp_consistent_rows": len(consistent), "no_snap": bool(args.no_snap),
        "gt_success": f"{sum(r['success'] for r in gt)}/{len(gt)}",
        "random_success": f"{sum(r['success'] for r in rnd)}/{len(rnd)}",
        "random_no_submit": f"{sum(r['success_no_submit'] for r in rnd)}/{len(rnd)}",
        "frame_sizes": sorted({tuple(s) for r in results for s in r["frame_sizes"]}),
        "min_frame_std": min((r["min_frame_std"] for r in results if r["min_frame_std"] is not None), default=None),
        "init_render_vs_stored_mean": round(float(np.mean([r["init_render_vs_stored"] for r in results])), 2),
        "init_render_vs_stored_max": round(float(np.max([r["init_render_vs_stored"] for r in results])), 2),
        "target_render_vs_stored_max": round(float(np.max([r["target_render_vs_stored"] for r in gt])), 2) if gt else None,
        "target_render_vs_stored_mean": round(float(np.mean([r["target_render_vs_stored"] for r in gt])), 2) if gt else None,
        "over_budget_errors": sum(any("at most 4 actions" in e for e in r["errors"]) for r in rnd),
    }
    print(json.dumps(summary, indent=1))
    if args.out:
        json.dump({"summary": summary, "episodes": results}, open(args.out, "w"), indent=1)
    ok = all(r["success"] for r in gt) and summary["frame_sizes"] == [(256, 256)]
    return 0 if ok else 1


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--client-url", default="https://localhost:8813")
    ap.add_argument("--episodes", type=int, default=6, help="episodes per policy")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-snap", action="store_true")
    ap.add_argument("--policies", default="gt,random", help="comma list of gt, random")
    ap.add_argument("--out", default="")
    return asyncio.run(main_async(ap.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
