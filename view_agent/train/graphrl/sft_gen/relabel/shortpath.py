"""Replace the movement of every demo of a relabel dataset by the planner's shortest path (path-quality ablation).

    python -m view_agent.train.graphrl.sft_gen.relabel.shortpath --src exps/sft/her_nemi_graph_fcur_sft_e3_k1536 \
        --jsonl data/viewagent15k_scannet/interactive_view_planning_train.jsonl --out exps/sft/<name>_k1536 --name <name> --root . \
        --client-url-file client_url.txt --render-token <token>

Per demo (rows grouped by meta.demo_id): the trained segment starts at the first trained turn's CURRENT VIEW and ends at the
pose where the demo submits. That segment is re-planned with an EXACT shortest path (A* over the env's single actions; privileged), chunked
into turns of <= 4 actions; the submit answer, the goal image and any history before the trained segment (recovery demos) are
kept as they were. New intermediate views are rendered at their exact poses (frame cache exps/rl/frames). A demo without an exact
plan within the search budget keeps its original path (counted in stats). Reasoning is left empty (the GRAIL recipe
empties it; run grail_format afterwards). Rows are rebuilt with rows_of, so the text layout is the builder's.
"""
from __future__ import annotations

import argparse
import asyncio
import heapq
import json
import math
import re
from multiprocessing import Pool
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from view_agent.envs._common.frame_cache import frame_path
from view_agent.train.graphrl.sft_gen._common.encode import Demo, DemoTurn, rows_of
from view_agent.train.graphrl.sft_gen._common.nav import apply_actions, pose_key
from view_agent.train.graphrl.sft_gen._common.render import GoalRenderer

POSE = re.compile(r"camera pose: \[tx=([-\d.]+), ty=([-\d.]+), tz=([-\d.]+), rx=([-\d.]+)°, ry=([-\d.]+)°, rz=([-\d.]+)°\]")
HIST = re.compile(r"turn (\d+) view\n<image>\ncamera pose: \[[^\]]*\]\nturn \d+ action: ([^\n]*)")
ANS = re.compile(r"<answer>(.*?)</answer>", re.S)


ACTIONS = ["move_forward", "move_backward", "move_left", "move_right", "move_up", "move_down",
           "turn_left", "turn_right", "look_up", "look_down", "rotate_ccw", "rotate_cw"]


def _ang(a: float) -> float:
    return abs((a + 180.0) % 360.0 - 180.0)


def _h(p, q) -> float:
    """Admissible: every action changes exactly one of z / yaw / pitch / roll / horizontal position, by one step."""
    return (abs(p[2] - q[2]) / 0.5 + _ang(p[5] - q[5]) / 30.0 + _ang(p[3] - q[3]) / 30.0 + _ang(p[4] - q[4]) / 30.0
            + math.hypot(p[0] - q[0], p[1] - q[1]) / 0.5) - 1e-6


def _step(st, act):
    """Closed-form effect of one non-roll action (matches the manipulator in the default action space, checked empirically):
    forward = 0.5 m along (-sin yaw, cos yaw), right = (cos yaw, sin yaw), up/down = z, turn = yaw +-30, look = pitch +-30."""
    x, y, z, pitch, yaw = st
    r = math.radians(yaw)
    if act == "move_forward":  return (round(x - 0.5 * math.sin(r), 4), round(y + 0.5 * math.cos(r), 4), z, pitch, yaw)
    if act == "move_backward": return (round(x + 0.5 * math.sin(r), 4), round(y - 0.5 * math.cos(r), 4), z, pitch, yaw)
    if act == "move_right":    return (round(x + 0.5 * math.cos(r), 4), round(y + 0.5 * math.sin(r), 4), z, pitch, yaw)
    if act == "move_left":     return (round(x - 0.5 * math.cos(r), 4), round(y - 0.5 * math.sin(r), 4), z, pitch, yaw)
    if act == "move_up":       return (x, y, round(z + 0.5, 4), pitch, yaw)
    if act == "move_down":     return (x, y, round(z - 0.5, 4), pitch, yaw)
    if act == "turn_left":     return (x, y, z, pitch, (yaw + 30) % 360)
    if act == "turn_right":    return (x, y, z, pitch, (yaw - 30) % 360)
    if act == "look_up":       return (x, y, z, pitch + 30, yaw)
    if act == "look_down":     return (x, y, z, pitch - 30, yaw)
    raise ValueError(act)


MOVES = ACTIONS[:10]          # no roll: in the env roll couples into yaw/pitch at non-level pitch


def exact_plan(start, end, max_nodes: int = 2_000_000):
    """Exact shortest non-roll action sequence start -> end (A* with closed-form steps), verified with the real manipulator;
    None if roll differs, the budget runs out, or the verification fails."""
    if pose_key(start) == pose_key(end):
        return []
    if _ang(start[4] - end[4]) > 1.0:
        return None
    q = lambda p: (round(p[0], 4), round(p[1], 4), round(p[2], 4), int(round(p[3] / 30.0)) * 30, int(round(p[5] / 30.0)) * 30 % 360)
    s0, g = q(start), q(end)
    close = lambda u: abs(u[0] - g[0]) < 0.02 and abs(u[1] - g[1]) < 0.02 and abs(u[2] - g[2]) < 0.02 and u[3] == g[3] and u[4] == g[4]
    h = lambda u: (abs(u[2] - g[2]) / 0.5 + _ang(u[4] - g[4]) / 30.0 + abs(u[3] - g[3]) / 30.0 + math.hypot(u[0] - g[0], u[1] - g[1]) / 0.5) - 1e-6
    kf = lambda u: (round(u[0], 2), round(u[1], 2), round(u[2], 2), u[3], u[4])
    frontier = [(h(s0), 0, s0, ())]; best = {kf(s0): 0}; n = 0
    while frontier and n < max_nodes:
        f, gc, u, path = heapq.heappop(frontier); n += 1
        if close(u):
            plan = list(path)
            return plan if pose_key(apply_actions(start, plan)) == pose_key(end) else None
        if gc > best.get(kf(u), 1e9):
            continue
        for act in MOVES:
            v = _step(u, act); k = kf(v)
            if gc + 1 < best.get(k, 1e9):
                best[k] = gc + 1
                heapq.heappush(frontier, (gc + 1 + h(v), gc + 1, v, path + (act,)))
    return None


def _plan_job(args):
    did, start, end = args
    return did, exact_plan(start, end)


def poses_of(text: str) -> list:
    return [[float(x) for x in m.groups()] for m in POSE.finditer(text)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=10)
    ap.add_argument("--client-url-file", default=None)
    ap.add_argument("--render-token", default=None)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--dry-run", action="store_true", help="plan and count only: no rendering, nothing written")
    a = ap.parse_args()
    root, out = Path(a.root).resolve(), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    frames = root / "exps" / "rl" / "frames"
    rows_src = json.loads((Path(a.src) / "sft.json").read_text())
    jrows = [json.loads(l) for l in open(a.jsonl, encoding="utf-8")]
    by = defaultdict(list)
    for r in rows_src:
        by[r["meta"]["demo_id"]].append(r)
    stats, new_rows, jobs = Counter(), [], []
    ends = {}
    for did, rs in by.items():
        rs.sort(key=lambda r: r["meta"]["turn"])
        ends[did] = (poses_of(rs[0]["messages"][1]["content"])[-1], poses_of(rs[-1]["messages"][1]["content"])[-1])
    with Pool(a.workers) as pool:
        plans = dict(pool.imap_unordered(_plan_job, [(d, s_, e_) for d, (s_, e_) in ends.items()], chunksize=4))
    print(f"planned {len(plans)} demos ({sum(1 for v in plans.values() if v is None)} unsolved)", flush=True)
    for did, rs in by.items():
        rs.sort(key=lambda r: r["meta"]["turn"])
        first, last = rs[0], rs[-1]
        meta = dict(last["meta"]); k0 = first["meta"]["turn"]                    # first trained turn (1-based)
        system = first["messages"][0]["content"]
        ftxt, ltxt = first["messages"][1]["content"], last["messages"][1]["content"]
        topdown_pose = poses_of(ftxt)[0]
        start, end = poses_of(ftxt)[-1], poses_of(ltxt)[-1]
        submit = ANS.search(last["messages"][2]["content"]).group(1)
        imgs = first["images"]                                                      # target, top-down, history..., current
        hist_poses = poses_of(ftxt)[1:-1]
        hist_acts = [m.group(2) for m in HIST.finditer(ftxt)]
        assert len(hist_poses) == len(hist_acts) == k0 - 1 == len(imgs) - 3, (did, len(hist_poses), len(hist_acts), k0, len(imgs))
        plan = plans[did]
        if plan is None or pose_key(apply_actions(start, plan)) != pose_key(end):
            stats["no_exact_plan_kept_original"] += 1
            new_rows.extend({"messages": r["messages"], "images": r["images"], "meta": dict(r["meta"], shortpath=False)} for r in rs)
            continue
        chunks = [plan[i:i + a.chunk] for i in range(0, len(plan), a.chunk)]
        if (k0 - 1) + len(chunks) + 1 > a.max_turns:
            stats["too_long_kept_original"] += 1
            new_rows.extend({"messages": r["messages"], "images": r["images"], "meta": dict(r["meta"], shortpath=False)} for r in rs)
            continue
        K = np.asarray(json.loads(jrows[meta["jsonl_idx"]]["image_detail"]["init_view"]["c2w_intrinsics"])
                       if isinstance(jrows[meta["jsonl_idx"]]["image_detail"]["init_view"]["c2w_intrinsics"], str)
                       else jrows[meta["jsonl_idx"]]["image_detail"]["init_view"]["c2w_intrinsics"], dtype=float)
        scene = meta.get("scene_id") or re.search(r"(scene\d{4}_\d{2})", imgs[1]).group(1)
        turns, incoming = [], None
        for p, act, img in zip(hist_poses, hist_acts, imgs[2:-1]):                  # kept history (not trained)
            turns.append(DemoTurn(pose=p, image=img, incoming=incoming, think="", answer=act, actions=act.split("|")))
            incoming = act.split("|")
        pose, img = start, imgs[-1]
        for ch in chunks:
            turns.append(DemoTurn(pose=pose, image=img, incoming=incoming, think="", answer="|".join(ch), actions=list(ch)))
            incoming, pose = list(ch), apply_actions(pose, ch)
            img = str(frame_path(frames, scene, pose).relative_to(root)); jobs.append((scene, pose, K, root / img))
        turns.append(DemoTurn(pose=pose, image=img, incoming=incoming, think="", answer=submit, actions=[]))
        L_old = int(meta.get("L", 0)) or None
        stats["replaced"] += 1
        stats["actions_old"] += sum(len(ANS.search(r["messages"][2]["content"]).group(1).split("|")) for r in rs[:-1])
        stats["actions_new"] += len(plan)
        demo = Demo(demo_id=did, jsonl_idx=meta["jsonl_idx"], scene_id=scene, target_image=imgs[0], target_pose=end,
                    topdown_image=imgs[1], topdown_pose=topdown_pose, turns=turns,
                    meta={k: v for k, v in meta.items() if k not in ("turn", "demo_id", "jsonl_idx")} | {"shortpath": True, "L_old": L_old})
        for r in rows_of(demo, system, max_turns=a.max_turns)[k0 - 1:]:
            new_rows.append(r)
    todo = [j for j in jobs if not j[3].is_file()]
    print(f"{len(by)} demos: {dict(stats)}; {len(todo)} new frames to render", flush=True)
    if a.dry_run:
        return
    if todo:
        asyncio.run(GoalRenderer(root, frames, client_url_file=a.client_url_file, token=a.render_token).render_many(todo, batch=16, concurrency=32))
    (out / "sft.json").write_text(json.dumps(new_rows, ensure_ascii=False))
    import shutil
    shutil.copy(Path(a.src) / "demos.json", out / "demos.json")       # per-demo target poses (unchanged) for grail_format
    recs = [{"messages": r["messages"], "images": r["images"]} for r in new_rows]
    (out / f"{a.name}.json").write_text(json.dumps(recs, ensure_ascii=False))
    (out / "dataset_info.json").write_text(json.dumps({a.name: {"file_name": f"{a.name}.json", "formatting": "sharegpt",
        "columns": {"messages": "messages", "images": "images"},
        "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"}}}, indent=1))
    (out / "images.txt").write_text("\n".join(sorted({p for r in recs for p in r["images"]})) + "\n")
    (out / "stats.json").write_text(json.dumps({"name": a.name, "src": a.src, "rows": len(recs), "demos": len(by), **dict(stats)}, indent=1))
    print(f"{out}: {len(recs)} rows", flush=True)


if __name__ == "__main__":
    main()
