"""Oracle-plan SFT (privileged ablation): replay the corpus planner's path (``gt_action_seq`` of every train prompt) as a demo.

    python -m view_agent.train.graphrl.sft_gen.relabel.oracle_plan --jsonl data/viewagent15k_scannet/interactive_view_planning_train.jsonl \
        --system-file exps/sft/_system_graphrl.txt --out exps/sft/oracle_answer_sft_e3 --name oracle_answer_sft_e3 --root . \
        --client-url-file client_url.txt --render-token <token>

Per prompt: start at the initial view, execute the planner's actions in turns of at most ``--chunk`` actions (fewest turns), and
submit the pose reached (checked to be inside the strict threshold of the target). Each turn's current view is rendered at its
exact pose (frame cache ``exps/rl/frames``). The reply is ONLY ``<answer>...</answer>`` (no reasoning, no perception) and the
system prompt's OUTPUT FORMAT block is the evaluation ``answer`` format, so the model is evaluated with ``format: answer``.
``oracle_reason.py`` adds model-written reasoning conditioned on these answers (dataset B).
The planner is privileged (it knows the target pose): this is an upper-bound-style ablation, not a method.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

import numpy as np

from view_agent.envs._common.frame_cache import frame_path
from view_agent.envs._common.parse import get_format_instruction
from view_agent.train.graphrl.sft_gen._common.encode import Demo, DemoTurn, fmt_submit, rows_of, topdown_pose_of
from view_agent.train.graphrl.sft_gen._common.nav import _c2w_to_se3, action_names, apply_actions, unified_distance, within_threshold
from view_agent.train.graphrl.sft_gen._common.render import GoalRenderer
from view_agent.train.graphrl.sft_gen.relabel.grail_format import ACTION_DESC


def answer_system(graphrl_system: str, max_actions: int = 4) -> str:
    kw = dict(action_example="action_1|action_2|...", action_description=ACTION_DESC.format(n=max_actions))
    old, new = get_format_instruction("graphrl", **kw), get_format_instruction("answer", **kw)
    assert old in graphrl_system, "system prompt does not carry the graphrl OUTPUT FORMAT block"
    return graphrl_system.replace(old, new)


def mat(x) -> np.ndarray:
    return np.asarray(json.loads(x) if isinstance(x, str) else x, dtype=float)


def pose_of(c2w) -> list:
    return [float(v) for v in _c2w_to_se3(mat(c2w))]


def band(u: float) -> str:
    return "short" if u < 3.5 else ("medium" if u < 6.0 else "long")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--system-file", required=True, help="a graphrl-format system prompt recorded by the env (text file)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--data-dir", default="data/viewagent15k_scannet", help="dataset image root (relative to --root)")
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=10)
    ap.add_argument("--client-url-file", default=None)
    ap.add_argument("--render-token", default=None)
    a = ap.parse_args()
    root, out = Path(a.root).resolve(), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    frames = root / "exps" / "rl" / "frames"
    system = answer_system(Path(a.system_file).read_text())
    rows = [json.loads(l) for l in open(a.jsonl, encoding="utf-8")]
    demos, jobs, stats = [], [], Counter()
    for idx, row in enumerate(rows):
        det = row["image_detail"]
        init, K = pose_of(det["init_view"]["c2w_extrinsics"]), mat(det["init_view"]["c2w_intrinsics"])
        acts = action_names(row["gt_action_seq"])
        chunks = [acts[i:i + a.chunk] for i in range(0, len(acts), a.chunk)]
        if len(chunks) + 1 > a.max_turns:
            stats["skipped_too_long"] += 1; continue
        target = pose_of(det["target_view"]["c2w_extrinsics"])     # gt_answer is a pose6 list or a {pose_c2w} dict
        turns, pose, incoming = [], init, None
        for k, ch in enumerate(chunks):
            img = f"{a.data_dir}/{det['init_view']['path']}" if k == 0 else str(frame_path(frames, row["scene_id"], pose).relative_to(root))
            if k > 0:
                jobs.append((row["scene_id"], pose, K, root / img))
            turns.append(DemoTurn(pose=pose, image=img, incoming=incoming, think="", answer="|".join(ch), actions=list(ch)))
            incoming, pose = list(ch), apply_actions(pose, ch)
        img = f"{a.data_dir}/{det['init_view']['path']}" if not chunks else str(frame_path(frames, row["scene_id"], pose).relative_to(root))
        if chunks:
            jobs.append((row["scene_id"], pose, K, root / img))
        turns.append(DemoTurn(pose=pose, image=img, incoming=incoming, think="", answer=fmt_submit(pose), actions=[]))
        ok = within_threshold(pose, target)
        stats["reach_ok" if ok else "reach_miss"] += 1
        u = unified_distance(init, target); stats[f"band_{band(u)}"] += 1
        demos.append(Demo(demo_id=f"oracle:{idx}", jsonl_idx=idx, scene_id=row["scene_id"],
                          target_image=f"{a.data_dir}/{det['target_view']['path']}", target_pose=target,
                          topdown_image=f"{a.data_dir}/{det['top_down_view']['path']}", topdown_pose=topdown_pose_of(row),
                          turns=turns, meta={"kind": "oracle", "band": band(u), "n_actions": len(acts), "T": len(chunks),
                                             "reach_ok": ok}))
    print(f"{len(demos)} demos, {len(jobs)} frames needed, {dict(stats)}", flush=True)
    todo = [j for j in jobs if not j[3].is_file()]
    print(f"render: {len(todo)} frames missing", flush=True)
    if todo:
        r = GoalRenderer(root, frames, client_url_file=a.client_url_file, token=a.render_token)
        asyncio.run(r.render_many(todo, batch=16, concurrency=32))
    recs = [rec for d in demos for rec in rows_of(d, system, max_turns=a.max_turns)]
    for rec in recs:
        rec.pop("meta", None)
    (out / f"{a.name}.json").write_text(json.dumps(recs, ensure_ascii=False))
    (out / "dataset_info.json").write_text(json.dumps({a.name: {"file_name": f"{a.name}.json", "formatting": "sharegpt",
        "columns": {"messages": "messages", "images": "images"},
        "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"}}}, indent=1))
    (out / "images.txt").write_text("\n".join(sorted({p for r in recs for p in r["images"]})) + "\n")
    (out / "stats.json").write_text(json.dumps({"name": a.name, "demos": len(demos), "rows": len(recs), "chunk": a.chunk,
                                                "format": "answer", **dict(stats)}, indent=1))
    print(f"{out}: {len(recs)} rows", flush=True)


if __name__ == "__main__":
    main()
