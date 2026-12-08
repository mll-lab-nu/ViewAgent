"""Submit-only demonstrations: the current view IS the target view, the right answer is submit.

    python -m view_agent.train.graphrl.sft_gen.relabel.submit_only --pools <pool> ... \
        --jsonl data/viewagent15k_scannet/interactive_view_planning_train.jsonl --k 512 \
        --out exps/sft/_submit_only_k512 --name submit_only --root .

One row per demo: a single turn whose CURRENT VIEW frame is also shown as the TARGET VIEW, no
history, perception = what the policy wrote at that view, reasoning from the ``here`` bank,
answer = submit(own pose). Meant to be mixed (``sft_gen.mix``) into reach-heavy datasets, whose
policies learn to walk to the goal but not to stop: this raises the share of "exact match ->
submit" decisions without touching the trajectories. Nodes are drawn evenly over scenes, at most
``--per-prompt`` per prompt, only views whose frame is on disk (no rendering here) and passes the
informativeness check.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

from view_agent.train.graphrl.sft_gen.graph.build import goal_view_ok, load_submit_templates
from view_agent.train.graphrl.sft_gen._common.encode import Demo, DemoTurn, fmt_submit, rows_of, system_prompt_of, topdown_pose_of
from view_agent.train.graphrl.sft_gen._common.nav import pose_key
from view_agent.train.graphrl.sft_gen._common.pool import Episode, read_pool, remap_path, set_path_remap


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", required=True)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--k", type=int, default=512)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="submit_only")
    ap.add_argument("--per-prompt", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", default=".")
    ap.add_argument("--path-remap", default="")
    args = ap.parse_args()
    set_path_remap(args.path_remap)
    rng = random.Random(args.seed)
    root = Path(args.root).resolve()
    rows = [json.loads(l) for l in open(args.jsonl, encoding="utf-8")]
    episodes: List[Episode] = []
    for p in args.pools:
        for e in read_pool(Path(p)):
            e.episode_id = f"{e.policy_version}:{e.episode_id}"
            episodes.append(e)
    system_prompt = system_prompt_of(episodes[-1])
    banks = load_submit_templates("here")

    # candidate views: (episode, turn) with a frame on disk and a perception; one per exact pose
    by_scene: Dict[str, list] = defaultdict(list)
    seen_pose = set()
    n_missing = 0
    for e in episodes:
        for i, t in enumerate(e.turns):
            per = t.sections.get("perception", "").strip()
            if not t.image_current or not per:
                continue
            k = (e.scene_id, pose_key(t.pose_before))
            if k in seen_pose:
                continue
            p = Path(remap_path(t.image_current))
            p = p if p.is_absolute() else root / p
            if not p.is_file():
                n_missing += 1
                continue
            seen_pose.add(k)
            by_scene[e.scene_id].append((e, i, str(p)))
    print(f"{sum(len(v) for v in by_scene.values())} distinct described views with a frame on disk ({n_missing} without), {len(by_scene)} scenes")

    # even over scenes, at most per_prompt per prompt, informative frames only
    for v in by_scene.values():
        rng.shuffle(v)
    chosen, per = [], Counter()
    scenes = sorted(by_scene)
    progress = True
    while len(chosen) < args.k and progress:
        progress = False
        rng.shuffle(scenes)
        for sc in scenes:
            if len(chosen) >= args.k:
                break
            while by_scene[sc]:
                e, i, img = by_scene[sc].pop()
                if per[e.jsonl_idx] >= args.per_prompt or not goal_view_ok(img):
                    continue
                chosen.append((e, i)); per[e.jsonl_idx] += 1; progress = True
                break
    demos: List[Demo] = []
    for e, i in chosen:
        t = e.turns[i]
        per_text = t.sections.get("perception", "").strip()
        turn = DemoTurn(pose=t.pose_before, image=t.image_current, incoming=None,
                        think=f"<perception>{per_text}</perception>\n<reasoning>{rng.choice(banks)}</reasoning>\n",
                        answer=fmt_submit(t.pose_before), actions=[])
        first = e.turns[0]
        demos.append(Demo(demo_id=f"submit:{e.episode_id}:{i}", jsonl_idx=e.jsonl_idx, scene_id=e.scene_id,
                          target_image=t.image_current, target_pose=list(t.pose_before),
                          topdown_image=first.image_topdown, topdown_pose=topdown_pose_of(rows[e.jsonl_idx]), turns=[turn],
                          meta={"T": 0, "L": 0, "s": 0, "d0": 0, "band": "short", "regret": 0, "kind": "submit",
                                "dist_at_submit": 0.0, "goal_from_sibling": False, "source_episode": e.episode_id}))
    sft_rows = [r for d in demos for r in rows_of(d, system_prompt)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records = [{"messages": r["messages"], "images": [os.path.relpath(Path(remap_path(p)) if Path(p).is_absolute() else root / p, root) for p in r["images"]]} for r in sft_rows]
    (out / f"{args.name}.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    (out / "dataset_info.json").write_text(json.dumps({args.name: {
        "file_name": f"{args.name}.json", "formatting": "sharegpt",
        "columns": {"messages": "messages", "images": "images"},
        "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user",
                 "assistant_tag": "assistant", "system_tag": "system"},
    }}, indent=2), encoding="utf-8")
    (out / "sft.json").write_text(json.dumps(sft_rows, ensure_ascii=False), encoding="utf-8")
    imgs = sorted({im for r in records for im in r["images"]})
    (out / "images.txt").write_text("\n".join(imgs) + "\n", encoding="utf-8")
    per_scene = Counter(d.scene_id for d in demos)
    stats = {"name": args.name, "k": args.k, "chosen": len(demos), "rows": len(sft_rows), "scenes": len(per_scene),
             "per_scene_min_max": [min(per_scene.values()), max(per_scene.values())] if per_scene else None,
             "by_round": dict(Counter(d.meta["source_episode"].split(":")[0] for d in demos)),
             "distinct_images": len(imgs), "settings": {"per_prompt": args.per_prompt, "seed": args.seed, "media_dir": str(root)}}
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
