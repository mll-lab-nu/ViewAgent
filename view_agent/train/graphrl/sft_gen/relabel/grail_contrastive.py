"""GRAIL contrastive perception rows: one on-policy state x several targets, so only the TARGET VIEW explains the label.

    python -m view_agent.train.graphrl.sft_gen.relabel.grail_contrastive --pools <train pools...> \
        --jsonl data/viewagent15k_scannet/interactive_view_planning_train.jsonl --states 6000 --k 4 \
        --out exps/sft/<dir> --name <name> --mix-with <grail demo dataset dir> --demo-repeats 3 --root . --path-remap ...

Why: a GRAIL model trained on one target per state predicted the relative pose from the current view / top-down (the probe
kept 73% yaw accuracy with a WRONG target image). Here every sampled state (a real turn of a train-pool rollout, with its
real history) appears with ``--k`` different targets: frames of other described nodes of the same scene (any rollout's
view, exact pose), between ``--min-dist`` and ``--max-dist`` unified step units away (mostly where the views overlap), one per
yaw class (left / right / 180 / none) when available. Labels: target_encounter + relative_pose + target_pose for that
target; the answer is the rollout's own (not meant for this target) and is masked ([[NOLOSS_ANSWER]]).
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from view_agent.train.graphrl.sft_gen._common.encode import episode_as_demo, rows_of, system_prompt_of
from view_agent.train.graphrl.sft_gen._common.nav import pose_key, unified_distance
from view_agent.train.graphrl.sft_gen._common.pool import read_pool, remap_path, set_path_remap
from view_agent.train.graphrl.sft_gen.relabel.geo_reason import ANS_RE, direction_class
from view_agent.train.graphrl.sft_gen.relabel.grail_format import grail_reply, swap_format

MARKER = "[[NOLOSS_ANSWER]]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", required=True)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--states", type=int, default=6000)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--min-dist", type=float, default=0.9)
    ap.add_argument("--max-dist", type=float, default=5.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--mix-with", default=None)
    ap.add_argument("--demo-repeats", type=int, default=3)
    ap.add_argument("--root", default=".")
    ap.add_argument("--path-remap", default="")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    set_path_remap(a.path_remap)
    rng = random.Random(a.seed)
    root = Path(a.root).resolve()
    rows = [json.loads(l) for l in open(a.jsonl, encoding="utf-8")]
    nodes = defaultdict(dict)                              # scene -> pose_key -> (pose, image)
    states = []
    last = None
    for p in a.pools:
        for e in read_pool(p):
            e.episode_id = f"{e.policy_version}:{e.episode_id}"
            last = e
            ok = []
            for j, t in enumerate(e.turns):
                if not t.image_current or t.pose_before is None:
                    break
                nodes[e.scene_id].setdefault(pose_key(t.pose_before), (list(t.pose_before), t.image_current))
                if not (t.ok and (t.actions or t.submit is not None)):
                    break
                ok.append(j)
                if not t.actions:
                    break
            if ok:
                states.append((e, rng.choice(ok)))
    print(f"{len(states)} candidate states; nodes per scene mean {np.mean([len(v) for v in nodes.values()]):.0f}")
    arr = {sc: (np.array([v[0][:3] for v in d.values()]), list(d.values())) for sc, d in nodes.items()}
    rng.shuffle(states)
    system = swap_format(system_prompt_of(last))
    records, meta = [], []
    c = Counter()
    for e, j in states:
        if len(meta) >= a.states * a.k:
            break
        cur = e.turns[j].pose_before
        P, items = arr[e.scene_id]
        near = np.where(np.linalg.norm(P - np.asarray(cur[:3]), axis=1) <= a.max_dist * 0.5 + 1e-6)[0]
        by_yaw = defaultdict(list)
        for i in near:
            pose, img = items[i]
            u = unified_distance(cur, pose)
            if a.min_dist <= u <= a.max_dist:
                by_yaw[direction_class(cur, pose)[0]].append((pose, img, u))
        if len(by_yaw) < 2:
            c["state_too_few_targets"] += 1
            continue
        picks = []
        for y in sorted(by_yaw, key=lambda _y: rng.random()):
            picks.append(rng.choice(by_yaw[y]))
        rest = [x for v in by_yaw.values() for x in v if x not in picks]
        rng.shuffle(rest)
        picks = (picks + rest)[: a.k]
        base = episode_as_demo(e, rows[e.jsonl_idx], upto=j + 1)
        for pose, img, u in picks:
            base.target_image, base.target_pose = img, pose
            r = rows_of(base, system)[-1]
            m = ANS_RE.search(r["messages"][2]["content"])
            if not m:
                continue
            r["messages"][2]["content"] = MARKER + grail_reply(r["messages"][1]["content"], pose, m.group(1).strip(), "")
            imgs = [os.path.relpath(Path(remap_path(q)) if Path(remap_path(q)).is_absolute() else root / remap_path(q), root) for q in r["images"]]
            records.append({"messages": r["messages"], "images": imgs})
            meta.append({"episode": e.episode_id, "turn_index": j, "target_pose": pose, "u": u, "yaw": direction_class(cur, pose)[0]})
            c[f"yaw_{direction_class(cur, pose)[0]}"] += 1
            c[f"u_{min(int(u), 5)}"] += 1
        c["states"] += 1
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    n_c = len(records)
    if a.mix_with:
        src = Path(a.mix_with)
        info = json.loads((src / "dataset_info.json").read_text())
        demo = json.loads((src / info[next(iter(info))]["file_name"]).read_text())
        records = demo * a.demo_repeats + records
    (out / f"{a.name}.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    (out / "dataset_info.json").write_text(json.dumps({a.name: {
        "file_name": f"{a.name}.json", "formatting": "sharegpt", "columns": {"messages": "messages", "images": "images"},
        "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"},
    }}, indent=2), encoding="utf-8")
    (out / "contrastive_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    imgs = sorted({im for r in records for im in r["images"]})
    (out / "images.txt").write_text("\n".join(imgs) + "\n", encoding="utf-8")
    stats = {"name": a.name, "contrastive_rows": n_c, "mixed_with": a.mix_with, "demo_repeats": a.demo_repeats, "rows": len(records),
             "counts": dict(c), "k": a.k, "min_dist": a.min_dist, "max_dist": a.max_dist, "seed": a.seed}
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
