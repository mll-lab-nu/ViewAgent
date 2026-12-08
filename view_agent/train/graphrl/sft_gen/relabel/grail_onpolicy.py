"""GRAIL on-policy perception rows: states the policies actually visited, with exact perception / belief labels.

    python -m view_agent.train.graphrl.sft_gen.relabel.grail_onpolicy --pools <train pools...> \
        --jsonl data/viewagent15k_scannet/interactive_view_planning_train.jsonl --n 24000 \
        --out exps/sft/_grail_onpolicy_k24000 --name grail_onpolicy --root . --path-remap ...

Every turn of every rollout in the train pools is a real state (target view, top-down, history, current view) whose
target pose is known, so its <perception> (target_encounter, relative_pose) and <belief> (target_pose) are exact
whatever the policy then did. A row keeps the rollout's own answer, but the response starts with
``[[NOLOSS_ANSWER]]`` so LLaMA-Factory masks the answer from the loss (the action is context, not a target); the
reasoning is empty. Turns are drawn so the TRUE yaw direction of the target (left / right / 180 / none) is balanced --
the pools' right-turn prior is what the geo model's claims reproduced -- and within that evenly over bands, at most
``--per-episode`` turns per rollout, only turns whose history is all executed and whose answer executed.

Mix the output with a demo dataset via ``relabel/mix.py`` style concatenation (``--mix-with``).
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from view_agent.train.graphrl.sft_gen._common.encode import episode_as_demo, rows_of, system_prompt_of
from view_agent.train.graphrl.sft_gen._common.nav import unified_distance
from view_agent.train.graphrl.sft_gen._common.pool import read_pool, remap_path, set_path_remap
from view_agent.train.graphrl.sft_gen.graph.build import band_of
from view_agent.train.graphrl.sft_gen.relabel.geo_reason import ANS_RE, direction_class
from view_agent.train.graphrl.sft_gen.relabel.grail_format import grail_reply, swap_format

MARKER = "[[NOLOSS_ANSWER]]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", required=True)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--n", type=int, default=24000)
    ap.add_argument("--per-episode", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--mix-with", default=None, help="a grail-format dataset dir whose rows are prepended (fully supervised)")
    ap.add_argument("--root", default=".")
    ap.add_argument("--path-remap", default="")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    set_path_remap(a.path_remap)
    rng = random.Random(a.seed)
    root = Path(a.root).resolve()
    rows = [json.loads(l) for l in open(a.jsonl, encoding="utf-8")]
    cands = defaultdict(list)                      # (yaw class, band) -> [(episode, turn index)]
    sysp = {}
    n_eps = 0
    for p in a.pools:
        for e in read_pool(p):
            n_eps += 1
            e.episode_id = f"{e.policy_version}:{e.episode_id}"
            ok_turns = []
            for j, t in enumerate(e.turns):
                if not t.image_current or t.pose_before is None or not (t.ok and (t.actions or t.submit is not None)):
                    break
                ok_turns.append(j)
                if not t.actions:                      # a submit ends the usable prefix
                    break
            for j in rng.sample(ok_turns, min(len(ok_turns), a.per_episode)):
                y, _ = direction_class(e.turns[j].pose_before, e.target_pose)
                cands[(y, band_of(unified_distance(e.turns[j].pose_before, e.target_pose)))].append((e, j))
            sysp["last"] = e                           # the last pool given = the newest round's prompt (as build.py)
    keys = sorted(cands)
    print(f"{n_eps} episodes; candidate turns by (yaw, band): { {k: len(v) for k, v in cands.items()} }")
    for v in cands.values():
        rng.shuffle(v)
    # equal share per yaw class, within it equal per band (round robin), capped by supply
    by_yaw = defaultdict(list)
    for k in keys:
        by_yaw[k[0]].append(k)
    chosen = []
    per_yaw = a.n // max(1, len(by_yaw))
    for y, ks in by_yaw.items():
        take, i = 0, 0
        while take < per_yaw and any(cands[k] for k in ks):
            k = ks[i % len(ks)]; i += 1
            if cands[k]:
                chosen.append(cands[k].pop()); take += 1
    rng.shuffle(chosen)
    systems = {}
    records, sft = [], []
    c = Counter()
    for e, j in chosen:
        if "s" not in systems:
            systems["s"] = swap_format(system_prompt_of(sysp["last"]))
        demo = episode_as_demo(e, rows[e.jsonl_idx], upto=j + 1)
        demo.target_pose = e.target_pose
        r = rows_of(demo, systems["s"])[-1]
        user = r["messages"][1]["content"]
        m = ANS_RE.search(r["messages"][2]["content"])
        if not m:
            c["no_answer"] += 1
            continue
        reply = MARKER + grail_reply(user, e.target_pose, m.group(1).strip(), "")
        r["messages"][2]["content"] = reply
        r["messages"][0]["content"] = systems["s"]
        imgs = [os.path.relpath(Path(remap_path(p)) if Path(remap_path(p)).is_absolute() else root / remap_path(p), root) for p in r["images"]]
        records.append({"messages": r["messages"], "images": imgs})
        y, _ = direction_class(e.turns[j].pose_before, e.target_pose)
        c[f"yaw_{y}"] += 1
        c["encounter_yes" if "target_encounter=yes" in reply else "encounter_no"] += 1
        r["meta"] = {**r["meta"], "kind": "onpolicy_perception", "episode": e.episode_id, "turn_index": j}
        sft.append(r)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    n_on = len(records)
    if a.mix_with:
        src = Path(a.mix_with)
        info = json.loads((src / "dataset_info.json").read_text())
        records = json.loads((src / info[next(iter(info))]["file_name"]).read_text()) + records
    (out / f"{a.name}.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    (out / "dataset_info.json").write_text(json.dumps({a.name: {
        "file_name": f"{a.name}.json", "formatting": "sharegpt", "columns": {"messages": "messages", "images": "images"},
        "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"},
    }}, indent=2), encoding="utf-8")
    (out / "sft_onpolicy.json").write_text(json.dumps(sft, ensure_ascii=False), encoding="utf-8")
    imgs = sorted({im for r in records for im in r["images"]})
    (out / "images.txt").write_text("\n".join(imgs) + "\n", encoding="utf-8")
    stats = {"name": a.name, "pools": a.pools, "onpolicy_rows": n_on, "mixed_with": a.mix_with, "rows": len(records),
             "counts": dict(c), "per_episode": a.per_episode, "seed": a.seed}
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
