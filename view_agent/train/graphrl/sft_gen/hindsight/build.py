"""The HER-final baseline datasets (user spec, 2026-09-21), written for LLaMA-Factory.

    python -m view_agent.train.graphrl.sft_gen.hindsight.build --pool exps/pools/d0_scannet_half_pass8.jsonl \
        --jsonl data/viewagent15k_scannet/interactive_view_planning_train.jsonl \
        --k 1024 --out exps/sft/her_final [--filter-goal]

One demonstration per sampled episode, taken from the episode's LAST two turns:

* the view the policy saw at its second-to-last turn (turn N-1) becomes the TARGET,
* turns 1..N-1 are kept verbatim (perception of the current view, reasoning, answer),
* the last turn (N) is rewritten: perception = its own description of the current view,
  reasoning = a template sentence ("the view I saw last turn matches the target, so I
  submit that pose"), answer = submit(pose of the turn N-1 view). That pose is printed in
  the prompt's TRAJECTORY HISTORY, so the demonstration teaches: recognise that a view you
  already stood at is the target and submit its pose from the history.

``baseline``: K episodes drawn uniformly among those whose turn N-1 executed navigation
(so turn N sees a new view). ``--filter-goal``: the same, restricted to episodes whose
target frame is informative (edge density >= 0.02 and grey std >= 10, the corpus
generator's test); same K.

Output: ``<out>/<name>.json`` (sharegpt records: messages with <image> markers, images)
and ``<out>/dataset_info.json`` for LLaMA-Factory (register with ``media_dir`` = the
repo root; image paths are relative to it). ``masks.json`` keeps, per record and turn,
the character spans of the reasoning that was written for the ORIGINAL target, for a
trainer that can exclude them from the loss.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

from view_agent.envs._common.data_processing.view_pairs import informativeness
from view_agent.train.graphrl.sft_gen.graph.build import BANDS, band_of, _REASONING_SECTION
from view_agent.train.graphrl.sft_gen._common.nav import nav_distance, unified_distance, within_threshold
from view_agent.train.graphrl.sft_gen._common.pool import Episode, read_pool, remap_path, set_path_remap
from view_agent.train.graphrl.sft_gen._common.encode import Demo, DemoTurn, demo_turn_of, fmt_submit, rows_of, system_prompt_of, topdown_pose_of

TEMPLATES_PATH = Path(__file__).resolve().parent.parent / "templates" / "submit_reasoning.json"
FALLBACK_TEMPLATES = [
    "The view I observed on the previous turn already matched the target view closely, so the target camera pose is the pose recorded for that turn; I submit it now.",
    "Comparing the target view with the trajectory history, the previous turn's view is the match. Its camera pose is in the history, so I submit that pose.",
    "The last view in my history lines up with the target view in layout and viewpoint; no further movement is needed, and I submit the camera pose of that view.",
]


def load_templates() -> List[str]:
    if TEMPLATES_PATH.is_file():
        data = json.loads(TEMPLATES_PATH.read_text(encoding="utf-8"))
        items = data["templates"] if isinstance(data, dict) else data
        if items:
            return [str(x).strip() for x in items if str(x).strip()]
    return FALLBACK_TEMPLATES


def goal_view_ok(image_path: str, min_edge: float = 0.02, min_std: float = 10.0) -> bool:
    img = np.asarray(Image.open(remap_path(image_path)).convert("RGB"))
    edge, std = informativeness(img)
    return edge >= min_edge and std >= min_std


def eligible(ep: Episode, require_images: bool = True) -> bool:
    """Turn N-1 executed navigation and turn N exists (its current view is new)."""
    if len(ep.turns) < 2:
        return False
    prev = ep.turns[-2]
    if not (bool(prev.ok and prev.actions) and all(t.ok and t.actions for t in ep.turns[:-2])):
        return False
    return (not require_images) or all(t.image_current for t in ep.turns)


def goal_pose_of(ep: Episode) -> List[float]:
    """HER-final goal: the view the agent saw at turn N-1 (before that turn's actions)."""
    return list(ep.turns[-2].pose_before)


def band_of_episode(ep: Episode) -> str:
    return band_of(unified_distance(ep.init_pose, goal_pose_of(ep)))


def select_episodes(cands: List[Episode], k: int, rng: random.Random,
                    bands: Optional[Dict[str, float]] = None) -> tuple[List[Episode], dict]:
    """K episodes from the (already shuffled) eligible list: a plain random draw, or K split
    across short/medium/long by weight with backfill from the nearest band; deduplicated on
    (prompt, action sequence)."""
    chosen: List[Episode] = []
    seen: set = set()

    def dedup_key(e: Episode) -> str:
        return hashlib.sha1(f"{e.jsonl_idx}|{'|'.join(a for t in e.turns[:-1] for a in t.actions)}".encode()).hexdigest()[:16]

    if bands is None:
        for e in cands:
            key = dedup_key(e)
            if key in seen:
                continue
            seen.add(key)
            chosen.append(e)
            if len(chosen) >= k:
                break
        return chosen, {}
    names = [b[0] for b in BANDS]
    want = {b: int(round(k * bands.get(b, 0.0))) for b in names}
    while sum(want.values()) < k:
        want[max(want, key=want.get)] += 1
    while sum(want.values()) > k:
        want[max(want, key=want.get)] -= 1
    taken: Counter = Counter()
    for e in cands:
        b = band_of_episode(e)
        key = dedup_key(e)
        if taken[b] >= want[b] or key in seen:
            continue
        seen.add(key)
        chosen.append(e)
        taken[b] += 1
    filled = dict(taken)
    backfilled: Counter = Counter()
    rank = {b: i for i, b in enumerate(names)}
    for b_short in sorted((b for b in names if want[b] > taken[b]), key=lambda b: rank[b]):
        need = want[b_short] - taken[b_short]
        for b_from in sorted((x for x in names if x != b_short), key=lambda x: (abs(rank[x] - rank[b_short]), rank[x])):
            for e in cands:
                if need <= 0:
                    break
                key = dedup_key(e)
                if band_of_episode(e) != b_from or key in seen:
                    continue
                seen.add(key)
                chosen.append(e)
                backfilled[b_from] += 1
                need -= 1
            if need <= 0:
                break
    return chosen, {"targets": want, "filled_in_band": filled, "backfilled_from": dict(backfilled),
                    "supply_by_band": dict(Counter(band_of_episode(e) for e in cands))}


def make_demo(ep: Episode, row: dict, rng: random.Random, templates: List[str]) -> Demo:
    n = len(ep.turns)
    prev, last = ep.turns[n - 2], ep.turns[n - 1]
    turns: List[DemoTurn] = []
    incoming: Optional[List[str]] = None
    for t in ep.turns[: n - 1]:
        turns.append(demo_turn_of(t, incoming))
        incoming = list(t.actions)
    cur = last.sections.get("perception", "").strip() or "(see the current view)"
    prefix = f"<perception>{cur}</perception>\n<reasoning>{rng.choice(templates)}</reasoning>\n"
    turns.append(DemoTurn(pose=last.pose_before, image=last.image_current, incoming=incoming,
                          think=prefix, answer=fmt_submit(prev.pose_before), actions=[]))
    first = ep.turns[0]
    goal_pose = list(prev.pose_before)
    d0 = nav_distance(ep.init_pose, goal_pose)
    return Demo(
        demo_id=f"{ep.episode_id}:herfinal", jsonl_idx=ep.jsonl_idx, scene_id=ep.scene_id,
        target_image=prev.image_current, target_pose=goal_pose,
        topdown_image=first.image_topdown, topdown_pose=topdown_pose_of(row), turns=turns,
        meta={"T": n - 1, "L": sum(len(t.actions) for t in ep.turns[: n - 1]), "s": nav_distance(last.pose_before, goal_pose),
              "d0": d0, "band": band_of(unified_distance(ep.init_pose, goal_pose)), "regret": 0,
              "goal_from_sibling": False, "source_episode": ep.episode_id,
              "original_success": ep.success, "goal_within_threshold_of_original_target":
                  within_threshold(goal_pose, ep.target_pose)},
    )


def to_llamafactory(rows: List[dict], root: Path) -> List[dict]:
    out = []
    for r in rows:
        images = [os.path.relpath(remap_path(p), root) for p in r["images"]]
        out.append({"messages": r["messages"], "images": images})
    return out


ROOT = "."   # repo root, set by main() from --root


def build(pool: Path, jsonl: Path, k: int, out: Path, filter_goal: bool, seed: int, name: Optional[str] = None,
          bands: Optional[Dict[str, float]] = None) -> dict:
    rng = random.Random(seed)
    root = Path(ROOT).resolve()
    rows_ds = [json.loads(l) for l in open(jsonl, encoding="utf-8")]
    episodes = list(read_pool(pool))
    cands = [e for e in episodes if eligible(e)]
    n_eligible = len(cands)
    dropped_uninformative = 0
    if filter_goal:
        keep = []
        for e in cands:
            if goal_view_ok(e.turns[-2].image_current):
                keep.append(e)
            else:
                dropped_uninformative += 1
        cands = keep
    rng.shuffle(cands)
    templates = load_templates()
    chosen, selection = select_episodes(cands, k, rng, bands)
    system_prompt = system_prompt_of(episodes[0])
    demos = [make_demo(e, rows_ds[e.jsonl_idx], rng, templates) for e in chosen]
    sft_rows = [r for d in demos for r in rows_of(d, system_prompt)]
    masks = []
    for r in sft_rows:
        a = r["messages"][2]["content"]
        m = _REASONING_SECTION.search(a)
        is_submit = r["meta"]["turn"] == r["meta"]["T"] + 1
        masks.append({"demo_id": r["meta"]["demo_id"], "turn": r["meta"]["turn"],
                      "mask_spans": [[m.start(), m.end()]] if (m and not is_submit) else []})
    name = name or (("her_final_filtered" if filter_goal else "her_final")
                    + (f"_b{''.join(str(int(round(100 * bands[b[0]]))) for b in BANDS)}" if bands else ""))
    out.mkdir(parents=True, exist_ok=True)
    records = to_llamafactory(sft_rows, root)
    (out / f"{name}.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    (out / "dataset_info.json").write_text(json.dumps({name: {
        "file_name": f"{name}.json", "formatting": "sharegpt",
        "columns": {"messages": "messages", "images": "images"},
        "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user",
                 "assistant_tag": "assistant", "system_tag": "system"},
    }}, indent=2), encoding="utf-8")
    (out / "masks.json").write_text(json.dumps(masks), encoding="utf-8")
    (out / "sft.json").write_text(json.dumps(sft_rows, ensure_ascii=False), encoding="utf-8")   # the viewer/spotcheck form
    metas = [d.meta for d in demos]
    stats = {
        "name": name, "k": k, "episodes_total": len(episodes), "eligible": n_eligible,
        "dropped_uninformative_goal": dropped_uninformative, "chosen": len(chosen),
        "rows": len(sft_rows), "prompts": len({e.jsonl_idx for e in chosen}),
        "bands": dict(Counter(m["band"] for m in metas)),
        "selection": selection,
        "s_hist": dict(sorted(Counter(m["s"] for m in metas).items())),
        "T_mean": statistics.mean(m["T"] for m in metas) if metas else None,
        "L_mean": statistics.mean(m["L"] for m in metas) if metas else None,
        "d0_mean": statistics.mean(m["d0"] for m in metas) if metas else None,
        "original_success": sum(m["original_success"] for m in metas),
        "goal_within_threshold_of_original_target": sum(m["goal_within_threshold_of_original_target"] for m in metas),
        "assistant_chars": sum(len(r["messages"][2]["content"]) for r in sft_rows),
        "templates": len(templates), "templates_source": str(TEMPLATES_PATH) if TEMPLATES_PATH.is_file() else "fallback",
        "media_dir": str(root),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--k", type=int, default=1024)
    ap.add_argument("--out", required=True)
    ap.add_argument("--filter-goal", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--root", default=".", help="repo root (image paths are written relative to it)")
    ap.add_argument("--path-remap", default="", help="<from>=<to>[;...] for pools built on another machine")
    ap.add_argument("--bands", default=None,
                    help="short,medium,long weights of K (default: plain random). A band short of supply is backfilled.")
    args = ap.parse_args()
    global ROOT
    ROOT = args.root
    set_path_remap(args.path_remap)
    bands = None
    if args.bands:
        w = [float(x) for x in args.bands.split(",")]
        if len(w) != 3 or sum(w) <= 0:
            ap.error("--bands wants three non-negative weights: short,medium,long")
        bands = {b[0]: x / sum(w) for b, x in zip(BANDS, w)}
    print(json.dumps(build(Path(args.pool), Path(args.jsonl), args.k, Path(args.out), args.filter_goal, args.seed, args.name,
                           bands=bands), indent=2))


if __name__ == "__main__":
    main()
