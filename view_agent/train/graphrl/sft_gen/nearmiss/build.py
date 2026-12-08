"""Near-miss demonstrations: the ORIGINAL target, the agent's own prefix up to the turn where
it came closest to that target, then a submit turn.

  reach      some executed pose lies inside the success threshold: cut at the first such
             turn and submit the current pose ("the current view is the target" bank)
  near-miss  the closest executed pose is within `--max-dist` step units (default 2) but
             outside the threshold: cut there and submit the target pose ("the target is
             one or two steps away; submit without moving" bank)

``--graph`` (graph_near_miss): scene-level. Every rollout of the scene is a candidate prefix
for every target of the scene: a trajectory B (any prompt) that passed within ``--max-dist``
of prompt A's target yields the task (start = B's start, target = A's target view), prefix = B
up to its closest turn, submit = A's target pose. A == B's own prompt is the plain near miss.
Prefix turns of a borrowed trajectory keep their perception and actions but get a
target-agnostic "keep exploring" reasoning (Qwen bank ``explore``), since their own reasoning
talks about another target; ``masks.json`` marks those spans for trainers that can mask.
``--stitch`` additionally allows same-prompt rollouts to be joined at turn boundaries (union
view graph, BFS over turns) for the shortest route to a near node.

No goal relabeling and no rendered goals: the target image is the row's own. Same output
layout as her_final.py (LLaMA-Factory sharegpt + sft.json + stats.json).

    python -m view_agent.train.graphrl.sft_gen.nearmiss.build --pool exps/pools/d0_scannet_half_pass8.jsonl \
        --jsonl data/viewagent15k_scannet/interactive_view_planning_train.jsonl --k 1024 --out exps/sft/nearmiss_k1024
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
from typing import List, Optional

from view_agent.train.graphrl.sft_gen.graph.build import BANDS, _REASONING_SECTION, band_of, load_submit_templates
from view_agent.train.graphrl.sft_gen.hindsight.build import to_llamafactory
from collections import deque

from view_agent.train.graphrl.sft_gen._common.nav import pose_key, unified_distance, within_threshold
from view_agent.train.graphrl.sft_gen._common.pool import Episode, group_by_prompt, group_by_scene, read_pool, set_path_remap
from view_agent.train.graphrl.sft_gen._common.encode import Demo, DemoTurn, demo_turn_of, fmt_submit, rows_of, system_prompt_of, topdown_pose_of


def cut_point(ep: Episode, max_dist: float) -> Optional[tuple[int, str, float]]:
    """(T, kind, distance): the prefix length to keep and whether it is a reach or a near miss."""
    poses = [(0, ep.init_pose)] + [(t.turn, t.pose_after) for t in ep.turns if t.ok and t.pose_after is not None]
    for k, p in poses:
        if within_threshold(p, ep.target_pose):
            return (k, "reach", unified_distance(p, ep.target_pose)) if _prefix_ok(ep, k) else None
    d, k = min((unified_distance(p, ep.target_pose), k) for k, p in poses)
    if d <= max_dist and _prefix_ok(ep, k):
        return (k, "near", d)
    return None


def _prefix_ok(ep: Episode, T: int) -> bool:
    """Turns 1..T executed navigation and turn T+1 exists (its current view is the view at s_T)."""
    return T < len(ep.turns) and all(t.ok and t.actions for t in ep.turns[:T])


def make_demo(ep: Episode, T: int, kind: str, row: dict, rng: random.Random, banks: dict) -> Demo:
    turns: List[DemoTurn] = []
    incoming: Optional[List[str]] = None
    for t in ep.turns[:T]:
        turns.append(demo_turn_of(t, incoming))
        incoming = list(t.actions)
    nxt = ep.turns[T]                                   # its current view is the view at s_T
    cur = nxt.sections.get("perception", "").strip() or "(see the current view)"
    if kind == "reach":
        reasoning, submit_pose = rng.choice(banks["here"]), list(nxt.pose_before)
    else:
        reasoning, submit_pose = rng.choice(banks["near"]), list(ep.target_pose)
    turns.append(DemoTurn(pose=nxt.pose_before, image=nxt.image_current, incoming=incoming,
                          think=f"<perception>{cur}</perception>\n<reasoning>{reasoning}</reasoning>\n",
                          answer=fmt_submit(submit_pose), actions=[]))
    first = ep.turns[0]
    d = unified_distance(nxt.pose_before, ep.target_pose)
    return Demo(
        demo_id=f"{ep.episode_id}:nearmiss{T}", jsonl_idx=ep.jsonl_idx, scene_id=ep.scene_id,
        target_image=first.image_target, target_pose=list(ep.target_pose),
        topdown_image=first.image_topdown, topdown_pose=topdown_pose_of(row), turns=turns,
        meta={"T": T, "L": sum(len(t.actions) for t in ep.turns[:T]), "s": 0 if kind == "reach" else max(1, int(round(d))),
              "d0": -1, "band": band_of(unified_distance(ep.init_pose, ep.target_pose)), "regret": 0, "kind": kind,
              "dist_at_submit": d, "goal_from_sibling": False, "source_episode": ep.episode_id,
              "original_success": ep.success, "goal_within_threshold_of_original_target": kind == "reach"},
    )


# ---------------------------------------------------------------------------- graph-stitched
def graph_candidates(group: List[Episode], max_dist: float, per_prompt: int) -> List[dict]:
    """Stitched prefixes for one prompt: BFS over turn edges of the union graph from the start
    to the ``per_prompt`` nearest nodes within ``max_dist`` of the target. Each candidate:
    {"path": [(episode, turn_idx), ...], "end": pose_key, "kind": reach|near, "dist": d}."""
    by_id = {e.episode_id: e for e in group}
    init = group[0].init_pose
    target = group[0].target_pose
    poses: dict = {pose_key(init): list(init)}
    edges: dict = {}                      # src key -> list of (dst key, episode_id, turn index)
    starts: dict = {}                     # key -> (episode_id, turn index) of a turn that starts there (for the submit view)
    for e in group:
        for i, t in enumerate(e.turns):
            if not (t.ok and t.actions and t.pose_after is not None):
                break                     # a prefix must be executed turns only
            a, b = pose_key(t.pose_before), pose_key(t.pose_after)
            poses.setdefault(a, list(t.pose_before)); poses.setdefault(b, list(t.pose_after))
            edges.setdefault(a, []).append((b, e.episode_id, i))
            starts.setdefault(a, (e.episode_id, i))
        last = e.turns[-1] if e.turns else None
        # the view the episode ended at: the submit turn (ok is False for submits in RL pools,
        # since "ok" means "navigation executed") or the last executed navigation turn
        if last is not None and (last.ok or last.submit is not None):
            starts.setdefault(pose_key(last.pose_before), (e.episode_id, len(e.turns) - 1))
    start = pose_key(init)
    dist = {start: 0}
    parent: dict = {start: None}
    q = deque([start])
    while q:
        u = q.popleft()
        for v, eid, i in edges.get(u, []):
            if v not in dist:
                dist[v] = dist[u] + 1
                parent[v] = (u, eid, i)
                q.append(v)
    near = [(dist[k], unified_distance(poses[k], target), k) for k in dist
            if unified_distance(poses[k], target) <= max_dist and k in starts]
    near.sort()
    out = []
    for depth, d, k in near[: per_prompt * 3]:
        path = []
        cur = k
        while parent[cur] is not None:
            u, eid, i = parent[cur]
            path.append((eid, i))
            cur = u
        path.reverse()
        kind = "reach" if within_threshold(poses[k], target) else "near"
        out.append({"path": path, "end": k, "kind": kind, "dist": d, "view": starts[k], "depth": depth})
    return out


def scene_candidates(scene_eps: List[Episode], rows: List[dict], max_dist: float) -> List[dict]:
    """(trajectory B, target A) pairs of one scene: B's first executed pose within max_dist of
    A's target. {"ep": B, "T": cut, "kind": reach|near, "dist": d, "target_idx": A's jsonl_idx}."""
    targets = {}
    for e in scene_eps:
        targets.setdefault(e.jsonl_idx, list(e.target_pose))
    out = []
    for e in scene_eps:
        poses = [(0, e.init_pose)]
        for t in e.turns:
            if not (t.ok and t.actions and t.pose_after is not None):
                break
            poses.append((t.turn, t.pose_after))
        for a_idx, tgt in targets.items():
            best = None
            for k, p in poses:
                d = unified_distance(p, tgt)
                if within_threshold(p, tgt):
                    best = (k, "reach", d); break
                if d <= max_dist and (best is None or d < best[2]):
                    best = (k, "near", d)
            if best is None or not _prefix_ok(e, best[0]):
                continue
            out.append({"ep": e, "T": best[0], "kind": best[1], "dist": best[2], "target_idx": a_idx,
                        "own": a_idx == e.jsonl_idx})
    return out


def make_scene_demo(c: dict, rows: List[dict], rng: random.Random, banks: dict) -> Demo:
    """A demo for the task (start of c["ep"], target of rows[c["target_idx"]])."""
    ep, T, kind = c["ep"], c["T"], c["kind"]
    a_row = rows[c["target_idx"]]
    target_pose = list(next(x for x in [ep] if True).target_pose) if c["own"] else _target_pose_of(a_row)
    turns: List[DemoTurn] = []
    incoming: Optional[List[str]] = None
    for t in ep.turns[:T]:
        dt = demo_turn_of(t, incoming)
        if not c["own"]:
            # borrowed prefix: its reasoning is about another target -> target-agnostic text
            per = t.sections.get("perception", "").strip() or "(see the current view)"
            dt.think = f"<perception>{per}</perception>\n<reasoning>{rng.choice(banks['explore'])}</reasoning>\n"
        turns.append(dt)
        incoming = list(t.actions)
    nxt = ep.turns[T]
    cur = nxt.sections.get("perception", "").strip() or "(see the current view)"
    if kind == "reach":
        reasoning, submit_pose = rng.choice(banks["here"]), list(nxt.pose_before)
    else:
        reasoning, submit_pose = rng.choice(banks["near"]), list(target_pose)
    turns.append(DemoTurn(pose=nxt.pose_before, image=nxt.image_current, incoming=incoming,
                          think=f"<perception>{cur}</perception>\n<reasoning>{reasoning}</reasoning>\n",
                          answer=fmt_submit(submit_pose), actions=[]))
    first = ep.turns[0]
    d = c["dist"]
    target_image = first.image_target if c["own"] else _target_image_of(a_row, first.image_target)
    return Demo(
        demo_id=f"{ep.episode_id}:gnm{T}:{c['target_idx']}", jsonl_idx=ep.jsonl_idx, scene_id=ep.scene_id,
        target_image=target_image, target_pose=list(target_pose),
        topdown_image=first.image_topdown, topdown_pose=topdown_pose_of(rows[ep.jsonl_idx]), turns=turns,
        meta={"T": T, "L": sum(len(t.actions) for t in ep.turns[:T]), "s": 0 if kind == "reach" else max(1, int(round(d))),
              "d0": -1, "band": band_of(unified_distance(ep.init_pose, target_pose)), "regret": 0, "kind": kind,
              "dist_at_submit": d, "goal_from_sibling": not c["own"], "target_jsonl_idx": c["target_idx"],
              "source_episode": ep.episode_id, "original_success": ep.success,
              "goal_within_threshold_of_original_target": kind == "reach" and c["own"]},
    )


def _target_pose_of(row: dict) -> List[float]:
    import numpy as np
    from view_agent.envs._common.geometry import c2w_extrinsic_to_se3
    return [float(x) for x in c2w_extrinsic_to_se3(np.asarray(row["image_detail"]["target_view"]["c2w_extrinsics"], dtype=float), degrees=True)]


def _target_image_of(row: dict, like: str) -> str:
    """The row's target frame, located next to the corpus like the pool's own paths."""
    rel = row["image_detail"]["target_view"]["path"]
    cand = os.path.join(ROOT, "data", "viewagent15k_scannet", rel)
    return cand


def make_graph_demo(group_by_id: dict, row: dict, cand: dict, rng: random.Random, banks: dict, jsonl_idx: int,
                    scene_id: str) -> Demo:
    turns: List[DemoTurn] = []
    incoming: Optional[List[str]] = None
    for eid, i in cand["path"]:
        t = group_by_id[eid].turns[i]
        turns.append(demo_turn_of(t, incoming))
        incoming = list(t.actions)
    v_eid, v_i = cand["view"]
    view_turn = group_by_id[v_eid].turns[v_i]
    cur = view_turn.sections.get("perception", "").strip() or "(see the current view)"
    target_pose = list(group_by_id[v_eid].target_pose)
    if cand["kind"] == "reach":
        reasoning, submit_pose = rng.choice(banks["here"]), list(view_turn.pose_before)
    else:
        reasoning, submit_pose = rng.choice(banks["near"]), target_pose
    turns.append(DemoTurn(pose=view_turn.pose_before, image=view_turn.image_current, incoming=incoming,
                          think=f"<perception>{cur}</perception>\n<reasoning>{reasoning}</reasoning>\n",
                          answer=fmt_submit(submit_pose), actions=[]))
    first_ep = group_by_id[cand["path"][0][0]] if cand["path"] else group_by_id[v_eid]
    first = first_ep.turns[0]
    T = len(cand["path"])
    d = cand["dist"]
    return Demo(
        demo_id=f"{first_ep.episode_id}:nmgraph{T}:{cand['end'][0]:.2f}_{cand['end'][1]:.2f}", jsonl_idx=jsonl_idx,
        scene_id=scene_id, target_image=first.image_target, target_pose=target_pose,
        topdown_image=first.image_topdown, topdown_pose=topdown_pose_of(row), turns=turns,
        meta={"T": T, "L": sum(len(group_by_id[e].turns[i].actions) for e, i in cand["path"]),
              "s": 0 if cand["kind"] == "reach" else max(1, int(round(d))), "d0": -1,
              "band": band_of(unified_distance(first_ep.init_pose, target_pose)), "regret": 0, "kind": cand["kind"],
              "dist_at_submit": d, "goal_from_sibling": len({e for e, _ in cand["path"]}) > 1,
              "stitched_episodes": len({e for e, _ in cand["path"]}), "source_episode": first_ep.episode_id,
              "original_success": first_ep.success, "goal_within_threshold_of_original_target": cand["kind"] == "reach"},
    )


ROOT = "."   # repo root, set by main() from --root


def build(pool: Path, jsonl: Path, k: int, out: Path, seed: int, max_dist: float, per_prompt: int,
          name: Optional[str], reach_only: bool, graph: bool = False, stitch: bool = False,
          bands: Optional[dict] = None, reach_share: float = 0.2) -> dict:
    rng = random.Random(seed)
    root = Path(ROOT).resolve()
    rows_ds = [json.loads(l) for l in open(jsonl, encoding="utf-8")]
    episodes = list(read_pool(pool))
    cands = []
    for e in episodes:
        c = cut_point(e, max_dist)
        if c and (c[1] == "reach" or not reach_only):
            cands.append((e, *c))
    rng.shuffle(cands)
    cands.sort(key=lambda x: 0 if x[2] == "reach" else 1)          # every reach first, then the near misses
    chosen, seen, per = [], set(), Counter()
    for e, T, kind, d in cands:
        key = hashlib.sha1(f"{e.jsonl_idx}|{'|'.join(a for t in e.turns[:T] for a in t.actions)}".encode()).hexdigest()[:16]
        if key in seen or per[e.jsonl_idx] >= per_prompt:
            continue
        seen.add(key)
        per[e.jsonl_idx] += 1
        chosen.append((e, T, kind, d))
        if len(chosen) >= k:
            break
    banks = {kind: load_submit_templates(kind) for kind in ("here", "near", "explore")}
    system_prompt = system_prompt_of(episodes[0])
    stitched_stats: dict = {}
    if graph and not stitch:
        # scene-level: (trajectory, target) pairs across all prompts of the scene
        scenes = group_by_scene(episodes)
        sc = [c for _, eps_s in scenes.items() for c in scene_candidates(eps_s, rows_ds, max_dist)]
        if reach_only:
            sc = [c for c in sc if c["kind"] == "reach"]
        # A borrowed trajectory must have moved at least one turn: many rollouts start inside
        # some other target's threshold, and "submit at turn 1 without moving" would flood K.
        sc = [c for c in sc if c["own"] or c["T"] >= 1]
        rng.shuffle(sc)
        reach_cap = int(round(k * reach_share))
        names = [b[0] for b in BANDS]
        want = None
        if bands:
            want = {b: int(round(k * bands.get(b, 0.0))) for b in names}
            while sum(want.values()) < k: want[max(want, key=want.get)] += 1
        taken: Counter = Counter()
        chosen_c, seen_c, per_target, per_traj = [], set(), Counter(), Counter()
        for c in sc:
            e = c["ep"]
            key = f"{e.jsonl_idx}|{c['target_idx']}|{'|'.join(a for t in e.turns[:c['T']] for a in t.actions)}"
            band = band_of(unified_distance(e.init_pose, rows_ds[c["target_idx"]] and (e.target_pose if c["own"] else _target_pose_of(rows_ds[c["target_idx"]]))))
            if key in seen_c or per_target[c["target_idx"]] >= per_prompt or per_traj[e.episode_id] >= 2:
                continue
            if want is not None and taken[band] >= want[band]:
                continue
            if c["kind"] == "reach" and taken["reach"] >= reach_cap:
                continue
            seen_c.add(key); per_target[c["target_idx"]] += 1; per_traj[e.episode_id] += 1; taken[band] += 1
            taken[c["kind"]] += 1
            chosen_c.append(c)
            if len(chosen_c) >= k:
                break
        demos = [make_scene_demo(c, rows_ds, rng, banks) for c in chosen_c]
        chosen = [(c["ep"], c["T"], c["kind"], c["dist"]) for c in chosen_c]
        stitched_stats = {"scene_candidates": len(sc), "candidates_own": sum(c["own"] for c in sc),
                          "candidates_cross": sum(not c["own"] for c in sc),
                          "chosen_cross_target": sum(not c["own"] for c in chosen_c),
                          "targets_covered": len({c["target_idx"] for c in chosen_c}),
                          "bands_targets": want}
        cands = sc
    elif graph and stitch:
        groups = group_by_prompt(episodes)
        gcands = []
        for idx, group in groups.items():
            by_id = {e.episode_id: e for e in group}
            for c in graph_candidates(group, max_dist, per_prompt):
                if reach_only and c["kind"] != "reach":
                    continue
                gcands.append((idx, by_id, c))
        rng.shuffle(gcands)
        gcands.sort(key=lambda x: 0 if x[2]["kind"] == "reach" else 1)
        chosen_g, seen_g, per_g = [], set(), Counter()
        for idx, by_id, c in gcands:
            key = f"{idx}|{c['path']}"
            if key in seen_g or per_g[idx] >= per_prompt:
                continue
            seen_g.add(key); per_g[idx] += 1
            chosen_g.append((idx, by_id, c))
            if len(chosen_g) >= k:
                break
        demos = [make_graph_demo(by_id, rows_ds[idx], c, rng, banks, idx, next(iter(by_id.values())).scene_id)
                 for idx, by_id, c in chosen_g]
        chosen = [(next(iter(by_id.values())), len(c["path"]), c["kind"], c["dist"]) for idx, by_id, c in chosen_g]
        stitched_stats = {"graph_candidates": len(gcands), "prompts_with_candidates": len({i for i, _, _ in gcands}),
                          "stitched_from_2plus_episodes": sum(1 for _, _, c in chosen_g if len({e for e, _ in c["path"]}) > 1),
                          "depth_hist": dict(sorted(Counter(c["depth"] for _, _, c in chosen_g).items()))}
        cands = gcands
    else:
        demos = [make_demo(e, T, kind, rows_ds[e.jsonl_idx], rng, banks) for e, T, kind, d in chosen]
    sft_rows = [r for dm in demos for r in rows_of(dm, system_prompt)]
    masks = []
    for r in sft_rows:
        a = r["messages"][2]["content"]
        m = _REASONING_SECTION.search(a)
        is_submit = r["meta"]["turn"] == r["meta"]["T"] + 1
        masks.append({"demo_id": r["meta"]["demo_id"], "turn": r["meta"]["turn"],
                      "mask_spans": [[m.start(), m.end()]] if (m and not is_submit) else []})
    name = name or ("reach" if reach_only else ("graph_near_miss" if (graph and stitch) else ("scene_near_miss" if graph else "near_miss")))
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
    (out / "sft.json").write_text(json.dumps(sft_rows, ensure_ascii=False), encoding="utf-8")
    imgs = sorted({im for r in records for im in r["images"]})
    (out / "images.txt").write_text("\n".join(imgs) + "\n", encoding="utf-8")
    metas = [dm.meta for dm in demos]
    stats = {
        "name": name, "k": k, "episodes_total": len(episodes), "candidates": len(cands), "graph": graph, **stitched_stats,
        "candidates_by_kind": dict(Counter((c["kind"] if isinstance(c, dict) else (c[2]["kind"] if graph else c[2])) for c in cands)), "chosen": len(chosen),
        "chosen_by_kind": dict(Counter(m["kind"] for m in metas)), "rows": len(sft_rows),
        "prompts": len({m.get("source_episode") and d.jsonl_idx for d, m in zip(demos, metas)}), "bands": dict(Counter(m["band"] for m in metas)),
        "s_hist": dict(sorted(Counter(m["s"] for m in metas).items())),
        "submit_turn_hist": dict(sorted(Counter(m["T"] + 1 for m in metas).items())),
        "T_mean": statistics.mean(m["T"] for m in metas) if metas else None,
        "dist_at_submit_mean": statistics.mean(m["dist_at_submit"] for m in metas) if metas else None,
        "distinct_images": len(imgs), "templates": {k2: len(v) for k2, v in banks.items()},
        "settings": {"max_dist": max_dist, "per_prompt": per_prompt, "seed": seed, "media_dir": str(root)},
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--k", type=int, default=1024)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-dist", type=float, default=2.0, help="near-miss radius in step units")
    ap.add_argument("--per-prompt", type=int, default=2)
    ap.add_argument("--name", default=None)
    ap.add_argument("--reach-only", action="store_true")
    ap.add_argument("--graph", action="store_true", help="scene-level: any trajectory of the scene x any target of the scene")
    ap.add_argument("--stitch", action="store_true", help="with --graph: same-prompt stitching at turn boundaries instead")
    ap.add_argument("--bands", default=None, help="short,medium,long weights of K (scene-level graph only)")
    ap.add_argument("--reach-share", type=float, default=0.2, help="scene-level: at most this share of K may be reach demos")
    ap.add_argument("--root", default=".", help="repo root (image paths are written relative to it)")
    ap.add_argument("--path-remap", default="", help="<from>=<to>[;...] for pools built on another machine")
    args = ap.parse_args()
    global ROOT
    ROOT = args.root
    set_path_remap(args.path_remap)
    bands = None
    if args.bands:
        w = [float(x) for x in args.bands.split(",")]
        bands = {b[0]: x / sum(w) for b, x in zip(BANDS, w)}
    print(json.dumps(build(Path(args.pool), Path(args.jsonl), args.k, Path(args.out), args.seed, args.max_dist,
                           args.per_prompt, args.name, args.reach_only, graph=args.graph, stitch=args.stitch,
                           bands=bands, reach_share=args.reach_share), indent=2))


if __name__ == "__main__":
    main()
