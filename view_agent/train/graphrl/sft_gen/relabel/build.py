"""Hindsight relabel over the merged RL trajectories: ``reach`` demos + ``near`` demos.

    python -m view_agent.train.graphrl.sft_gen.relabel.build \
        --pools exps/rl/graph_near_miss_epoch_1/pool_cache.jsonl exps/rl/scene_near_miss_epoch_2/pool.jsonl \
                exps/rl/graph_nemi_rl_e3/pool.jsonl \
        --jsonl data/viewagent15k_scannet/interactive_view_planning_train.jsonl \
        --k-reach 1024 --k-near 512 --out exps/sft/her_nemi_graph_sft_e3_k1536 --name her_nemi_graph_sft_e3 \
        [--no-graph] [--rewrite-url http://127.0.0.1:8311/v1 --rewrite-model base] --root .

Two kinds of demonstration in one dataset:

* ``reach`` (hindsight relabel): the demo walks a real prefix and, at the turn whose CURRENT
  VIEW is the goal view (its pose inside the goal's success threshold), submits its own pose.
  The goal frame is that view. Prefix turns keep their perception and actions; their reasoning
  (written for the old target) is rewritten for the new goal by a Qwen3-VL server
  (``--rewrite-url``), text only.
    - graph arm: the SCENE's view graph -- every pose any rollout of any prompt of the scene
      stood at and described (exact poses: trajectories of different prompts join only where their
      lattices coincide, a path never jumps). START and END are random described nodes, the path is
      the cheapest turn path (fewest actions). Demos
      are spread evenly over scenes, at most one per prompt, band targets on d(START, END),
      goal frames filtered for informativeness.
    - ``--no-graph`` (baseline, plain random): one random trajectory, two random turns i < j,
      prefix = its turns i..j-1. No quotas, no balancing, no goal filter.
* ``near`` (near-miss, original target): the prefix stops within ``--max-dist`` steps of the
  target and submits the target pose; graph arm = shortest stitched path of the prompt's
  rollouts (``nearmiss.graph_candidates``), baseline = one trajectory cut at its closest turn.

stats.json reports, for both arms, the candidate supply per band, the detour of the chosen
prefixes against the corpus planner, per-scene coverage and (graph) multi-prompt junctions --
the evidence for what the graph adds, long-band samples in particular.
"""
from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import hashlib
import json
import math
import os
import random
import re
import statistics
import urllib.request
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from view_agent.train.graphrl.sft_gen.graph.build import BAND_NAMES, band_of, goal_view_ok, load_submit_templates
from view_agent.train.graphrl.sft_gen.nearmiss.build import cut_point, graph_candidates, make_demo, make_graph_demo
from view_agent.train.graphrl.sft_gen._common.encode import Demo, DemoTurn, episode_as_demo, fmt_submit, rows_of, system_prompt_of, topdown_pose_of
from view_agent.train.graphrl.sft_gen._common.nav import PoseKey, nav_distance, pose_key, unified_distance, within_threshold
from view_agent.train.graphrl.sft_gen._common.pool import Episode, group_by_prompt, group_by_scene, read_pool, remap_path, set_path_remap
from view_agent.train.graphrl.sft_gen._common.render import GoalRenderer
from view_agent.train.graphrl.sft_gen.relabel.geo_reason import direction_class

ROOT = "."


# ---------------------------------------------------------------------- the scene's turn graph
@dataclass
class View:
    """A turn that started at a node: its exact pose, frame and what the policy said it saw."""
    eid: str
    i: int
    pose: List[float]
    image: str
    perception: str


@dataclass
class SceneGraph:
    """Nodes are EXACT lattice poses (pose_key); an edge is one executed turn of one episode (its
    actions) from its start pose to its end pose. Rollouts of different prompts sit on different
    lattices and only join where their poses coincide exactly -- a path never jumps."""
    rep: Dict[int, List[float]] = field(default_factory=dict)                  # node id -> pose
    edges: Dict[int, List[Tuple[int, str, int]]] = field(default_factory=lambda: defaultdict(list))
    views: Dict[int, List[View]] = field(default_factory=lambda: defaultdict(list))
    visits: Counter = field(default_factory=Counter)
    _exact: Dict[PoseKey, int] = field(default_factory=dict)
    _before: Dict[Tuple[str, int], PoseKey] = field(default_factory=dict)     # (episode, turn) -> start pose key
    _after: Dict[Tuple[str, int], PoseKey] = field(default_factory=dict)      # (episode, turn) -> end pose key
    _n_actions: Dict[Tuple[str, int], int] = field(default_factory=dict)
    junction_nodes: int = 0                                                    # nodes visited by >1 prompt

    def node(self, pose: List[float]) -> int:
        k = pose_key(pose)
        n = self._exact.get(k)
        if n is None:
            n = len(self.rep)
            self.rep[n] = list(pose)
            self._exact[k] = n
        return n

    def bfs(self, start: int, max_turns: int = 10 ** 6, hop_penalty: float = 0.0):
        """Cheapest paths from ``start``: cost = atomic actions of the turns taken (joins are exact, so
        ``hop_penalty`` is only a guard). Returns (turns, parent) with ``turns`` the number of turns of
        the chosen path (paths longer than ``max_turns`` are cut)."""
        import heapq
        cost = {start: 0.0}
        turns = {start: 0}
        parent: Dict[int, Optional[Tuple[int, str, int]]] = {start: None}
        heap = [(0.0, start)]
        while heap:
            c, u = heapq.heappop(heap)
            if c > cost[u] or turns[u] >= max_turns:
                continue
            pu = parent[u]
            prev_after = self._after[pu[1], pu[2]] if pu is not None else None
            for v, eid, i in self.edges.get(u, []):
                w = c + self._n_actions[eid, i]
                if prev_after is not None and prev_after != self._before[eid, i]:
                    w += hop_penalty
                if w < cost.get(v, float("inf")):
                    cost[v] = w
                    turns[v] = turns[u] + 1
                    parent[v] = (u, eid, i)
                    heapq.heappush(heap, (w, v))
        return turns, parent

    @staticmethod
    def path(parent, end: int) -> List[Tuple[str, int]]:
        out = []
        cur = end
        while parent[cur] is not None:
            u, eid, i = parent[cur]
            out.append((eid, i))
            cur = u
        out.reverse()
        return out


def scene_graph(group: List[Episode]) -> SceneGraph:
    g = SceneGraph()
    for e in group:
        for i, t in enumerate(e.turns):
            if not t.image_current:
                continue
            a = g.node(t.pose_before)
            per = t.sections.get("perception", "").strip()
            if per:
                g.views[a].append(View(e.episode_id, i, list(t.pose_before), t.image_current, per))
            g.visits[a] += 1
            if not (t.ok and t.actions and t.pose_after is not None):
                break                                  # a prefix must be executed turns only
            b = g.node(t.pose_after)
            g._before[e.episode_id, i] = pose_key(t.pose_before)
            g._after[e.episode_id, i] = pose_key(t.pose_after)
            g._n_actions[e.episode_id, i] = len(t.actions)
            if a != b:
                g.edges[a].append((b, e.episode_id, i))
    # junctions: a pose that rollouts of more than one prompt stood at (where lattices coincide exactly)
    prompt_of = {e.episode_id: e.jsonl_idx for e in group}
    g.junction_nodes = sum(1 for vs in g.views.values() if len({prompt_of[v.eid] for v in vs}) > 1)
    return g


# ---------------------------------------------------------------------- reach candidates
@dataclass
class ReachCand:
    jsonl_idx: int                       # prompt of the trajectory the prefix starts on
    scene_id: str
    path: List[Tuple[str, int]]          # (episode_id, turn index) of the prefix turns
    view: Tuple[str, int]                # the turn whose frame/perception is the goal view (END)
    start_pose: List[float]
    goal_pose: List[float]
    d_start_end: float
    band: str
    depth: int
    dedup: str
    goal_image: str = ""
    L: int = 0                           # atomic actions in the prefix
    d0: int = -1                         # planner steps start -> goal
    cross_lattice_hops: int = 0          # consecutive prefix turns whose poses do not join exactly (must be 0)
    n_left: int = 0                      # turn_left / turn_right actions in the prefix (--balance-turns)
    n_right: int = 0
    dir_cls: Tuple[str, str] = ("", "")  # (yaw class, dominant translation) of the goal seen from the start (--dir-balance)


def _fill(c: ReachCand, by_id: Dict[str, Episode]) -> ReachCand:
    c.L = sum(len(by_id[e].turns[i].actions) for e, i in c.path)
    acts = [a for e, i in c.path for a in by_id[e].turns[i].actions]
    c.n_left, c.n_right = acts.count("turn_left"), acts.count("turn_right")
    c.dir_cls = direction_class(c.start_pose, c.goal_pose)
    c.d0 = nav_distance(c.start_pose, c.goal_pose)
    hops = 0
    prev_after = None
    for e, i in c.path:
        t = by_id[e].turns[i]
        if prev_after is not None and pose_key(prev_after) != pose_key(t.pose_before):
            hops += 1
        prev_after = t.pose_after
    v = by_id[c.view[0]].turns[c.view[1]]
    if prev_after is not None and pose_key(prev_after) != pose_key(v.pose_before):
        hops += 1
    c.cross_lattice_hops = hops
    return c


def sample_reach_graph(scene: str, group: List[Episode], g: SceneGraph, n: int, rng: random.Random,
                       min_sep: float, max_turns: int, start_mode: str = "any") -> List[ReachCand]:
    """``n`` random (START, END) node pairs of the scene graph; END reachable in 1..max_turns turns,
    at least ``min_sep`` step units from START and outside its success threshold. The end band is
    drawn first (uniformly over the bands available from that start), then a node of that band --
    a plain uniform draw over reachable nodes is short-band almost every time."""
    starts = [k for k, vs in g.views.items() if vs]
    if start_mode == "init":                       # only the prompts' own initial poses
        inits = {pose_key(e.init_pose) for e in group}
        starts = [k for k in starts if pose_key(g.rep[k]) in inits]
    out: List[ReachCand] = []
    if not starts:
        return out
    seen = set()
    for _ in range(n * 8):
        if len(out) >= n:
            break
        s = rng.choice(starts)
        sv = rng.choice(g.views[s])
        dist, parent = g.bfs(s, max_turns=max_turns)
        by_band: Dict[str, List[int]] = defaultdict(list)
        for k, d in dist.items():
            if not (1 <= d <= max_turns) or not g.views.get(k):
                continue
            u = unified_distance(sv.pose, g.rep[k])
            if u >= min_sep and not within_threshold(sv.pose, g.rep[k]):
                by_band[band_of(u)].append(k)
        if not by_band:
            continue
        e = rng.choice(by_band[rng.choice(sorted(by_band))])
        if (s, e) in seen:
            continue
        seen.add((s, e))
        path = g.path(parent, e)
        first_eid, first_i = path[0]
        view = next((v for v in g.views[e] if v.eid == path[-1][0] and v.i == path[-1][1] + 1), None) or rng.choice(g.views[e])
        # the START view is the first prefix turn's own view
        start_pose = list(g.views[s][0].pose)
        for v in g.views[s]:
            if v.eid == first_eid and v.i == first_i:
                start_pose = list(v.pose)
        d = unified_distance(start_pose, view.pose)
        out.append(ReachCand(jsonl_idx=-1, scene_id=scene, path=path, view=(view.eid, view.i), start_pose=start_pose,
                             goal_pose=list(view.pose), d_start_end=d, band=band_of(d), depth=dist[e],
                             dedup=hashlib.sha1(f"{scene}|{s}|{e}".encode()).hexdigest()[:16], goal_image=view.image))
    return out


def sample_reach_random(episodes: List[Episode], n: int, rng: random.Random, min_sep: float, max_turns: int) -> List[ReachCand]:
    """Baseline: a random trajectory and two random turns i < j of it (prefix = turns i..j-1, goal =
    the view at turn j). Only validity: executed prefix, frames present, goal not the start view."""
    out: List[ReachCand] = []
    seen = set()
    for _ in range(n * 8):
        if len(out) >= n:
            break
        e = rng.choice(episodes)
        ok = 0
        while ok < len(e.turns) and e.turns[ok].ok and e.turns[ok].actions and e.turns[ok].pose_after is not None:
            ok += 1
        usable = [j for j in range(0, min(ok + 1, len(e.turns)))
                  if e.turns[j].image_current and e.turns[j].sections.get("perception", "").strip()]
        if len(usable) < 2:
            continue
        i = rng.choice(usable[:-1])
        js = [j for j in usable if i < j <= min(ok, i + max_turns)
              and unified_distance(e.turns[i].pose_before, e.turns[j].pose_before) >= min_sep
              and not within_threshold(e.turns[i].pose_before, e.turns[j].pose_before)]
        if not js:
            continue
        j = rng.choice(js)
        if (e.episode_id, i, j) in seen:
            continue
        seen.add((e.episode_id, i, j))
        d = unified_distance(e.turns[i].pose_before, e.turns[j].pose_before)
        out.append(ReachCand(jsonl_idx=e.jsonl_idx, scene_id=e.scene_id, path=[(e.episode_id, k) for k in range(i, j)],
                             view=(e.episode_id, j), start_pose=list(e.turns[i].pose_before), goal_pose=list(e.turns[j].pose_before),
                             d_start_end=d, band=band_of(d), depth=j - i,
                             dedup=hashlib.sha1(f"{e.episode_id}|{i}|{j}".encode()).hexdigest()[:16],
                             goal_image=e.turns[j].image_current))
    return out


def sample_reach_traj_all(episodes: List[Episode], caps: Dict[str, int], rng: random.Random, min_sep: float,
                          max_turns: int) -> List[ReachCand]:
    """Band-matched single-trajectory control (``--traj-quota``): EVERY valid (i < j) pair of every trajectory (same validity
    rules as sample_reach_random), then a uniform random subset of at most ``caps[band]`` per band. Uniform draws of i, j
    almost never give long pairs (~0.3%), so the band quotas could not be filled from them."""
    by_band: Dict[str, List[tuple]] = {b: [] for b in BAND_NAMES}
    for e in episodes:
        ok = 0
        while ok < len(e.turns) and e.turns[ok].ok and e.turns[ok].actions and e.turns[ok].pose_after is not None:
            ok += 1
        usable = [j for j in range(0, min(ok + 1, len(e.turns)))
                  if e.turns[j].image_current and e.turns[j].sections.get("perception", "").strip()]
        for i in usable[:-1]:
            for j in usable:
                if not (i < j <= min(ok, i + max_turns)):
                    continue
                d = unified_distance(e.turns[i].pose_before, e.turns[j].pose_before)
                if d < min_sep or within_threshold(e.turns[i].pose_before, e.turns[j].pose_before):
                    continue
                by_band[band_of(d)].append((e, i, j, d))
    out: List[ReachCand] = []
    for b, items in by_band.items():
        rng.shuffle(items)
        print(f"traj-quota: {len(items)} valid {b} pairs, keeping {min(len(items), caps.get(b, 0))}")
        for e, i, j, d in items[:caps.get(b, 0)]:
            out.append(ReachCand(jsonl_idx=e.jsonl_idx, scene_id=e.scene_id, path=[(e.episode_id, k) for k in range(i, j)],
                                 view=(e.episode_id, j), start_pose=list(e.turns[i].pose_before), goal_pose=list(e.turns[j].pose_before),
                                 d_start_end=d, band=band_of(d), depth=j - i,
                                 dedup=hashlib.sha1(f"{e.episode_id}|{i}|{j}".encode()).hexdigest()[:16],
                                 goal_image=e.turns[j].image_current))
    return out


def select_balanced(cands: List[ReachCand], k: int, quotas: Dict[str, float], per_prompt: int, rng: random.Random,
                    balance_turns: bool = False, dir_target: Optional[Dict[str, Dict[str, float]]] = None) -> Tuple[List[ReachCand], dict]:
    """Graph arm: rounds over the scenes; each round every scene contributes one candidate, chosen
    for the globally least-filled band (relative to its target); at most ``per_prompt`` per prompt.
    ``balance_turns``: within that band, take the candidate that keeps the running turn_left / turn_right
    counts of the chosen prefixes closest to equal (the RL pools turn right ~6x more often than left).
    ``dir_target`` ({"yaw": {cls: frac}, "trans": {cls: frac}}): within that band, take the candidate whose goal direction
    (yaw class, dominant translation) is furthest below its target share -- the task distribution of the train split, which
    the RL pools' right-turning goals do not follow (turn balance breaks ties)."""
    want = {b: int(round(k * quotas.get(b, 0.0))) for b in BAND_NAMES}
    while sum(want.values()) < k:
        want[max(want, key=want.get)] += 1
    while sum(want.values()) > k:
        want[max(want, key=want.get)] -= 1
    by_scene: Dict[str, List[ReachCand]] = defaultdict(list)
    for c in cands:
        by_scene[c.scene_id].append(c)
    for v in by_scene.values():
        rng.shuffle(v)
    taken, per, seen, chosen = Counter(), Counter(), set(), []
    turn_lr = [0, 0]
    dir_n = {"yaw": Counter(), "trans": Counter()}
    scenes = sorted(by_scene)
    progress = True
    while len(chosen) < k and progress:
        progress = False
        rng.shuffle(scenes)
        for sc in scenes:
            if len(chosen) >= k:
                break
            pool = [c for c in by_scene[sc] if c.dedup not in seen and per[c.jsonl_idx] < per_prompt]
            if not pool:
                continue
            order = sorted(BAND_NAMES, key=lambda b: (taken[b] - want[b]) / max(1, want[b]))   # largest deficit first
            pick = next((c for b in order for c in pool if c.band == b and taken[b] < want[b]), None) or pool[0]
            same = [c for c in pool if c.band == pick.band]
            tb = (lambda c: abs(turn_lr[0] + c.n_left - turn_lr[1] - c.n_right)) if balance_turns else (lambda c: 0)
            if dir_target:
                n = len(chosen) + 1
                def deficit(c):
                    return sum(dir_target[ax].get(v, 0.0) * n - dir_n[ax][v] for ax, v in (("yaw", c.dir_cls[0]), ("trans", c.dir_cls[1])))
                pick = max(same, key=lambda c: (round(deficit(c), 6), -tb(c)))
            elif balance_turns:
                pick = min(same, key=tb)
            turn_lr[0] += pick.n_left; turn_lr[1] += pick.n_right
            dir_n["yaw"][pick.dir_cls[0]] += 1; dir_n["trans"][pick.dir_cls[1]] += 1
            chosen.append(pick); taken[pick.band] += 1; per[pick.jsonl_idx] += 1; seen.add(pick.dedup)
            by_scene[sc].remove(pick)
            progress = True
    per_scene = Counter(c.scene_id for c in chosen)
    return chosen, {"targets": want, "filled": dict(Counter(c.band for c in chosen)),
                    "supply_by_band": dict(Counter(c.band for c in cands)), "scenes": len(by_scene),
                    "turn_left_right_chosen": turn_lr, "dir_chosen": {ax: dict(v) for ax, v in dir_n.items()},
                    "dir_supply": {"yaw": dict(Counter(c.dir_cls[0] for c in cands)), "trans": dict(Counter(c.dir_cls[1] for c in cands))}, "turn_left_right_supply": [sum(c.n_left for c in cands), sum(c.n_right for c in cands)],
                    "per_scene_min_max_mean": [min(per_scene.values()), max(per_scene.values()),
                                               round(statistics.mean(per_scene.values()), 2)] if per_scene else None}


def _select_quota(items: list, k: int, quotas: Dict[str, float], band_of_item, prompt_of_item, per_prompt: int,
                  rng: random.Random) -> Tuple[list, dict]:
    """K items with per-band targets (backfilled from the nearest band), at most per_prompt per prompt."""
    want = {b: int(round(k * quotas.get(b, 0.0))) for b in BAND_NAMES}
    while sum(want.values()) < k:
        want[max(want, key=want.get)] += 1
    while sum(want.values()) > k:
        want[max(want, key=want.get)] -= 1
    order = list(items)
    rng.shuffle(order)
    taken, per, chosen, used = Counter(), Counter(), [], set()
    for it in order:
        b, pr = band_of_item(it), prompt_of_item(it)
        if taken[b] >= want[b] or per[pr] >= per_prompt:
            continue
        chosen.append(it); taken[b] += 1; per[pr] += 1; used.add(id(it))
    filled = dict(taken)
    rank = {b: i for i, b in enumerate(BAND_NAMES)}
    for b_short in sorted((b for b in BAND_NAMES if want[b] > taken[b]), key=lambda b: rank[b]):
        need = want[b_short] - taken[b_short]
        for b_from in sorted((x for x in BAND_NAMES if x != b_short), key=lambda x: (abs(rank[x] - rank[b_short]), rank[x])):
            for it in order:
                if need <= 0:
                    break
                if id(it) in used or band_of_item(it) != b_from or per[prompt_of_item(it)] >= per_prompt:
                    continue
                chosen.append(it); taken[band_of_item(it)] += 1; per[prompt_of_item(it)] += 1; used.add(id(it)); need -= 1
            if need <= 0:
                break
    return chosen, {"targets": want, "filled_in_band": filled, "supply_by_band": dict(Counter(band_of_item(it) for it in items))}


# ---------------------------------------------------------------------- reasoning rewrite (Qwen via SGLang)
REWRITE_SYSTEM = (
    "You edit the inner monologue of a camera-navigation agent. The agent controls a camera in a 3D room, "
    "sees its CURRENT VIEW each turn, and must reach a TARGET VIEW. A reasoning sentence was written for a "
    "different target and must be rewritten for the new target described below, keeping the SAME action. "
    "Rules: first person, present tense, one or two sentences, no numbers or coordinates, do not name objects "
    "that are not in the descriptions, do not mention 'previous target' or that anything was rewritten. "
    "Output only the new reasoning text."
)
REWRITE_USER = (
    "NEW TARGET VIEW (description): {goal}\n"
    "CURRENT VIEW (description): {current}\n"
    "This is turn {k} of the route; the agent has {remaining} more move turn(s) before it will stand at the target.\n"
    "ACTION taken this turn: {action}\n"
    "OLD REASONING (written for another target): {old}\n\n"
    "Rewrite the reasoning so it explains, from the current view, why this action brings the camera toward the new target."
)


def _chat(url: str, model: str, system: str, user: str, timeout: float = 120.0, max_tokens: int = 120) -> str:
    body = json.dumps({"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                       "temperature": 0.7, "top_p": 0.95, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"].strip()


def _clean_rewrite(text: str, old: str) -> str:
    text = (text or "").strip().strip('"').replace("\n", " ")
    text = re.sub(r"^(new reasoning|reasoning)\s*[:：]\s*", "", text, flags=re.IGNORECASE)
    if not (15 <= len(text) <= 500) or re.search(r"\d", text) or "<" in text:
        return old
    return text


def rewrite_reasonings(jobs: List[dict], url: str, model: str, workers: int = 64, cache: Optional[Path] = None) -> Dict[str, str]:
    """jobs: {"id", "goal", "current", "k", "remaining", "action", "old"} -> {id: new reasoning}.
    A reply that fails validation (or a failed request) keeps the old text."""
    done: Dict[str, str] = {}
    if cache and cache.is_file():
        for l in open(cache, encoding="utf-8"):
            d = json.loads(l)
            done[d["id"]] = d["text"]
    todo = [j for j in jobs if j["id"] not in done]
    print(f"rewrite: {len(todo)} reasoning turns to rewrite ({len(done)} cached)")
    if not todo:
        return done

    def one(j):
        try:
            t = _chat(url, model, REWRITE_SYSTEM, REWRITE_USER.format(**j))
            new = _clean_rewrite(t, j["old"])
            return j["id"], new, new != j["old"]
        except Exception:          # noqa: BLE001 -- keep the old text
            return j["id"], j["old"], False

    ok = 0
    fh = open(cache, "a", encoding="utf-8") if cache else open(os.devnull, "w")
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        for jid, text, good in ex.map(one, todo):
            done[jid] = text
            ok += good
            fh.write(json.dumps({"id": jid, "text": text}, ensure_ascii=False) + "\n")
    fh.close()
    print(f"rewrite: {ok}/{len(todo)} replies accepted")
    return done


# ---------------------------------------------------------------------- demos
def reach_demo(c: ReachCand, by_id: Dict[str, Episode], row: dict, rng: random.Random, banks: Dict[str, List[str]],
               rewritten: Dict[str, str], goal_text: str) -> Demo:
    turns: List[DemoTurn] = []
    incoming: Optional[List[str]] = None
    for k, (eid, i) in enumerate(c.path, start=1):
        t = by_id[eid].turns[i]
        per = t.sections.get("perception", "").strip() or "(see the current view)"
        reasoning = rewritten.get(f"{c.dedup}:{k}") or t.sections.get("reasoning", "").strip() or rng.choice(banks["explore"])
        turns.append(DemoTurn(pose=t.pose_before, image=t.image_current, incoming=incoming,
                              think=f"<perception>{per}</perception>\n<reasoning>{reasoning}</reasoning>\n",
                              answer=t.answer, actions=list(t.actions)))
        incoming = list(t.actions)
    v_eid, v_i = c.view
    vt = by_id[v_eid].turns[v_i]
    per = vt.sections.get("perception", "").strip() or "(see the current view)"
    turns.append(DemoTurn(pose=vt.pose_before, image=vt.image_current, incoming=incoming,
                          think=f"<perception>{per}</perception>\n<reasoning>{rng.choice(banks['here'])}</reasoning>\n",
                          answer=fmt_submit(vt.pose_before), actions=[]))
    first_ep = by_id[c.path[0][0]]
    first = first_ep.turns[0]
    return Demo(
        demo_id=f"reach:{c.dedup}", jsonl_idx=c.jsonl_idx, scene_id=c.scene_id,
        target_image=vt.image_current, target_pose=list(vt.pose_before),
        topdown_image=first.image_topdown, topdown_pose=topdown_pose_of(row), turns=turns,
        meta={"T": len(c.path), "L": c.L, "s": 0, "d0": c.d0, "band": c.band, "regret": c.L - c.d0, "kind": "reach",
              "dist_at_submit": 0.0, "d_start_end": c.d_start_end, "depth": c.depth,
              "stitched_episodes": len({e for e, _ in c.path}), "cross_lattice_hops": c.cross_lattice_hops,
              "goal_from_sibling": len({e for e, _ in c.path} | {c.view[0]}) > 1,
              "source_episode": c.path[0][0], "start_is_init": pose_key(c.start_pose) == pose_key(first_ep.init_pose),
              "goal_text": goal_text[:200]},
    )


def _abs(path: str, root: Path) -> Path:
    p = Path(remap_path(path))
    return p if p.is_absolute() else root / p


def _render_goal_frames(cands: List[ReachCand], by_id: Dict[str, Episode], rows: List[dict], root: Path,
                        client_url_file: Optional[str], token: Optional[str]) -> None:
    jobs, seen = [], set()
    for c in cands:
        p = _abs(c.goal_image, root)
        if p.is_file() or p in seen:
            continue
        seen.add(p)
        eid, i = c.view
        ep = by_id[eid]
        K = np.asarray(rows[ep.jsonl_idx]["image_detail"]["init_view"]["c2w_intrinsics"])
        jobs.append((ep.scene_id, list(ep.turns[i].pose_before), K, p))
    print(f"render: {len(jobs)} goal frames for the informativeness filter")
    if jobs:
        r = GoalRenderer(root, root / "exps" / "rl" / "frames", client_url_file=client_url_file, token=token)
        asyncio.run(r.render_many(jobs, batch=16, concurrency=32))


def _quality(cands: List[ReachCand]) -> dict:
    """How efficient the prefixes are against the corpus planner, per band."""
    out = {}
    for b in BAND_NAMES + ("all",):
        cs = [c for c in cands if (b == "all" or c.band == b) and c.d0 >= 0]
        if not cs:
            out[b] = None
            continue
        det = [c.L / max(1, c.d0) for c in cs]
        out[b] = {"n": len(cs), "L_mean": round(statistics.mean(c.L for c in cs), 2), "d0_mean": round(statistics.mean(c.d0 for c in cs), 2),
                  "detour_ratio_mean": round(statistics.mean(det), 2), "detour_ratio_median": round(statistics.median(det), 2),
                  "regret_le_2": sum(1 for c in cs if c.L - c.d0 <= 2), "T_mean": round(statistics.mean(c.depth for c in cs), 2),
                  "stitched_2plus": sum(1 for c in cs if len({e for e, _ in c.path}) > 1),
                  "cross_lattice_hops_mean": round(statistics.mean(c.cross_lattice_hops for c in cs), 2)}
    return out


# ---------------------------------------------------------------------- failure-driven curation
def task_direction_distribution(rows: List[dict], prompts) -> Dict[str, Dict[str, float]]:
    """Share of each goal-direction class (yaw class, dominant translation) over the TRAIN tasks the pools cover
    (init view -> target view of the jsonl rows); the reach goals are matched to it by --dir-balance."""
    from view_agent.envs._common.geometry import c2w_extrinsic_to_se3
    yc, tc = Counter(), Counter()
    for i in prompts:
        d = rows[i]["image_detail"]
        a = [float(x) for x in c2w_extrinsic_to_se3(np.asarray(d["init_view"]["c2w_extrinsics"], dtype=np.float64), degrees=True)]
        b = [float(x) for x in c2w_extrinsic_to_se3(np.asarray(d["target_view"]["c2w_extrinsics"], dtype=np.float64), degrees=True)]
        y, t = direction_class(a, b)
        yc[y] += 1; tc[t] += 1
    n = max(1, sum(yc.values()))
    return {"yaw": {k: v / n for k, v in yc.items()}, "trans": {k: v / n for k, v in tc.items()}}


def recovery_demos(episodes: List[Episode], graphs: Dict[str, SceneGraph], rows: List[dict], k: int, per_prompt: int,
                   rng: random.Random, banks: Dict[str, List[str]], max_turns_total: int = 10,
                   radius: float = 0.0) -> Tuple[List[Demo], dict]:
    """States of FAILED episodes where the policy went wrong next -- it moved away from its target, or submitted while
    >= 2 step units away (the two dominant failure modes of our models) -- continued along the scene graph to a described
    node inside the ORIGINAL target's threshold, where the demo submits that node's pose. The episode's own turns before
    the state are history only (``train_from``); every continuation turn is an executed edge of some rollout.
    ``radius`` > 0 also accepts end nodes within that unified distance of the target (outside its threshold); those
    demos submit the target pose from there (near-miss style), the others submit their own pose."""
    cands = []
    stats = Counter()
    for e in episodes:
        if e.success or not e.turns:
            continue
        g = graphs.get(e.scene_id)
        if g is None:
            continue
        tgt = e.target_pose
        key = ("tnodes", e.jsonl_idx)
        if key not in g.__dict__.setdefault("_cache", {}):
            g._cache[key] = [n for n, vs in g.views.items() if vs and (within_threshold(g.rep[n], tgt)
                                                                       or (radius > 0 and unified_distance(g.rep[n], tgt) <= radius + 1e-6))]
        tnodes = g._cache[key]
        if not tnodes:
            stats["episodes_no_target_node"] += 1
            continue
        for j, t in enumerate(e.turns):
            if j >= 1 and not (e.turns[j - 1].ok and e.turns[j - 1].actions and e.turns[j - 1].pose_after is not None):
                break                                   # history must be executed turns
            if j == 0 or not t.image_current or t.pose_before is None:
                continue
            u = unified_distance(t.pose_before, tgt)
            if within_threshold(t.pose_before, tgt):
                break
            bad = None
            if t.submit is not None and u >= 2.0:
                bad = "submitted_far"
            elif t.ok and t.actions and t.pose_after is not None and unified_distance(t.pose_after, tgt) > u + 1e-6:
                bad = "moved_away"
            if not bad:
                continue
            s = g._exact.get(pose_key(t.pose_before))
            if s is None:
                continue
            turns, parent = g.bfs(s, max_turns=max_turns_total - j - 1)
            ends = [n for n in tnodes if n in turns and turns[n] >= 1]
            if not ends:
                stats["state_no_path"] += 1
                continue
            end = min(ends, key=lambda n: (turns[n], rng.random()))
            cands.append((e, j, g.path(parent, end), end, bad, u))
            stats[f"cand_{bad}"] += 1
    rng.shuffle(cands)
    chosen, per, seen = [], Counter(), set()
    for c in cands:
        e, j, path, end, bad, u = c
        kk = (e.jsonl_idx, pose_key(e.turns[j].pose_before))
        if per[e.jsonl_idx] >= per_prompt or kk in seen:
            continue
        seen.add(kk); per[e.jsonl_idx] += 1; chosen.append(c)
        if len(chosen) >= k:
            break
    by_id = {x.episode_id: x for x in episodes}
    demos = []
    for e, j, path, end, bad, u in chosen:
        turns: List[DemoTurn] = []
        incoming: Optional[List[str]] = None
        for t in e.turns[:j]:                                      # the failed episode's own history (not trained)
            turns.append(DemoTurn(pose=t.pose_before, image=t.image_current, incoming=incoming, think=t.think or "",
                                  answer=t.answer, actions=list(t.actions)))
            incoming = list(t.actions)
        first_view = e.turns[j]
        for n_, (eid, i) in enumerate(path):
            t = by_id[eid].turns[i]
            src = first_view if n_ == 0 else t                     # the state itself is the failed episode's own view
            per_txt = src.sections.get("perception", "").strip() or "(see the current view)"
            turns.append(DemoTurn(pose=src.pose_before, image=src.image_current, incoming=incoming,
                                  think=f"<perception>{per_txt}</perception>\n<reasoning>{rng.choice(banks['explore'])}</reasoning>\n",
                                  answer=t.answer, actions=list(t.actions)))
            incoming = list(t.actions)
        g = graphs[e.scene_id]
        last_e, last_i = path[-1]
        v = next((x for x in g.views[end] if x.eid == last_e and x.i == last_i + 1), None) or g.views[end][0]
        vt = by_id[v.eid].turns[v.i]
        per_txt = vt.sections.get("perception", "").strip() or "(see the current view)"
        inside = within_threshold(vt.pose_before, e.target_pose)
        turns.append(DemoTurn(pose=vt.pose_before, image=vt.image_current, incoming=incoming,
                              think=f"<perception>{per_txt}</perception>\n<reasoning>{rng.choice(banks['here' if inside else 'near'])}</reasoning>\n",
                              answer=fmt_submit(vt.pose_before if inside else e.target_pose), actions=[]))
        first = e.turns[0]
        demos.append(Demo(
            demo_id=f"recover:{e.episode_id}:{j}", jsonl_idx=e.jsonl_idx, scene_id=e.scene_id,
            target_image=first.image_target, target_pose=list(e.target_pose),
            topdown_image=first.image_topdown, topdown_pose=topdown_pose_of(rows[e.jsonl_idx]), turns=turns,
            meta={"T": j + len(path), "L": sum(len(by_id[x].turns[y].actions) for x, y in path), "s": 0, "d0": -1,
                  "band": band_of(unified_distance(e.init_pose, e.target_pose)), "regret": 0, "kind": "recover",
                  "dist_at_submit": unified_distance(vt.pose_before, e.target_pose), "train_from": j + 1,
                  "failure": bad, "dist_at_state": u, "continuation_turns": len(path), "ends_inside": inside, "source_episode": e.episode_id,
                  "goal_from_sibling": False, "stitched_episodes": len({x for x, _ in path})}))
    stats = dict(stats)
    stats.update({"candidates": len(cands), "chosen": len(demos), "prompts": len(per),
                  "bands": dict(Counter(d.meta["band"] for d in demos)), "failure": dict(Counter(d.meta["failure"] for d in demos)),
                  "ends_inside": sum(d.meta["ends_inside"] for d in demos),
                  "continuation_turns_hist": dict(sorted(Counter(d.meta["continuation_turns"] for d in demos).items())),
                  "state_turn_hist": dict(sorted(Counter(d.meta["train_from"] - 1 for d in demos).items()))})
    print(f"recovery: {dict(stats)}")
    return demos, dict(stats)


# ---------------------------------------------------------------------- build
def build(pools: List[Path], jsonl: Path, out: Path, k_reach: int, k_near: int, graph: bool, seed: int,
          name: Optional[str], quotas: Dict[str, float], per_prompt: int, min_sep: float, max_turns: int,
          max_dist: float, filter_goal: bool, rewrite_url: Optional[str], rewrite_model: str,
          client_url_file: Optional[str], render_token: Optional[str], workers: int = 64, start_mode: str = "any",
          k_succ: int = 0, balance_turns: bool = False, dir_balance: bool = False, k_recover: int = 0,
          recover_per_prompt: int = 2, over_draw: int = 12, recover_radius: float = 0.0, traj_quota: bool = False) -> dict:
    rng = random.Random(seed)
    root = Path(ROOT).resolve()
    rows = [json.loads(l) for l in open(jsonl, encoding="utf-8")]
    episodes: List[Episode] = []
    for p in pools:
        n0 = len(episodes)
        for e in read_pool(p):
            e.episode_id = f"{e.policy_version}:{e.episode_id}"     # ids are per run; make them unique across rounds
            episodes.append(e)
        print(f"{p}: {len(episodes) - n0} episodes")
    by_id = {e.episode_id: e for e in episodes}
    scenes = group_by_scene(episodes)
    banks = {kd: load_submit_templates(kd) for kd in ("here", "near", "explore")}
    system_prompt = system_prompt_of(episodes[-1])                  # the last pool given = the newest round's prompt
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- reach candidates
    over = int(k_reach * (over_draw if (graph or traj_quota) else 2))     # exact joins make medium/long pairs rare (~2% long): draw wide, the band quotas pick
    graph_stats = Counter()
    graphs: Dict[str, SceneGraph] = {}
    if graph:
        per_scene_draw = over // max(1, len(scenes)) + 4
        reach_cands: List[ReachCand] = []
        for sc in sorted(scenes):
            g = scene_graph(scenes[sc])
            graphs[sc] = g
            graph_stats["nodes"] += len(g.rep); graph_stats["described_nodes"] += sum(1 for v in g.views.values() if v)
            graph_stats["edges"] += sum(len(v) for v in g.edges.values()); graph_stats["junction_nodes_multi_prompt"] += g.junction_nodes
            cs = sample_reach_graph(sc, scenes[sc], g, per_scene_draw, rng, min_sep, max_turns, start_mode)
            for c in cs:
                c.jsonl_idx = by_id[c.path[0][0]].jsonl_idx
            reach_cands.extend(cs)
    elif traj_quota:
        reach_cands = sample_reach_traj_all(episodes, {b: int(over * q) + 1 for b, q in quotas.items()}, rng, min_sep, max_turns)
    else:
        reach_cands = sample_reach_random(episodes, over, rng, min_sep, max_turns)
    for c in reach_cands:
        _fill(c, by_id)
    print(f"reach: {len(reach_cands)} candidates, supply by band {dict(Counter(c.band for c in reach_cands))}")
    supply_quality = _quality(reach_cands)
    dropped_uninformative = 0
    if graph or traj_quota:           # traj_quota: the no-graph arm selected exactly like the graph arm (band-matched control)
        if filter_goal:
            _render_goal_frames(reach_cands, by_id, rows, root, client_url_file, render_token)
            keep = []
            for c in reach_cands:
                p = _abs(c.goal_image, root)
                if p.is_file() and goal_view_ok(str(p)):
                    keep.append(c)
                else:
                    dropped_uninformative += 1
            reach_cands = keep
        dir_target = task_direction_distribution(rows, {e.jsonl_idx for e in episodes}) if dir_balance else None
        chosen_reach, sel_reach = select_balanced(reach_cands, k_reach, quotas, per_prompt, rng, balance_turns, dir_target)
        if dir_target:
            sel_reach["dir_target"] = dir_target
    else:
        rng.shuffle(reach_cands)                     # plain random draw, dedup only
        seen = set(); chosen_reach = []
        for c in reach_cands:
            if c.dedup in seen:
                continue
            seen.add(c.dedup); chosen_reach.append(c)
            if len(chosen_reach) >= k_reach:
                break
        per_scene = Counter(c.scene_id for c in chosen_reach)
        sel_reach = {"supply_by_band": dict(Counter(c.band for c in reach_cands)), "filled": dict(Counter(c.band for c in chosen_reach)),
                     "scenes": len(per_scene), "per_scene_min_max_mean": [min(per_scene.values()), max(per_scene.values()),
                                                                          round(statistics.mean(per_scene.values()), 2)] if per_scene else None}

    # ---------------- reasoning rewrite for the relabelled prefix turns
    goal_texts = {c.dedup: by_id[c.view[0]].turns[c.view[1]].sections.get("perception", "").strip() for c in chosen_reach}
    jobs = []
    for c in chosen_reach:
        n = len(c.path)
        for k, (eid, i) in enumerate(c.path, start=1):
            t = by_id[eid].turns[i]
            jobs.append({"id": f"{c.dedup}:{k}", "goal": goal_texts[c.dedup] or "(see the target view)",
                         "current": t.sections.get("perception", "").strip() or "(see the current view)",
                         "k": k, "remaining": n - k, "action": " | ".join(t.actions),
                         "old": t.sections.get("reasoning", "").strip() or "(none)"})
    # the rewrite jobs are kept beside the dataset so the rewrite can run later (rewrite_apply.py) when a
    # server is available -- e.g. a dataset built while the GPUs are busy training
    (out / "rewrite_jobs.jsonl").write_text("".join(json.dumps(j, ensure_ascii=False) + "\n" for j in jobs), encoding="utf-8")
    rewritten = rewrite_reasonings(jobs, rewrite_url, rewrite_model, workers=workers, cache=out / "rewrites.jsonl") if rewrite_url else {}
    demos_reach = [reach_demo(c, by_id, rows[c.jsonl_idx], rng, banks, rewritten, goal_texts[c.dedup]) for c in chosen_reach]

    # ---------------- near-miss on the original targets
    demos_near: List[Demo] = []
    groups = group_by_prompt(episodes)
    near_cands = 0
    near_sel: dict = {}
    if k_near <= 0:
        pass
    elif graph:
        gc = []
        for idx, group in groups.items():
            gb = {e.episode_id: e for e in group}
            for c in graph_candidates(group, max_dist, per_prompt):
                if c["kind"] == "near" and c["path"]:
                    gc.append((idx, gb, c))
        near_cands = len(gc)
        # dedup on (prompt, path), then the same band targets as the reach demos, at most per_prompt per prompt
        uniq, seen = [], set()
        for idx, gb, c in gc:
            key = f"{idx}|{c['path']}"
            if key not in seen:
                seen.add(key); uniq.append((idx, gb, c))
        def _nb(it):
            idx, gb, c = it
            e0 = next(iter(gb.values()))
            return band_of(unified_distance(e0.init_pose, e0.target_pose))
        chosen_near, near_sel = _select_quota(uniq, k_near, quotas, _nb, lambda it: it[0], per_prompt, rng)
        for idx, gb, c in chosen_near:
            demos_near.append(make_graph_demo(gb, rows[idx], c, rng, banks, idx, next(iter(gb.values())).scene_id))
    else:
        cs = []
        for e in episodes:
            c = cut_point(e, max_dist)
            if c and c[1] == "near" and c[0] >= 1:
                cs.append((e, *c))
        near_cands = len(cs)
        rng.shuffle(cs)
        seen = set()
        for e, T, kind, d in cs:
            key = hashlib.sha1(f"{e.jsonl_idx}|{'|'.join(a for t in e.turns[:T] for a in t.actions)}".encode()).hexdigest()[:16]
            if key in seen:
                continue
            seen.add(key)
            demos_near.append(make_demo(e, T, kind, rows[e.jsonl_idx], rng, banks))
            if len(demos_near) >= k_near:
                break

    # ---------------- real successes of the RL rounds, verbatim (own target, own reasoning, submit turn included)
    demos_succ: List[Demo] = []
    if k_succ > 0:
        cs = [e for e in episodes if e.success and e.submitted and e.turns and e.turns[-1].submit is not None
              and all(t.ok and t.actions for t in e.turns[:-1]) and all(t.image_current for t in e.turns)]
        rng.shuffle(cs)
        seen, per = set(), Counter()
        for e in cs:
            key = hashlib.sha1(f"{e.jsonl_idx}|{'|'.join(a for t in e.turns[:-1] for a in t.actions)}".encode()).hexdigest()[:16]
            if key in seen or per[e.jsonl_idx] >= per_prompt:
                continue
            seen.add(key); per[e.jsonl_idx] += 1
            d = episode_as_demo(e, rows[e.jsonl_idx])
            d.demo_id = f"succ:{e.episode_id}"
            d.meta = {"T": len(e.turns) - 1, "L": sum(len(t.actions) for t in e.turns[:-1]), "s": 0, "d0": -1,
                      "band": band_of(unified_distance(e.init_pose, e.target_pose)), "regret": 0, "kind": "success",
                      "dist_at_submit": unified_distance(e.turns[-1].pose_before, e.target_pose), "goal_from_sibling": False,
                      "source_episode": e.episode_id, "policy_version": e.policy_version}
            demos_succ.append(d)
            if len(demos_succ) >= k_succ:
                break
        print(f"success demos: {len(cs)} candidates, {len(demos_succ)} chosen")

    # ---------------- recovery: failed on-policy states + a graph continuation to the original target
    demos_rec: List[Demo] = []
    rec_stats: dict = {}
    if k_recover > 0 and graph:
        demos_rec, rec_stats = recovery_demos(episodes, graphs, rows, k_recover, recover_per_prompt, rng, banks, radius=recover_radius)

    # ---------------- write
    demos = demos_reach + demos_near + demos_succ + demos_rec
    rng.shuffle(demos)
    # a recovery demo's first turns are the failed episode's own history: context only, never a target
    sft_rows = [r for d in demos for r in rows_of(d, system_prompt) if r["meta"]["turn"] >= d.meta.get("train_from", 1)]
    name = name or f"her_nemi_{'graph' if graph else 'nograph'}"
    records = [{"messages": r["messages"], "images": [os.path.relpath(_abs(p, root), root) for p in r["images"]]} for r in sft_rows]
    (out / f"{name}.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    (out / "dataset_info.json").write_text(json.dumps({name: {
        "file_name": f"{name}.json", "formatting": "sharegpt",
        "columns": {"messages": "messages", "images": "images"},
        "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user",
                 "assistant_tag": "assistant", "system_tag": "system"},
    }}, indent=2), encoding="utf-8")
    (out / "sft.json").write_text(json.dumps(sft_rows, ensure_ascii=False), encoding="utf-8")
    imgs = sorted({im for r in records for im in r["images"]})
    (out / "images.txt").write_text("\n".join(imgs) + "\n", encoding="utf-8")
    (out / "demos.json").write_text(json.dumps([{"demo_id": d.demo_id, "jsonl_idx": d.jsonl_idx, "scene_id": d.scene_id,
                                                  "target_pose": d.target_pose, "turns": len(d.turns), **d.meta} for d in demos],
                                                ensure_ascii=False, indent=1), encoding="utf-8")
    metas_r = [d.meta for d in demos_reach]
    metas_n = [d.meta for d in demos_near]
    per_scene_n = Counter(d.scene_id for d in demos_near)
    stats = {
        "name": name, "graph": graph, "pools": [str(p) for p in pools], "episodes_total": len(episodes),
        "prompts_total": len(groups), "scenes_total": len(scenes), "graph_stats": dict(graph_stats),
        "reach": {"k": k_reach, "candidates": len(reach_cands) + dropped_uninformative, "dropped_uninformative_goal": dropped_uninformative,
                  "chosen": len(demos_reach), "selection": sel_reach,
                  "supply_quality_by_band": supply_quality, "chosen_quality_by_band": _quality(chosen_reach),
                  "bands": dict(Counter(m["band"] for m in metas_r)),
                  "T_hist": dict(sorted(Counter(m["T"] for m in metas_r).items())),
                  "stitched_from_2plus_episodes": sum(m["stitched_episodes"] > 1 for m in metas_r),
                  "cross_lattice_hops_hist": dict(sorted(Counter(m["cross_lattice_hops"] for m in metas_r).items())),
                  "start_is_init": sum(m["start_is_init"] for m in metas_r),
                  "rewritten_turns": sum(1 for j in jobs if rewritten.get(j["id"], j["old"]) != j["old"]), "prefix_turns": len(jobs)},
        "near": {"k": k_near, "candidates": near_cands, "chosen": len(demos_near), "selection": near_sel,
                 "bands": dict(Counter(m["band"] for m in metas_n)),
                 "T_hist": dict(sorted(Counter(m["T"] for m in metas_n).items())),
                 "s_hist": dict(sorted(Counter(m["s"] for m in metas_n).items())),
                 "dist_at_submit_mean": statistics.mean(m["dist_at_submit"] for m in metas_n) if metas_n else None,
                 "stitched_from_2plus_episodes": sum(m.get("stitched_episodes", 1) > 1 for m in metas_n),
                 "scenes": len(per_scene_n)},
        "recovery": rec_stats,
        "success": {"k": k_succ, "chosen": len(demos_succ), "bands": dict(Counter(d.meta["band"] for d in demos_succ)),
                    "T_hist": dict(sorted(Counter(d.meta["T"] for d in demos_succ).items())),
                    "by_round": dict(Counter(d.meta["policy_version"] for d in demos_succ))},
        "demos": len(demos), "rows": len(sft_rows), "distinct_images": len(imgs),
        "settings": {"seed": seed, "quotas": quotas, "per_prompt": per_prompt, "min_sep": min_sep, "max_turns": max_turns,
                     "max_dist": max_dist, "filter_goal": filter_goal, "rewrite": bool(rewrite_url), "start": start_mode, "media_dir": str(root),
                     "balance_turns": balance_turns, "dir_balance": dir_balance, "k_recover": k_recover, "over": over_draw,
                     "traj_quota": traj_quota},
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", required=True)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--k-reach", type=int, default=1024)
    ap.add_argument("--k-near", type=int, default=512)
    ap.add_argument("--k-succ", type=int, default=0, help="also add this many real successful RL episodes verbatim (own target)")
    ap.add_argument("--no-graph", action="store_true", help="baseline: random trajectory, random turns i<j; near-miss cut of one trajectory")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bands", default="34,33,33", help="short,medium,long targets for the reach demos (graph arm)")
    ap.add_argument("--per-prompt", type=int, default=1)
    ap.add_argument("--min-sep", type=float, default=1.0, help="min unified distance start->goal (step units)")
    ap.add_argument("--max-turns", type=int, default=8, help="max prefix turns of a reach demo")
    ap.add_argument("--max-dist", type=float, default=2.0, help="near-miss radius (step units)")
    ap.add_argument("--filter-goal", action="store_true", help="graph arm: render candidate goal frames and drop uninformative ones")
    ap.add_argument("--start", choices=["any", "init"], default="any", help="graph arm: START = any described node, or only a prompt's initial pose")
    ap.add_argument("--balance-turns", action="store_true", help="graph arm: pick reach prefixes that keep turn_left/turn_right balanced")
    ap.add_argument("--dir-balance", action="store_true", help="graph arm: match the reach goals' direction mix (yaw / translation class) to the train tasks")
    ap.add_argument("--k-recover", type=int, default=0, help="graph arm: recovery demos from failed on-policy states (history kept, graph continuation)")
    ap.add_argument("--recover-per-prompt", type=int, default=2)
    ap.add_argument("--recover-radius", type=float, default=0.0, help="recovery ends may also lie within this unified distance of the target (then submit the target pose)")
    ap.add_argument("--over", type=int, default=12, help="graph arm: reach candidate draws per requested demo (raise for more long pairs)")
    ap.add_argument("--traj-quota", action="store_true", help="with --no-graph: enumerate all single-trajectory pairs, keep up to --over x quota per band, and "
                    "select them with the graph arm's goal filter, band quotas and per-prompt cap (band-matched control)")
    ap.add_argument("--rewrite-url", default=None, help="OpenAI-compatible base url of the rewriting model (SGLang), e.g. http://127.0.0.1:8311/v1")
    ap.add_argument("--rewrite-model", default="base")
    ap.add_argument("--rewrite-workers", type=int, default=64)
    ap.add_argument("--root", default=".")
    ap.add_argument("--path-remap", default="")
    ap.add_argument("--client-url-file", default=None)
    ap.add_argument("--render-token", default=None)
    args = ap.parse_args()
    global ROOT
    ROOT = args.root
    set_path_remap(args.path_remap)
    w = [float(x) for x in args.bands.split(",")]
    quotas = {b: x / sum(w) for b, x in zip(BAND_NAMES, w)}
    stats = build([Path(p) for p in args.pools], Path(args.jsonl), Path(args.out), args.k_reach, args.k_near,
                  not args.no_graph, args.seed, args.name, quotas, args.per_prompt, args.min_sep, args.max_turns,
                  args.max_dist, args.filter_goal, args.rewrite_url, args.rewrite_model, args.client_url_file,
                  args.render_token, workers=args.rewrite_workers, start_mode=args.start, k_succ=args.k_succ,
                  balance_turns=args.balance_turns, dir_balance=args.dir_balance, k_recover=args.k_recover,
                  recover_per_prompt=args.recover_per_prompt, over_draw=args.over, recover_radius=args.recover_radius,
                  traj_quota=args.traj_quota)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
