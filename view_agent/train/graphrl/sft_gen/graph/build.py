"""Hindsight demonstration builders: the one module the two experiment arms differ in.

    python -m view_agent.train.graphrl.sft_gen.graph.build --pool exps/pools/d0_scannet.jsonl \
        --jsonl data/viewagent15k_scannet/interactive_view_planning_train.jsonl \
        --method graph --k 1024 --out exps/sft/d0_graph_k1024

Both arms turn a rollout PREFIX into a demonstration for a hindsight goal ``g``: the first
``T`` executed navigation turns are kept verbatim (think, answer, frames), then one more
turn submits ``pose(g)`` from the pose the prefix ended at, ``s_T``. What differs:

* ``random_her`` (No-graph HER-final, the paper's baseline): K episodes drawn uniformly;
  each keeps its trajectory up to the last executed navigation turn and labels the view
  it reached as the goal (submitted from there). Only basic validity (no error turn in
  the prefix, the reached view was shown): no planner, no distance cap, no band quota,
  no per-prompt cap.
* ``baseline`` (constrained HER, a control): own-trajectory goals under the graph arm's
  validity rules and quotas, drawn uniformly.
* ``graph`` (Graph + oracle): ``g`` comes from every rendered view any SIBLING rollout of
  the prompt reached (the union view graph); candidates are ranked by the oracle's
  navigation regret ``R = L + d*(s_T, g) - d*(s_0, g)`` and the K lowest are kept.

Shared rules (so the comparison is about candidates and selection only): the prefix has
no error turn; ``g`` is a rendered pose; the submit distance ``d*(s_T, g) <= s_max``; ``g``
lies within ``R`` planner steps of some pose the prefix stood at; at most ``per_prompt``
demos per prompt; K split across difficulty bands by the same quotas; duplicates by
(prompt, g, s_T, action sequence) dropped; the submit turn keeps the original think only
when that turn already was a submit.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import json
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from view_agent.train.graphrl.sft_gen._common.view_graph import ViewGraph, build_graph
import os
import re
from functools import lru_cache

import numpy as np
from PIL import Image

from view_agent.envs._common.data_processing.view_pairs import informativeness, view_distance

from view_agent.train.graphrl.sft_gen._common.nav import PoseKey, nav_distance, pose_key, to_c2w, unified_distance, within_threshold
from view_agent.train.graphrl.sft_gen._common.pool import Episode, Turn, group_by_prompt, group_by_scene, read_pool, remap_path, sections_of, set_path_remap
from view_agent.train.graphrl.sft_gen._common.encode import Demo, DemoTurn, demo_turn_of, fmt_submit, rows_of, system_prompt_of, topdown_pose_of

# The evaluation's difficulty bands on the unified view distance (report 26-09-20).
BANDS: Tuple[Tuple[str, float, float], ...] = (("short", 0.0, 3.5), ("medium", 3.5, 6.0), ("long", 6.0, 1e9))
BAND_NAMES: Tuple[str, ...] = tuple(b[0] for b in BANDS)


def band_of(d: float) -> str:
    for name, lo, hi in BANDS:
        if lo <= d < hi:
            return name
    return BANDS[-1][0]


@dataclass
class Candidate:
    jsonl_idx: int
    episode_id: str
    T: int                       # prefix length in turns (>= 1)
    goal: PoseKey
    goal_pose: List[float]
    goal_image: str
    goal_from_sibling: bool
    L: int                       # atomic actions in the prefix
    s: int                       # d*(s_T, g)
    d0: int                      # d*(s_0, g)
    band: str                    # on unified_distance(s_0, g)
    regret: int                  # L + s - d0   (d0, s from the corpus greedy planner: d_greedy)
    dedup: str
    goal_text: str = ""          # perception/current text of the goal view, reused as the new perception/goal
    visited_goal: bool = False   # some executed pose of the prefix already lay within the success threshold of g
    goal_seen_in_prefix: bool = False   # the goal view is a frame of this very prefix (an own earlier view, gap > 1)
    unified_s: float = -1.0      # continuous view distance from the prefix end to the goal (units of one step)

    def key(self) -> Tuple[int, str, int]:
        return (self.jsonl_idx, self.episode_id, self.T)


# ---------------------------------------------------------------------- goal descriptions
# A perception/current sentence written while standing at the goal view describes exactly
# the image the demonstration will show as its target. It is reused as the demonstration's
# perception/goal (both arms) when it is a plain description: nothing about the old target,
# the history, or a plan. Anything else is left out and the candidate is dropped.
_NOT_A_DESCRIPTION = re.compile(
    r"\b(target|goal|previous|earlier|history|before|last turn|move|moving|turn(?:ing)?|forward|backward|"
    r"left|right|submit|should|need|plan|next|toward|towards|reach|navigate|approach|step)\b", re.IGNORECASE)


def clean_description(text: str) -> bool:
    text = (text or "").strip()
    return 20 <= len(text) <= 600 and not _NOT_A_DESCRIPTION.search(text)


def goal_texts(eps: List[Episode]) -> Dict[PoseKey, List[Tuple[str, int, str]]]:
    """pose key -> [(episode_id, turn, clean perception/current text)] over every turn that
    stood at that pose (its current view IS the frame a demonstration would show as target)."""
    out: Dict[PoseKey, List[Tuple[str, int, str]]] = {}
    for ep in eps:
        for t in ep.turns:
            cur = t.sections.get("perception", "")
            if clean_description(cur):
                out.setdefault(pose_key(t.pose_before), []).append((ep.episode_id, t.turn, cur.strip()))
    return out


def pick_goal_text(texts: Dict[PoseKey, List[Tuple[str, int, str]]], gk: PoseKey, prefer_episode: str = "",
                   prefer_turn: int = -1) -> str:
    cands = texts.get(gk, [])
    for eid, turn, txt in cands:
        if eid == prefer_episode and turn == prefer_turn:
            return txt
    for eid, turn, txt in cands:
        if eid == prefer_episode:
            return txt
    return cands[0][2] if cands else ""


@lru_cache(maxsize=None)
def goal_view_ok(image_path: str, min_edge: float = 0.02, min_std: float = 10.0) -> bool:
    """The corpus generator's informativeness check (edge density, grey std): a blank wall
    or floor makes an unrecognisable goal."""
    img = np.asarray(Image.open(remap_path(image_path)).convert("RGB"))
    edge, std = informativeness(img)
    return edge >= min_edge and std >= min_std


def to_llamafactory(rows: List[dict], root: Path) -> List[dict]:
    """sharegpt records for LLaMA-Factory; image paths relative to ``root`` (its media_dir)."""
    out = []
    for r in rows:
        images = [os.path.relpath(remap_path(p), root) for p in r["images"]]
        out.append({"messages": r["messages"], "images": images})
    return out


# ---------------------------------------------------------------------- candidates
def _prefix_ok(ep: Episode, T: int) -> bool:
    """Turns 1..T executed navigation and turn T+1 exists (its frame is the view at s_T)."""
    if T < 1 or T + 1 > len(ep.turns):
        return False
    return all(t.ok and t.actions for t in ep.turns[:T])


def _rendered_goals(g: ViewGraph) -> Dict[PoseKey, Tuple[List[float], str, set]]:
    """rendered node -> (pose, one frame path, episode ids that rendered it)."""
    out = {}
    for k, n in g.nodes.items():
        if n.rendered:
            out[k] = (n.pose, n.frames[0][2], {f[0] for f in n.frames})
    return out


def _goal_arrays(goals: Dict[PoseKey, Tuple[List[float], str, set]]):
    """Goal keys with their positions (N,3) and rotations (N,3,3) for vectorised distances."""
    keys = list(goals)
    c2w = np.stack([to_c2w(goals[k][0]) for k in keys]) if keys else np.zeros((0, 4, 4))
    return keys, c2w[:, :3, 3], c2w[:, :3, :3]


def _unified_to_all(c2w: np.ndarray, P: np.ndarray, R: np.ndarray, step_t: float = 1.0, step_r: float = 30.0) -> np.ndarray:
    """Unified view distance from one pose to every goal (same formula as view_pairs.view_distance)."""
    dpos = np.linalg.norm(P - c2w[:3, 3], axis=1)
    cos = (np.einsum("nij,ij->n", R, c2w[:3, :3]) - 1.0) / 2.0
    drot = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    return np.hypot(dpos / step_t, drot / step_r)


def enumerate_candidates(eps: List[Episode], method: str, s_max: int, radius: int,
                         goal_cap: Optional[int] = None, seed: int = 0) -> List[Candidate]:
    """``eps`` are the rollouts of one prompt or of one scene (see build_graph). With
    ``goal_cap`` at most that many goals are kept per (episode, prefix), drawn at random:
    a scene-level graph offers thousands of goals per prefix.

    Proximity (s_max, radius) is tested on the continuous view distance, vectorised over
    all goals. The planner's step counts (s, d0, regret) are NOT computed here -- one
    greedy plan costs ~30 ms -- but by ``annotate_plan`` on the selected candidates, which
    also drops the few whose planner distance exceeds s_max."""
    g = build_graph(eps)
    goals = _rendered_goals(g)
    texts = goal_texts(eps)
    rng = random.Random(seed)
    keys, P, R = _goal_arrays(goals)
    out: List[Candidate] = []
    for ep in eps:
        prefix_keys: List[PoseKey] = [pose_key(ep.init_pose)]
        prefix_c2w = [to_c2w(ep.init_pose)]
        L = 0
        near_prefix = np.zeros(len(keys), dtype=bool)          # goal within `radius` of some prefix pose
        if keys:
            near_prefix |= _unified_to_all(prefix_c2w[0], P, R) <= radius + 1e-6
        for T in range(1, len(ep.turns)):
            if not _prefix_ok(ep, T):
                break
            t = ep.turns[T - 1]
            L += len(t.actions)
            sT = t.pose_after
            prefix_keys.append(pose_key(sT))
            sT_c2w = to_c2w(sT)
            prefix_c2w.append(sT_c2w)
            if not keys:
                continue
            d_now = _unified_to_all(sT_c2w, P, R)
            near_prefix |= d_now <= radius + 1e-6
            own_later = {pose_key(x.pose_before) for x in ep.turns[T:] if x.ok} | {pose_key(sT)}
            # One planner step moves the unified view distance by at most 1, so a goal
            # farther than s_max units cannot be within s_max steps.
            idx = np.nonzero((d_now <= s_max + 1e-6) & near_prefix)[0].tolist()
            raw = []
            for i in idx:
                gk = keys[i]
                gpose, gimg, renderers = goals[gk]
                from_sibling = gk not in own_later
                if method == "baseline" and (from_sibling or ep.episode_id not in renderers):
                    continue
                raw.append((gk, gpose, gimg, from_sibling, float(d_now[i])))
            if goal_cap and len(raw) > goal_cap:
                raw = rng.sample(raw, goal_cap)
            seq = "|".join(a for x in ep.turns[:T] for a in x.actions)
            for gk, gpose, gimg, from_sibling, d in raw:
                gtext = pick_goal_text(texts, gk, prefer_episode=ep.episode_id, prefer_turn=T + 1)   # reporting only
                dedup = hashlib.sha1(f"{ep.jsonl_idx}|{gk}|{pose_key(sT)}|{seq}".encode()).hexdigest()[:16]
                out.append(Candidate(
                    jsonl_idx=ep.jsonl_idx, episode_id=ep.episode_id, T=T, goal=gk, goal_pose=list(gpose),
                    goal_image=gimg, goal_from_sibling=from_sibling, L=L, s=-1, d0=-1,
                    band=band_of(unified_distance(ep.init_pose, gpose)), regret=0, dedup=dedup,
                    goal_text=gtext, visited_goal=False, goal_seen_in_prefix=gk in set(prefix_keys),
                    unified_s=d,
                ))
    return out


def annotate_plan(cands: List[Candidate], by_id: Dict[str, Episode], s_max: int) -> List[Candidate]:
    """Fill the reporting fields of selected candidates.

    ``s`` -- how far the goal is from the prefix end, in step units -- comes from the
    continuous view distance (0 when the prefix end already stands inside the goal's
    success threshold): a goal from another prompt's lattice is never reachable exactly,
    so the lattice planner's step count is meaningless there, and the demonstration does
    not walk anyway -- it submits the goal pose. ``d0`` / ``regret`` use the planner and
    are reporting only. Nothing is dropped: enumeration already bounded the distance."""
    for c in cands:
        ep = by_id[c.episode_id]
        sT = ep.turns[c.T - 1].pose_after
        u = c.unified_s if c.unified_s >= 0 else unified_distance(sT, c.goal_pose)
        c.s = 0 if within_threshold(sT, c.goal_pose) else min(s_max, max(1, int(math.ceil(u - 1e-6))))
        c.d0 = nav_distance(ep.init_pose, c.goal_pose)
        c.regret = c.L + c.s - c.d0
        poses = [ep.init_pose] + [x.pose_after for x in ep.turns[: c.T] if x.pose_after is not None]
        c.visited_goal = any(within_threshold(p, c.goal_pose) for p in poses)
    return cands


def _enumerate_job(job) -> List[Candidate]:
    eps, method, s_max, radius, *rest = job
    goal_cap = rest[0] if rest else None
    return enumerate_candidates(eps, method, s_max=s_max, radius=radius, goal_cap=goal_cap)


def enumerate_random_her(eps: List[Episode], rng: random.Random) -> List[Candidate]:
    """HER-final, one candidate per episode: keep the trajectory up to its last executed
    navigation turn T and label the view it reached, s_T, as the goal (submitted from
    there, s = 0). Only basic validity: turns 1..T executed and the frame at s_T was
    shown (turn T+1 exists). No planner; s / d0 / regret / band are filled in afterwards
    for reporting only."""
    out: List[Candidate] = []
    texts = goal_texts(eps)
    for ep in eps:
        valid_T = [T for T in range(1, len(ep.turns)) if _prefix_ok(ep, T)]
        if not valid_T:
            continue
        T = max(valid_T)
        nxt = ep.turns[T]                     # its current view is the frame at s_T
        gpose, gimg = nxt.pose_before, nxt.image_current
        if not gimg:
            continue
        gk = pose_key(gpose)
        gtext = pick_goal_text(texts, gk, prefer_episode=ep.episode_id, prefer_turn=T + 1)   # reporting only
        L = sum(len(x.actions) for x in ep.turns[:T])
        seq = "|".join(a for x in ep.turns[:T] for a in x.actions)
        dedup = hashlib.sha1(f"{ep.jsonl_idx}|{gk}|{gk}|{seq}".encode()).hexdigest()[:16]
        out.append(Candidate(jsonl_idx=ep.jsonl_idx, episode_id=ep.episode_id, T=T, goal=gk, goal_pose=list(gpose),
                             goal_image=gimg, goal_from_sibling=False, L=L, s=0, d0=-1, band="", regret=0, dedup=dedup,
                             goal_text=gtext, visited_goal=True))
    return out


def annotate(c: Candidate, ep: Episode) -> Candidate:
    """Fill the oracle-derived fields (reporting only) for a chosen candidate."""
    sT = ep.turns[c.T - 1].pose_after
    c.s = nav_distance(sT, c.goal_pose)
    c.d0 = nav_distance(ep.init_pose, c.goal_pose)
    c.regret = c.L + c.s - c.d0
    c.band = band_of(unified_distance(ep.init_pose, c.goal_pose))
    return c


# ---------------------------------------------------------------------- selection
def select(cands: List[Candidate], k: int, method: str, per_prompt: int, quotas: Dict[str, float],
           rng: random.Random, regret_cap: Optional[int] = None, rank: str = "regret") -> Tuple[List[Candidate], dict]:
    """K candidates: per-band weights, per-prompt cap, no duplicates; the arm sets the order.

    ``quotas`` are targets, not hard quotas: a band that cannot fill its share (early on the
    policy rarely produces low-regret long demos) is backfilled from the other bands, nearer
    bands first, so K stays fixed; the backfill is reported so it can be read as "the policy
    does not reach this band yet". ``regret_cap`` drops candidates whose prefix detours more
    than that many steps relative to the corpus planner (all arms; None = no cap).
    """
    dropped = 0
    if regret_cap is not None:
        n0 = len(cands)
        cands = [c for c in cands if c.regret <= regret_cap]
        dropped = n0 - len(cands)
    order = list(cands)
    rng.shuffle(order)
    if method == "graph" and rank == "regret":
        # Rank by regret, but treat every prefix that is at least as short as the corpus
        # planner's plan (regret <= 0) as a tie: a global sort by raw regret would take only
        # the shortest prefixes (T = 1-2) and heap every submit at turn 2. Ties keep the
        # shuffle, so prefix length spreads over the tied candidates.
        order.sort(key=lambda c: max(c.regret, 0))
    # rank == "none": the shuffled order, i.e. a plain random draw like the HER-final builder
    want = {b: int(round(k * quotas.get(b, 0.0))) for b in BAND_NAMES}
    while sum(want.values()) < k:                    # rounding
        want[max(want, key=want.get)] += 1
    while sum(want.values()) > k:
        want[max(want, key=want.get)] -= 1
    taken: Dict[str, int] = Counter()
    per: Dict[int, int] = Counter()
    seen: set = set()
    chosen: List[Candidate] = []

    def take(c: Candidate) -> None:
        chosen.append(c)
        taken[c.band] += 1
        per[c.jsonl_idx] += 1
        seen.add(c.dedup)

    for c in order:                                  # pass 1: each band up to its target
        if taken[c.band] >= want.get(c.band, 0) or per[c.jsonl_idx] >= per_prompt or c.dedup in seen:
            continue
        take(c)
        if len(chosen) >= k:
            break
    filled = dict(taken)
    backfilled: Dict[str, int] = Counter()
    if len(chosen) < k:                              # pass 2: backfill the deficit, nearer bands first
        deficit = {b: want[b] - taken[b] for b in BAND_NAMES if want[b] > taken[b]}
        rank = {b: i for i, b in enumerate(BAND_NAMES)}
        remaining = [c for c in order if c.dedup not in seen]
        for b_short, need in sorted(deficit.items(), key=lambda kv: rank[kv[0]]):
            pref = sorted((x for x in BAND_NAMES if x != b_short), key=lambda x: (abs(rank[x] - rank[b_short]), rank[x]))
            for b_from in pref:
                for c in remaining:
                    if need <= 0:
                        break
                    if c.band != b_from or c.dedup in seen or per[c.jsonl_idx] >= per_prompt:
                        continue
                    take(c)
                    backfilled[b_from] += 1
                    need -= 1
                if need <= 0:
                    break
    info = {"targets": want, "filled_in_band": filled, "backfilled_from": dict(backfilled),
            "dropped_by_regret_cap": dropped, "regret_cap": regret_cap}
    return chosen, info


# ---------------------------------------------------------------------- demos
_GOAL_SECTION = re.compile(r"<goal>.*?</goal>", re.DOTALL)
_REASONING_SECTION = re.compile(r"<reasoning>.*?</reasoning>", re.DOTALL)


def relabel_prefix(prefix: str, goal_text: str) -> str:
    """The reply prefix with its perception/goal replaced by the new goal's description."""
    if "<goal>" in prefix:
        return _GOAL_SECTION.sub(f"<goal>{goal_text}</goal>", prefix, count=1)
    return prefix


_TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "templates"


def load_submit_templates(kind: str) -> List[str]:
    """The Qwen3-VL-8B-generated reasoning bank for a submit turn: ``here`` (the current
    view is the target) or ``near`` (the target is 1-2 steps away; submit without moving).
    Generated by templates/gen_submit_templates.py --kind <kind>, like the HER-final bank."""
    path = _TEMPLATE_DIR / f"submit_reasoning_{kind}.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing: run gen_submit_templates.py --kind {kind}")
    data = json.loads(path.read_text(encoding="utf-8"))
    items = [str(x).strip() for x in data["templates"] if str(x).strip()]
    if not items:
        raise ValueError(f"{path} has no templates")
    return items


def submit_prefix(current_text: str, s: int, rng: random.Random, banks: Dict[str, List[str]]) -> str:
    """The submit turn's reply prefix (perception of the current view + reasoning) in the
    current-only ``graphrl`` format; the bank says whether the target is here (s = 0)
    or a few actions away (an early submit)."""
    reasoning = rng.choice(banks["here"] if s == 0 else banks["near"])
    return f"<perception>{current_text}</perception>\n<reasoning>{reasoning}</reasoning>\n"


def candidate_to_demo(c: Candidate, ep: Episode, row: dict, rng: random.Random, banks: Dict[str, List[str]]) -> Demo:
    turns: List[DemoTurn] = []
    incoming: Optional[List[str]] = None
    for t in ep.turns[: c.T]:
        dt = demo_turn_of(t, incoming)
        dt.think = relabel_prefix(dt.think, c.goal_text)
        turns.append(dt)
        incoming = list(t.actions)
    nxt = ep.turns[c.T]                       # the view at s_T is this turn's current view
    cur_text = nxt.sections.get("perception", "").strip() or "(see the current view)"
    turns.append(DemoTurn(pose=nxt.pose_before, image=nxt.image_current, incoming=incoming,
                          think=submit_prefix(cur_text, c.s, rng, banks), answer=fmt_submit(c.goal_pose), actions=[]))
    first = ep.turns[0]
    return Demo(
        demo_id=f"{ep.episode_id}:T{c.T}:{c.dedup}", jsonl_idx=ep.jsonl_idx, scene_id=ep.scene_id,
        target_image=c.goal_image, target_pose=list(c.goal_pose),
        topdown_image=first.image_topdown, topdown_pose=topdown_pose_of(row), turns=turns,
        meta={"T": c.T, "L": c.L, "s": c.s, "d0": c.d0, "band": c.band, "regret": c.regret,
              "goal_from_sibling": c.goal_from_sibling, "source_episode": ep.episode_id},
    )


ROOT = "."   # repo root, set by main() from --root


def build(pool: Path, jsonl: Path, method: str, k: int, out: Path, per_prompt: int = 2, s_max: int = 2,
          radius: int = 2, quotas: Optional[Dict[str, float]] = None, seed: int = 0,
          max_prompts: Optional[int] = None, workers: int = 1, strict_early_submit: bool = False,
          reasoning: str = "mask", regret_cap: Optional[int] = None, filter_goal: bool = False,
          name: Optional[str] = None, rank: str = "regret", sibling_only: bool = False,
          group_by: str = "prompt", goal_cap: Optional[int] = None) -> dict:
    rng = random.Random(seed)
    rows = [json.loads(l) for l in open(jsonl, encoding="utf-8")]
    episodes = list(read_pool(pool))
    groups = group_by_scene(episodes) if group_by == "scene" else group_by_prompt(episodes)
    by_id = {e.episode_id: e for e in episodes}
    cands: List[Candidate] = []
    prompts = sorted(groups)          # prompt indices, or scene ids
    if max_prompts:
        prompts = prompts[:max_prompts]
    if method == "random_her":
        pool_eps = [e for idx in prompts for e in groups[idx]]
        cands = enumerate_random_her(pool_eps, rng)
        rng.shuffle(cands)
        seen: set = set()
        chosen: List[Candidate] = []
        for c in cands:
            if c.dedup in seen:
                continue
            seen.add(c.dedup)
            chosen.append(c)
            if len(chosen) >= k:
                break
        chosen = [annotate(c, by_id[c.episode_id]) for c in chosen]
    else:
        jobs = [(groups[idx], method, s_max, radius, goal_cap) for idx in prompts]
        if workers and workers > 1:
            import multiprocessing as mp
            with mp.Pool(workers) as pool:
                for part in pool.imap_unordered(_enumerate_job, jobs, chunksize=4):
                    cands.extend(part)
        else:
            for job in jobs:
                cands.extend(_enumerate_job(job))
        cands.sort(key=lambda c: (c.jsonl_idx, c.episode_id, c.T, c.goal))   # order-independent output
    quotas = quotas or {"short": 0.34, "medium": 0.33, "long": 0.33}
    if sibling_only:
        cands = [c for c in cands if c.goal_from_sibling]
    dropped_uninformative = 0
    if filter_goal:
        n0 = len(cands)
        cands = [c for c in cands if goal_view_ok(c.goal_image)]
        dropped_uninformative = n0 - len(cands)
    if strict_early_submit:
        # an "early submit" (s >= 1) counts only if the prefix never stood inside the goal's threshold
        cands = [c for c in cands if c.s == 0 or not c.visited_goal]
    sel_info: dict = {}
    if method != "random_her":
        if rank == "regret" or regret_cap is not None:
            cands = annotate_plan(cands, by_id, s_max)          # ranking needs the planner on every candidate
            chosen, sel_info = select(cands, k, method, per_prompt, quotas, rng, regret_cap, rank=rank)
        else:
            chosen, sel_info = select(cands, k, method, per_prompt, quotas, rng, None, rank=rank)
            chosen = annotate_plan(chosen, by_id, s_max)
    system_prompt = system_prompt_of(episodes[0])
    banks = {k: load_submit_templates(k) for k in ("here", "near")}
    demos = [candidate_to_demo(c, by_id[c.episode_id], rows[c.jsonl_idx], rng, banks) for c in chosen]
    sft_rows = [r for d in demos for r in rows_of(d, system_prompt)]
    masked_turns = 0
    for r in sft_rows:
        # The prefix turns' reasoning was written for the OLD target (it names it in ~99% of
        # turns), so it is shown but not supervised: ``mask_spans`` are character offsets of
        # the assistant text to exclude from the loss. The submit turn's reasoning is a
        # template written for the new goal and stays supervised.
        a = r["messages"][2]["content"]
        m = _REASONING_SECTION.search(a)
        is_submit = r["meta"]["turn"] == r["meta"]["T"] + 1
        r["mask_spans"] = [[m.start(), m.end()]] if (m and not is_submit and reasoning == "mask") else []
        masked_turns += bool(r["mask_spans"])
    out.mkdir(parents=True, exist_ok=True)
    name = name or f"{method}_b{''.join(str(int(round(100 * quotas[b]))) for b in BAND_NAMES)}{'_filtered' if filter_goal else ''}"
    root = Path(ROOT).resolve()
    (out / f"{name}.json").write_text(json.dumps(to_llamafactory(sft_rows, root), ensure_ascii=False), encoding="utf-8")
    (out / "dataset_info.json").write_text(json.dumps({name: {
        "file_name": f"{name}.json", "formatting": "sharegpt",
        "columns": {"messages": "messages", "images": "images"},
        "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user",
                 "assistant_tag": "assistant", "system_tag": "system"},
    }}, indent=2), encoding="utf-8")
    (out / "masks.json").write_text(json.dumps([{"demo_id": r["meta"]["demo_id"], "turn": r["meta"]["turn"],
                                                  "mask_spans": r["mask_spans"]} for r in sft_rows]), encoding="utf-8")
    (out / "sft.json").write_text(json.dumps(sft_rows, ensure_ascii=False), encoding="utf-8")
    (out / "demos.json").write_text(json.dumps([asdict(c) for c in chosen], ensure_ascii=False, indent=1), encoding="utf-8")
    stats = {
        "name": name, "method": method, "k": k, "candidates": len(cands), "dropped_uninformative_goal": dropped_uninformative,
        "candidates_from_sibling": sum(c.goal_from_sibling for c in cands),
        "chosen": len(chosen), "chosen_from_sibling": sum(c.goal_from_sibling for c in chosen),
        "rows": len(sft_rows), "prompts": len({c.jsonl_idx for c in chosen}),
        "bands": dict(Counter(c.band for c in chosen)),
        "selection": sel_info,
        "s_hist": dict(sorted(Counter(c.s for c in chosen).items())),
        "T_mean": statistics.mean(c.T for c in chosen) if chosen else None,
        "L_mean": statistics.mean(c.L for c in chosen) if chosen else None,
        "regret_mean": statistics.mean(c.regret for c in chosen) if chosen else None,
        "regret_hist": dict(sorted(Counter(min(c.regret, 12) for c in chosen).items())),
        "detour_ratio_vs_greedy_mean": statistics.mean((c.L + c.s) / max(1, c.d0) for c in chosen) if chosen else None,
        "early_submit_demos": sum(c.s >= 1 for c in chosen),
        "early_submit_never_in_threshold": sum(c.s >= 1 and not c.visited_goal for c in chosen),
        "goal_seen_in_prefix": sum(c.goal_seen_in_prefix for c in chosen),   # own earlier view as goal (gap > 1)
        "submit_turn_hist": dict(sorted(Counter(c.T + 1 for c in chosen).items())),
        "prefix_turns_reasoning_mentions_target": sum(
            1 for c in chosen for t in by_id[c.episode_id].turns[: c.T]
            if re.search(r"\btarget\b", t.sections.get("reasoning", ""), re.IGNORECASE)),
        "prefix_turns": sum(c.T for c in chosen),
        "reasoning_policy": reasoning, "prefix_turns_reasoning_masked": masked_turns,
        "supervised_chars": sum(len(r["messages"][2]["content"]) - sum(e - b for b, e in r["mask_spans"]) for r in sft_rows),
        "assistant_chars": sum(len(r["messages"][2]["content"]) for r in sft_rows),
        "oracle": "corpus greedy planner (d_greedy); regret and detour ratio are relative to it, not to an optimum",
        "settings": {"per_prompt": per_prompt, "s_max": s_max, "radius": radius, "quotas": quotas, "seed": seed,
                     "regret_cap": regret_cap, "filter_goal": filter_goal, "rank": rank, "sibling_only": sibling_only,
                     "group_by": group_by, "goal_cap": goal_cap, "media_dir": str(root)},
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--method", choices=["random_her", "baseline", "graph"], required=True)
    ap.add_argument("--k", type=int, default=1024)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-prompt", type=int, default=2)
    ap.add_argument("--s-max", type=int, default=2)
    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-prompts", type=int, default=None, help="smoke tests: only the first N prompts")
    ap.add_argument("--workers", type=int, default=1, help="processes for candidate enumeration")
    ap.add_argument("--reasoning", choices=["mask", "keep"], default="mask",
                    help="prefix turns' reasoning: mask = shown but excluded from the loss (default); keep = supervised")
    ap.add_argument("--bands", default="34,33,33",
                    help="short,medium,long weights of K (targets; a band that cannot fill is backfilled). "
                         "Curriculum: 60,20,20 -> 20,60,20 -> 20,20,60")
    ap.add_argument("--regret-cap", type=int, default=None,
                    help="drop candidates whose prefix detours more than this many steps vs the corpus planner")
    ap.add_argument("--filter-goal", action="store_true", help="drop candidates whose goal frame is uninformative")
    ap.add_argument("--rank", choices=["regret", "none"], default="regret",
                    help="graph arm: order candidates by regret (default) or draw at random like HER-final")
    ap.add_argument("--sibling-only", action="store_true",
                    help="graph arm: keep only goals another trajectory reached")
    ap.add_argument("--group-by", choices=["prompt", "scene"], default="prompt",
                    help="graph over one prompt's rollouts (default) or over every rollout of the scene")
    ap.add_argument("--goal-cap", type=int, default=None,
                    help="at most this many goals per (episode, prefix), random (default 8 for --group-by scene)")
    ap.add_argument("--name", default=None, help="dataset name for LLaMA-Factory (default <method>_b<weights>[_filtered])")
    ap.add_argument("--root", default=".", help="repo root (image paths are written relative to it)")
    ap.add_argument("--path-remap", default="", help="<from>=<to>[;...] for pools built on another machine")
    ap.add_argument("--strict-early-submit", action="store_true",
                    help="s>=1 demos only when no executed prefix pose was inside the goal's success threshold")
    args = ap.parse_args()
    global ROOT
    ROOT = args.root
    set_path_remap(args.path_remap)
    w = [float(x) for x in args.bands.split(",")]
    if len(w) != 3 or sum(w) <= 0:
        ap.error("--bands wants three non-negative weights: short,medium,long")
    quotas = {b: x / sum(w) for b, x in zip(BAND_NAMES, w)}
    stats = build(Path(args.pool), Path(args.jsonl), args.method, args.k, Path(args.out), quotas=quotas,
                  regret_cap=args.regret_cap, filter_goal=args.filter_goal, name=args.name, rank=args.rank,
                  sibling_only=args.sibling_only, group_by=args.group_by,
                  goal_cap=args.goal_cap if args.goal_cap is not None else (8 if args.group_by == "scene" else None),
                  per_prompt=args.per_prompt, s_max=args.s_max, radius=args.radius, seed=args.seed,
                  max_prompts=args.max_prompts, workers=args.workers, strict_early_submit=args.strict_early_submit,
                  reasoning=args.reasoning)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
