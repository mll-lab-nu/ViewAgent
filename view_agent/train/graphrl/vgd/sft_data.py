"""Task reformulation (Eq. 1, App. C.6 / Table 21) and the LLaMA-Factory dataset writer.

Three supervision types from paths sampled per scene:

  planning (``vgd_planning``)   path length 3-5 edges, 20 / scene, not length-balanced;
      ``oversample`` x 20 candidate paths are drawn and 20 kept (the paper implementation's
      ``n_candidates = target * oversample``). Initial view = start node, target view = end
      node, one assistant turn per edge with the recorded actions, then ``answer(...)`` with
      the end pose. Conversations come out of the env itself (``conversation``).
  view-difference estimation (``vgd_view_diff``)   path length 2-5, 15 / scene, balanced
      over lengths; the two views are the path's end nodes, the label is their unified view
      distance (App. B.6; ``label: num_actions`` = the paper code's action count instead).
  view-difference MCQ (``vgd_view_diff_mcq``)   same, four options.

Extension beyond the paper (off by default; ``distill.generators`` must name them), two
auxiliary tasks related to Path-to-View without being P2V (no P2V/V2P data, rows or scenes):

  action distance (``vgd_action_dist``)   a path P = (v0, a1..aK, vK) of 2-5 edges whose
      recorded actions replay exactly (the planning generator's exactness filter), and a
      candidate node X of the same scene (X not v0 / vK). The prompt is the P2V test prompt
      (``view_pairs.p2v_prompt``: initial view, top-down reference, the action sequence) with
      only the question changed: the unified view distance d(vK, X) between the view the
      actions reach and the candidate view. Images: v0, top-down, X -- never vK. 15 / scene,
      balanced over bins of the label (``bins``, default [0,1) [1,2) [2,3) [3,5]); d = 0 never.
  action distance MCQ (``vgd_action_dist_mcq``)   same, four numeric options (view_diff_mcq's
      distractors).
  arrival (``vgd_arrival``)   "arrive -> submit": planning conversations (env-produced, the same
      prompt and replies) that stop at a decision view near -- not at -- the target. ``submit``:
      the decision view lies inside the success region with a margin -> answer(current pose);
      ``near``: it lies on the position boundary or about one step outside -> the recorded
      action(s) of the edge to the target, as a planning demo continues. No P2V/V2P data.

Success-only baseline: the same three supervision types, the same per-scene counts and the
same env-rendered conversations; only the data differ -- the graph is built from successful
episodes only, and the planning demos are the successful episodes themselves with their
ORIGINAL target (``generate_success_planning``: executed turns, the frames the agent saw,
moves of the answer turn folded into the final turn; format-error turns carry no actions).

Replay policy for planning paths whose actions do not reach the stored poses exactly
(``inexact``): ``drop`` the path (default) or ``render`` the reached views through the
render service.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from view_agent.envs._common.data_processing.view_pairs import LETTER_NAMES, p2v_prompt
from view_agent.train.graphrl.vgd.conversation import (
    Conversation, ConversationBuilder, InexactReplay, PlanSpec, SceneIndex, action_phrase,
)
from view_agent.train.graphrl.vgd.geometry import (
    EXACT_POS_M, EXACT_ROT_DEG, STEP_R, STEP_T, pos_dist, rot_dist, rotation_matrix,
)
from view_agent.train.graphrl.vgd.graph import ViewGraph
from view_agent.train.graphrl.vgd.images import export_observation_image
from view_agent.train.graphrl.vgd.replay import Replayer, path_exactness
from view_agent.train.graphrl.vgd.sampling import (
    GraphPath, balanced_quotas, sample_balanced, sample_paths, select_balanced,
)
from view_agent.train.graphrl.vgd.trajectories import observations

LABELS = "ABCD"

SHAREGPT_FORMAT = {
    "formatting": "sharegpt",
    "columns": {"messages": "messages", "images": "images"},
    "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user",
             "assistant_tag": "assistant", "system_tag": "system"},
}

DATASET_NAMES = {
    "planning": "vgd_planning",
    "view_diff": "vgd_view_diff",
    "view_diff_mcq": "vgd_view_diff_mcq",
    "action_dist": "vgd_action_dist",            # extension beyond the paper (off by default)
    "action_dist_mcq": "vgd_action_dist_mcq",    # extension beyond the paper (off by default)
    "arrival": "vgd_arrival",                    # extension beyond the paper (off by default)
}


# ============================================================================ configs
@dataclass
class PlanningConfig:
    min_len: int = 3
    max_len: int = 5
    per_scene: int = 20
    oversample: int = 10
    balanced: bool = False
    inexact: str = "drop"           # drop | render


@dataclass
class ViewDiffConfig:
    min_len: int = 2
    max_len: int = 5
    per_scene: int = 15
    oversample: int = 5
    balanced: bool = True
    label: str = "unified"          # unified | num_actions
    think: str = "template"         # template | none


@dataclass
class ActionDistConfig:
    """Action distance / action distance MCQ (extension beyond the paper)."""
    min_len: int = 2
    max_len: int = 5
    per_scene: int = 15
    oversample: int = 5             # candidate paths drawn = per_scene x oversample (before the exactness filter)
    # label bins [b0, b1), [b1, b2), ..., [b_{n-1}, b_n] (last closed) on the printed label
    # (one decimal); a label of 0.0 (d = 0) is never used
    bins: List[float] = field(default_factory=lambda: [0.0, 1.0, 2.0, 3.0, 5.0])
    think: Optional[str] = None     # template | none; None = distill.think


@dataclass
class ArrivalConfig:
    """Arrival decisions (extension beyond the paper; ``generate_arrival``)."""
    min_len: int = 1                # edges walked before the decision view: the decision is reply min_len+1 .. max_len+1
    max_len: int = 8
    per_scene: int = 5              # "submit" samples per scene, spread over the decision turns
    per_scene_near: int = 2         # "near" samples per scene, spread over (boundary | outside) x decision turn
    oversample: int = 30            # candidate walks drawn = per_scene(_near) x oversample (before the exactness filter)
    # "submit" needs position error <= tol - pos_margin_m and rotation error <= tol (both inclusive, the env's
    # 1e-6 guard). The answer copies the printed pose (4 decimals), so a view exactly one translation step from
    # the target scores 0.50001-0.50009 m about half of the time -- outside the guard. 0 = the literal inclusive
    # region (only for a scorer that tolerates the printed-pose rounding).
    pos_margin_m: float = 1e-3
    near_pos_m: float = 1.0         # "near" (outside): position error <= near_pos_m and rotation error <= near_rot_deg
    near_rot_deg: float = 60.0
    think: Optional[str] = None     # template | none; None = distill.think
    # recipe v1: per_scene "submit" + per_scene_near "near" rows, each spread over the decision turns on its own;
    #   the exactness filter thins the long near walks, so P(submit | decision turn) rises with the turn.
    # recipe v2: (submit, move) pairs at the same decision turn -- P(submit | decision turn) = 1/2 at every turn;
    #   the move row is a "near" row below keep_from_turn and a "keep" row from it on: an out-of-region view at
    #   any graph distance from the target (drawn by hop count 1 .. keep_max_hops, the last bin = that or more),
    #   labelled with the next edge of a shortest graph path to the target. per_scene / per_scene_near are v1's.
    recipe: str = "v1"
    pairs_per_scene: int = 4        # v2: pairs per scene, spread over the decision turns
    keep_from_turn: int = 6         # v2: decision turns >= this get "keep" move rows (below: "near")
    keep_max_hops: int = 4          # v2: hop-count bins of the keep targets


def _cfg(cls, d: Optional[dict]):
    d = dict(d or {})
    return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


# ============================================================================ planning
@dataclass
class PlanningResult:
    conversations: List[Conversation] = field(default_factory=list)
    stats: Counter = field(default_factory=Counter)


def plan_specs_for_scene(graph: ViewGraph, scene: str, node_ids: Sequence[str], replayer: Replayer,
                         cfg: PlanningConfig, rng: random.Random, rendered: Optional[Dict] = None,
                         stats: Optional[Counter] = None) -> List[Tuple[PlanSpec, GraphPath]]:
    """Candidate paths -> replay -> valid ``PlanSpec`` (all candidates, unselected)."""
    stats = stats if stats is not None else Counter()
    n_cand = cfg.per_scene * max(1, cfg.oversample)
    paths = sample_paths(graph, scene, node_ids, n_cand, rng, min_len=cfg.min_len, max_len=cfg.max_len)
    stats["candidates"] += len(paths)
    out: List[Tuple[PlanSpec, GraphPath]] = []
    for p in paths:
        reached, flags = path_exactness(graph, replayer, p)
        nodes = p.nodes
        views: List[Tuple[List[float], Any]] = []
        ok = True
        for q, v, exact in zip(reached, nodes[1:], flags):
            if exact:
                views.append((q, str(graph.image_path(v))))
            elif cfg.inexact == "render" and rendered is not None:
                key = (scene, tuple(round(x, 4) for x in q))      # dedup key; the exact pose is rendered
                rendered.setdefault(key, {"pose": list(q), "path": None})
                views.append((q, key))
            else:
                ok = False
                break
        stats["exact_paths" if all(flags) else "inexact_paths"] += 1
        if not ok:
            stats["dropped_inexact"] += 1
            continue
        tgt_pose, tgt_img = views[-1]
        spec = PlanSpec(
            scene=scene, init_pose=list(graph.nodes[nodes[0]].pose), init_image=str(graph.image_path(nodes[0])),
            turns=[tuple(a) for a in p.actions], views=views, target_pose=list(tgt_pose), target_image=tgt_img,
            sample_id=f"{scene}_vgd_{hashlib.md5(repr(p.key()).encode()).hexdigest()[:10]}",
            meta={"path_len": p.length, "nodes": nodes, "exact": all(flags)},
        )
        out.append((spec, p))
    return out


async def _render_missing(rendered: Dict, renderer, out_dir: Path, concurrency: int = 16) -> None:
    sem = asyncio.Semaphore(concurrency)
    out_dir.mkdir(parents=True, exist_ok=True)

    async def one(key):
        scene = key[0]
        async with sem:
            img = await renderer.render(scene, rendered[key]["pose"])
        path = out_dir / scene / (hashlib.md5(repr(key).encode()).hexdigest()[:16] + ".png")
        path.parent.mkdir(parents=True, exist_ok=True)
        img.save(path)
        rendered[key]["path"] = str(path)

    await asyncio.gather(*(one(k) for k, v in rendered.items() if v["path"] is None))


def generate_planning(graph: ViewGraph, scenes: SceneIndex, replayer: Replayer, builder: ConversationBuilder,
                      cfg: PlanningConfig, rng: random.Random, renderer=None, render_dir: Optional[Path] = None,
                      only_scenes: Optional[Iterable[str]] = None) -> PlanningResult:
    res = PlanningResult()
    by_scene = graph.scene_nodes()
    wanted = set(only_scenes) if only_scenes is not None else None
    rendered: Optional[Dict] = {} if (cfg.inexact == "render" and renderer is not None) else None
    per_scene: Dict[str, List[Tuple[PlanSpec, GraphPath]]] = {}
    for scene in sorted(by_scene):
        if wanted is not None and scene not in wanted:
            continue
        if scene not in scenes:
            res.stats["scenes_without_topdown"] += 1
            continue
        per_scene[scene] = plan_specs_for_scene(graph, scene, sorted(by_scene[scene]), replayer, cfg, rng,
                                                rendered, res.stats)
    if rendered:
        from view_agent.train.graphrl.vgd.conversation import run_sync

        run_sync(_render_missing(rendered, renderer, Path(render_dir or builder.work_dir / "rendered")))
        for cands in per_scene.values():
            for spec, _ in cands:
                spec.views = [(q, rendered[img]["path"] if isinstance(img, tuple) else img) for q, img in spec.views]
                spec.target_image = spec.views[-1][1]
    for scene, cands in per_scene.items():
        # build all candidates (cheap: no rendering), keep the first per_scene that succeed
        if cfg.balanced:
            pools: Dict[int, List] = defaultdict(list)
            for c in cands:
                pools[c[1].length].append(c)
            order = select_balanced(dict(pools), len(cands), rng)
        else:
            order = list(cands)
            rng.shuffle(order)
        kept, pos = 0, 0
        while kept < cfg.per_scene and pos < len(order):
            chunk = order[pos: pos + (cfg.per_scene - kept) + 2]
            pos += len(chunk)
            for conv in builder.build([s for s, _ in chunk], tag=scene):
                if conv is None:
                    res.stats["build_failed"] += 1
                    continue
                if kept < cfg.per_scene:
                    res.conversations.append(conv)
                    kept += 1
        res.stats["scenes"] += 1
        res.stats["selected"] += kept
        if kept < cfg.per_scene:
            res.stats["scenes_short"] += 1
    return res


# ============================================================================ view difference
_VD_ACTIONS = (
    "- move_forward: move forward on the ground plane by {t} meters.\n"
    "- move_backward: move backward on the ground plane by {t} meters.\n"
    "- move_right: move right on the ground plane by {t} meters.\n"
    "- move_left: move left on the ground plane by {t} meters.\n"
    "- move_up: move up by {t} meters.\n"
    "- move_down: move down by {t} meters.\n"
    "- turn_left: yaw left by {r} degrees.\n"
    "- turn_right: yaw right by {r} degrees.\n"
    "- look_up: pitch up by {r} degrees.\n"
    "- look_down: pitch down by {r} degrees.\n"
)


def _fmt_step(step_t: float) -> str:
    """ScanNet's 0.5 prints as before; per-scene Habitat-GS steps print as the env quotes them (2 decimals)."""
    return f"{STEP_T}" if abs(float(step_t) - STEP_T) < 1e-12 else f"{round(float(step_t), 2)}"


def view_diff_system_prompt(label: str, mcq: bool, step_t: float = STEP_T) -> str:
    """Ported from the paper implementation's view_difference prompts (actions of the default action space,
    no roll; the unified view distance of App. B.6 as the quantity). ``step_t`` is the scene's
    translation step (Habitat-GS: per scene), so distances stay in action steps."""
    t = _fmt_step(step_t)
    head = ("You are a spatial reasoning agent. You are given a question and a set of images. "
            "You need to answer the question based on the images.\n"
            "An agent navigates a 3D scene by executing a sequence of camera actions. Available actions:\n"
            + _VD_ACTIONS.format(t=t, r=STEP_R)
            + "The agent chains one or more of these actions to travel from one viewpoint to another.\n")
    if label == "unified":
        head += (f"The unified view distance between two views is sqrt((d_pos / {t})^2 + (d_rot / {STEP_R})^2), "
                 "where d_pos is the distance between the two camera positions in meters and d_rot is the rotation "
                 "angle between the two camera orientations in degrees, so it is measured in action steps.\n")
    fmt = "<think>...</think><action>answer(x)</action>"
    what = ("where x is A, B, C or D." if mcq else
            ("where x is the unified view distance, a number with one decimal." if label == "unified"
             else "where x is the number of actions."))
    return head + f"You can think first, which is optional, then answer, respond in this format:\n{fmt}\n{what}"


def _question(label: str) -> str:
    if label == "unified":
        return ("Given view 1 <image>, view 2 <image>, and a top-down reference <image>, "
                "what is the unified view distance between view 1 and view 2?")
    return ("Given view 1 <image>, view 2 <image>, and a top-down reference <image>, "
            "how many navigation actions are needed to go from view 1 to view 2?")


def unified_label(pa, pb, step_t: float = STEP_T) -> Tuple[float, float, float]:
    dp, dr = pos_dist(pa, pb), rot_dist(pa, pb)
    return dp, dr, math.hypot(dp / step_t, dr / STEP_R)


def scene_step_t(scenes: SceneIndex, scene: str) -> float:
    """The scene's translation step from its rows' meta (Habitat-GS), else STEP_T."""
    try:
        st = (scenes[scene].get("meta") or {}).get("step_translation_m")
    except KeyError:
        st = None
    return float(st) if st is not None else STEP_T


def _distractors_float(d: float, rng: random.Random, k: int = 3, gap: float = 0.5) -> List[float]:
    cands = sorted({round(d + s * m, 1) for s in (-1, 1) for m in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)} | {round(d * f, 1) for f in (0.5, 1.5, 2.0)})
    cands = [c for c in cands if c >= 0.1 and abs(c - round(d, 1)) >= gap]
    rng.shuffle(cands)
    out: List[float] = []
    for c in cands:
        if all(abs(c - o) >= gap for o in out):
            out.append(c)
        if len(out) == k:
            break
    return out


def _distractors_int(n: int, total: int, rng: random.Random, k: int = 3) -> List[int]:
    hi = max(total + 2, n + 3)
    cands = [x for x in range(1, hi + 1) if x != n]
    rng.shuffle(cands)
    return cands[:k]


def view_diff_conversation(graph: ViewGraph, scenes: SceneIndex, path: GraphPath, cfg: ViewDiffConfig,
                           mcq: bool, rng: random.Random) -> Optional[Conversation]:
    a, b = path.nodes[0], path.nodes[-1]
    sc = scenes[path.scene]
    if not sc.get("topdown_path"):
        return None
    pa, pb = graph.nodes[a].pose, graph.nodes[b].pose
    step_t = scene_step_t(scenes, path.scene)
    dp, dr, d = unified_label(pa, pb, step_t)
    if cfg.label == "unified":
        value = f"{d:.1f}"
        reason = (f"View 2 is about {dp:.2f} m away from view 1 and rotated by about {dr:.0f} degrees relative to it, "
                  f"so the unified view distance is sqrt(({dp:.2f}/{_fmt_step(step_t)})^2 + ({dr:.0f}/{STEP_R})^2) = {d:.1f}.")
    else:
        n = path.n_actions
        value = str(n)
        reason = f"Going from view 1 to view 2 takes {n} navigation actions."
    question = _question(cfg.label)
    answer = value
    meta = {"scene": path.scene, "path_len": path.length, "label": value, "d": round(d, 4), "dpos": round(dp, 4),
            "drot": round(dr, 3), "n_actions": path.n_actions, "nodes": [a, b]}
    if mcq:
        if cfg.label == "unified":
            neg = [f"{x:.1f}" for x in _distractors_float(d, rng)]
        else:
            neg = [str(x) for x in _distractors_int(path.n_actions, path.n_actions, rng)]
        if len(neg) < 3:
            return None
        pos = rng.randint(0, 3)
        opts = list(neg)
        opts.insert(pos, value)
        question += "\n" + "\n".join(f"{LABELS[i]}. {o}" for i, o in enumerate(opts))
        answer = LABELS[pos]
        reason += f" This is option {answer}."
        meta.update(options=opts, correct=answer)
    resp = f"<action>answer({answer})</action>" if cfg.think == "none" else f"<think>{reason}</think><action>answer({answer})</action>"
    msgs = [{"role": "system", "content": view_diff_system_prompt(cfg.label, mcq, step_t)},
            {"role": "user", "content": question},
            {"role": "assistant", "content": resp}]
    return Conversation(msgs, [str(graph.image_path(a)), str(graph.image_path(b)), sc["topdown_path"]], meta)


def generate_view_diff(graph: ViewGraph, scenes: SceneIndex, cfg: ViewDiffConfig, mcq: bool, rng: random.Random,
                       only_scenes: Optional[Iterable[str]] = None) -> Tuple[List[Conversation], Counter]:
    stats: Counter = Counter()
    out: List[Conversation] = []
    by_scene = graph.scene_nodes()
    wanted = set(only_scenes) if only_scenes is not None else None
    for scene in sorted(by_scene):
        if (wanted is not None and scene not in wanted) or scene not in scenes:
            continue
        ids = sorted(by_scene[scene])
        if cfg.balanced:
            pools = sample_balanced(graph, scene, ids, cfg.per_scene, rng, cfg.min_len, cfg.max_len, cfg.oversample)
            chosen = select_balanced(pools, cfg.per_scene, rng)
        else:
            chosen = sample_paths(graph, scene, ids, cfg.per_scene, rng, min_len=cfg.min_len, max_len=cfg.max_len)
        for p in chosen:
            conv = view_diff_conversation(graph, scenes, p, cfg, mcq, rng)
            if conv is None:
                stats["skipped"] += 1
                continue
            out.append(conv)
            stats[f"len{p.length}"] += 1
        stats["scenes"] += 1
    stats["total"] = len(out)
    return out, stats


# ============================================================================ action distance (extension)
# Not in the paper: an auxiliary task with the P2V test prompt's layout (initial view, top-down
# reference, an action sequence, then a candidate image) whose question is a distance, so the
# model practises "where do these actions lead, and how far is that from this view" without
# ever seeing a P2V/V2P row, option set or scene. Off unless ``distill.generators`` names it.
_P2V_QUESTION = "which of the following images corresponds to the result?\n"
ACTION_DIST_QUESTION = "what is the unified view distance between the resulting view and the candidate view <image>?"
_NAME_LETTER = {name: letter for letter, name in LETTER_NAMES.items()}


def action_dist_question(actions: Sequence[str], step_t: float = STEP_T) -> str:
    """The P2V test question with only the question changed. ``view_pairs.p2v_prompt`` is the
    builder the corpus validators check every P2V row against (ScanNet and AI2-THOR); the
    text up to and including the action list is taken from it verbatim."""
    try:
        letters = [_NAME_LETTER[a] for a in actions]
    except KeyError as exc:
        raise ValueError(f"{exc.args[0]!r} is not an action of the default action space") from None
    head, sep, _ = p2v_prompt(step_t, STEP_R, letters).partition(_P2V_QUESTION)
    if not sep:
        raise RuntimeError("view_pairs.p2v_prompt no longer ends with the P2V question; update action_dist_question")
    return head + ACTION_DIST_QUESTION


def label_bin(label: float, edges: Sequence[float]) -> Optional[int]:
    """Bin index of a printed label: [e0, e1), ..., [e_{n-1}, e_n] (last bin closed). None for a
    label outside the bins and for 0 (d = 0 is never a question)."""
    if label <= 0:
        return None
    last = len(edges) - 2
    for i in range(last + 1):
        if edges[i] <= label < edges[i + 1] or (i == last and label == edges[i + 1]):
            return i
    return None


def bin_name(edges: Sequence[float], i: int) -> str:
    close = "]" if i == len(edges) - 2 else ")"
    return f"d[{edges[i]:g},{edges[i + 1]:g}{close}"


def _printed_labels(P: np.ndarray, R: np.ndarray, k: int, step_t: float) -> List[float]:
    """Labels (one decimal) of node k against every node of the scene: candidate pools only;
    a chosen question's label is recomputed with ``unified_label`` (``action_dist_conversation``)."""
    dp = np.linalg.norm(P - P[k], axis=1)
    c = (np.einsum("ij,nij->n", R[k], R) - 1.0) * 0.5
    dr = np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
    return [float(f"{x:.1f}") for x in np.hypot(dp / step_t, dr / STEP_R)]


def action_dist_conversation(graph: ViewGraph, scenes: SceneIndex, path: GraphPath, cand: str, mcq: bool,
                             rng: random.Random, think: str = "template",
                             bins: Optional[Sequence[float]] = None) -> Optional[Conversation]:
    """One question: the actions of ``path`` from its start view, candidate node ``cand``."""
    v0, vk = path.nodes[0], path.nodes[-1]
    if cand in (v0, vk):
        raise ValueError("the candidate must differ from the path's start and end views")
    sc = scenes[path.scene]
    if not sc.get("topdown_path"):
        return None
    step_t = scene_step_t(scenes, path.scene)
    dp, dr, d = unified_label(graph.nodes[vk].pose, graph.nodes[cand].pose, step_t)
    value = f"{d:.1f}"
    b = label_bin(float(value), bins) if bins is not None else None
    if float(value) <= 0 or (bins is not None and b is None):
        return None
    reason = (f"After executing the actions from the initial view, the camera would be about {dp:.2f} m from the "
              f"candidate view and rotated by about {dr:.0f} degrees relative to it, so the unified view distance is "
              f"sqrt(({dp:.2f}/{_fmt_step(step_t)})^2 + ({dr:.0f}/{STEP_R})^2) = {d:.1f}.")
    actions = [a for grp in path.actions for a in grp]
    question = action_dist_question(actions, step_t)
    answer = value
    meta = {"scene": path.scene, "path_len": path.length, "n_actions": path.n_actions, "actions": actions,
            "label": value, "d": round(d, 4), "dpos": round(dp, 4), "drot": round(dr, 3),
            "bin": bin_name(bins, b) if b is not None else None, "nodes": [v0, vk], "candidate": cand,
            "path_nodes": path.nodes, "groups": [list(g) for g in path.actions]}
    if mcq:
        neg = [f"{x:.1f}" for x in _distractors_float(d, rng)]
        if len(neg) < 3:
            return None
        pos = rng.randint(0, 3)
        opts = list(neg)
        opts.insert(pos, value)
        question += "\n" + "\n".join(f"{LABELS[i]}. {o}" for i, o in enumerate(opts))
        answer = LABELS[pos]
        reason += f" This is option {answer}."
        meta.update(options=opts, correct=answer)
    resp = f"<action>answer({answer})</action>" if think == "none" else f"<think>{reason}</think><action>answer({answer})</action>"
    msgs = [{"role": "system", "content": view_diff_system_prompt("unified", mcq, step_t)},
            {"role": "user", "content": question},
            {"role": "assistant", "content": resp}]
    return Conversation(msgs, [str(graph.image_path(v0)), sc["topdown_path"], str(graph.image_path(cand))], meta)


def generate_action_dist(graph: ViewGraph, scenes: SceneIndex, replayer: Replayer, cfg: ActionDistConfig, mcq: bool,
                         rng: random.Random, think: str = "template",
                         only_scenes: Optional[Iterable[str]] = None) -> Tuple[List[Conversation], Counter]:
    """Per scene of ``scenes`` (the training rows): ``per_scene x oversample`` candidate paths
    -> keep those whose actions replay exactly (planning's filter) -> one random candidate X
    per path and label bin -> equal quotas per bin (``select_balanced``: shortfalls refilled
    from the other bins, as view_diff does for path lengths)."""
    stats: Counter = Counter()
    out: List[Conversation] = []
    edges = [float(x) for x in cfg.bins]
    if len(edges) < 2 or any(b <= a for a, b in zip(edges, edges[1:])) or edges[0] < 0:
        raise ValueError(f"action_dist bins must be increasing and >= 0, got {cfg.bins}")
    nb = len(edges) - 1
    by_scene = graph.scene_nodes()
    wanted = set(only_scenes) if only_scenes is not None else None
    for scene in sorted(by_scene):
        if scene not in scenes or (wanted is not None and scene not in wanted):
            stats["scenes_not_in_training_rows"] += 1
            continue
        if not scenes[scene].get("topdown_path"):
            stats["scenes_without_topdown"] += 1
            continue
        ids = sorted(by_scene[scene])
        index = {nid: i for i, nid in enumerate(ids)}
        P = np.array([graph.nodes[n].pose[:3] for n in ids], dtype=np.float64)
        R = np.stack([rotation_matrix(graph.nodes[n].pose) for n in ids])
        step_t = scene_step_t(scenes, scene)
        paths = sample_paths(graph, scene, ids, cfg.per_scene * max(1, cfg.oversample), rng,
                             min_len=cfg.min_len, max_len=cfg.max_len)
        stats["candidates"] += len(paths)
        pools: Dict[int, List[Tuple[GraphPath, str, int]]] = {b: [] for b in range(nb)}
        labels_of: Dict[str, List[float]] = {}
        for p in paths:
            _reached, flags = path_exactness(graph, replayer, p)
            if not all(flags):
                stats["dropped_inexact"] += 1
                continue
            stats["exact_paths"] += 1
            v0, vk = p.nodes[0], p.nodes[-1]
            if vk not in labels_of:
                labels_of[vk] = _printed_labels(P, R, index[vk], step_t)
            per_bin: Dict[int, List[str]] = defaultdict(list)
            for nid, lab in zip(ids, labels_of[vk]):
                if nid in (v0, vk):
                    continue
                b = label_bin(lab, edges)
                if b is not None:
                    per_bin[b].append(nid)
            for b in range(nb):
                if per_bin[b]:
                    pools[b].append((p, rng.choice(per_bin[b]), b))
        kept = 0
        for p, cand, b in select_balanced(pools, cfg.per_scene, rng):
            conv = action_dist_conversation(graph, scenes, p, cand, mcq, rng, think=think, bins=edges)
            if conv is None:
                stats["skipped"] += 1
                continue
            out.append(conv)
            kept += 1
            stats[conv.meta["bin"]] += 1
            stats[f"len{p.length}"] += 1
            stats["bin_moved"] += int(conv.meta["bin"] != bin_name(edges, b))   # pool label vs unified_label
        stats["scenes"] += 1
        stats["scenes_short"] += int(kept < cfg.per_scene)
    stats["total"] = len(out)
    return out, stats


# ============================================================================ arrival (extension)
# Not in the paper: "arrive -> submit". Every planning demo ends on the exact target view and answers
# only there ("The current view matches the target view"), and many of its move turns are taken at
# views already inside the success region (a walk's last edge often starts one step from its end
# node), so the distilled policy answers at an exact match and keeps moving inside the region.
# These samples stop a planning conversation at a decision view near the target:
#   submit  inside the region with the margin (ArrivalConfig.pos_margin_m) -> answer(current pose)
#   near    on the position boundary (inside, within the margin) or about one step outside -> the
#           recorded action(s) of the edge to the target, exactly as a planning demo continues
# Every text comes out of the training env as for planning (ConversationBuilder); no earlier view of a
# sample is a "submit" view of its target, and the env grades each "submit" answer a success.
ARRIVAL_THINK = "The current view is within the success thresholds of the target view, so I submit the current camera pose."
ARRIVAL_RELATIONS = ("exact", "submit", "boundary", "outside", "far")


def arrival_relation(dp: float, dr: float, tol: Tuple[float, float] = (0.5, 30.0), margin: float = 1e-3,
                     near: Tuple[float, float] = (1.0, 60.0)) -> str:
    """Where a view at position error ``dp`` (m) and rotation error ``dr`` (deg) from the target stands:
    ``exact`` (the replay check's exact match), ``submit`` (dp <= tol_pos - margin and dr <= tol_rot),
    ``boundary`` (inside the inclusive region but within the margin of its position boundary),
    ``outside`` (outside the region, dp <= near_pos and dr <= near_rot) or ``far``. Every comparison is
    inclusive with the env's 1e-6 guard (``within_tolerance``), so margin 0 is the env's own region."""
    if dp < EXACT_POS_M and dr < EXACT_ROT_DEG:
        return "exact"
    rot_in = dr <= tol[1] + 1e-6
    if rot_in and dp <= tol[0] - margin + 1e-6:
        return "submit"
    if rot_in and dp <= tol[0] + 1e-6:
        return "boundary"
    if dp <= near[0] + 1e-6 and dr <= near[1] + 1e-6:
        return "outside"
    return "far"


def arrival_offset(dp: float, dr: float) -> str:
    """The kind of offset between a decision view and its target (statistics only)."""
    if dp < EXACT_POS_M:
        return "rotation_only"
    return "position_only" if dr < EXACT_ROT_DEG else "position_and_rotation"


def _spread(pools: Dict[Any, List], n: int, rng: random.Random) -> Tuple[List, List]:
    """``n`` items with equal quotas over the pools' keys, the keys taken in a random order (so with fewer
    items than keys every key is equally likely over many scenes); shortfalls are refilled from the other
    pools. Returns (chosen, spares in random order)."""
    keys = sorted(pools, key=repr)
    rng.shuffle(keys)
    quotas = balanced_quotas(n, keys) if keys else {}
    chosen: List = []
    rest: List = []
    for k in keys:
        pool = list(pools[k])
        rng.shuffle(pool)
        chosen.extend(pool[: quotas[k]])
        rest.extend(pool[quotas[k]:])
    rng.shuffle(rest)
    fill = max(0, n - len(chosen))
    return chosen + rest[:fill], rest[fill:]


def _errors_to(P: np.ndarray, R: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Position / rotation errors of every node of a scene to node k (candidate pools only)."""
    dp = np.linalg.norm(P - P[k], axis=1)
    c = (np.einsum("ij,nij->n", R[k], R) - 1.0) * 0.5
    return dp, np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


@dataclass
class ArrivalSpec(PlanSpec):
    """A planning spec whose last reply is the decision: ``answer`` at the last view, or ``move``
    (``decision_moves``: an edge from the decision view; ``views`` then ends with that edge's end view,
    ``decision_image`` -- the target's view for a "near" row (None), the next node's for a "keep" row)."""
    decision: str = "answer"
    decision_moves: Tuple[str, ...] = ()
    decision_image: Optional[str] = None


class ArrivalBuilder(ConversationBuilder):
    """The planning builder (same env, prompts and replies) with an ``ArrivalSpec``'s decision turn."""

    def __init__(self, *args, think_text: str = ARRIVAL_THINK, **kwargs):
        super().__init__(*args, **kwargs)
        self.think_text = think_text

    def answer_reply(self, pose6: Sequence[float]) -> str:
        return self.style._wrap(self.think_text, self.style._answer_call(pose6))

    async def _one(self, env, i: int, spec: PlanSpec, system: Optional[str]) -> Optional[Conversation]:
        if not isinstance(spec, ArrivalSpec):
            return await super()._one(env, i, spec, system)
        obs, _info = await env.reset(i)
        if system is None:
            system = (await env.system_prompt())["obs_str"]
        reset_text = obs["obs_str"]
        if reset_text.count("<image>") != 3:
            raise RuntimeError(f"reset observation carries {reset_text.count('<image>')} images, expected 3")
        messages = [{"role": "system", "content": system}, {"role": "user", "content": reset_text}]
        images: List[Any] = [spec.target_image, spec.init_image, self.scenes[spec.scene]["topdown_path"]]
        env.renderer.expect(spec.views)
        for grp in spec.turns:
            resp = self.style.move(grp)
            obs, _r, done, info = await env.step(resp)
            if done or (isinstance(info, dict) and info.get("error")):
                raise RuntimeError(f"replay turn failed: {info}")
            text = obs["obs_str"]
            served = env.renderer.served[-1] if env.renderer.served else None
            if text.count("<image>") != 1 or served is None:
                raise RuntimeError(f"turn observation without an image: {text!r}")
            messages += [{"role": "assistant", "content": resp}, {"role": "user", "content": text}]
            img = served.get("image")
            images.append(img if img is not None else obs["multi_modal_input"]["<image>"][-1])
        if spec.decision == "answer":
            resp = self.answer_reply([float(x) for x in env.current_pose6()])
            _obs, _r, done, info = await env.step(resp)
            if not (done and info.get("success")):
                raise InexactReplay(f"answer at the decision view was not a success: {info}")
        elif spec.decision == "move":
            resp = self.style.move(spec.decision_moves)
            n_served = len(env.renderer.served)
            _obs, _r, done, info = await env.step(resp)
            if done or (isinstance(info, dict) and info.get("error")):
                raise RuntimeError(f"decision move failed: {info}")
            served = env.renderer.served[-1] if len(env.renderer.served) > n_served else None
            if served is None or served.get("image") != (spec.decision_image or spec.target_image):
                raise InexactReplay("the decision move does not reach its end view exactly")
        else:
            raise ValueError(f"decision must be answer or move, got {spec.decision!r}")
        messages.append({"role": "assistant", "content": resp})
        return Conversation(messages, images, {
            "scene": spec.scene, "n_turns": len(spec.turns), "n_actions": sum(len(g) for g in spec.turns), **spec.meta,
        })


def _arrival_spec(graph: ViewGraph, p: GraphPath, reached: List[List[float]], target: str, decision: str,
                  relation: str, dp: float, dr: float) -> ArrivalSpec:
    nodes = p.nodes
    walk = nodes if decision == "answer" else nodes[:-1]           # the views the replies are written at
    k = len(walk) - 1
    views = [(q, str(graph.image_path(v))) for q, v in zip(reached, nodes[1:])]
    tgt_pose = list(graph.nodes[target].pose) if decision == "answer" else list(reached[-1])
    tag = "arr" if decision == "answer" else "arn"
    return ArrivalSpec(
        scene=p.scene, init_pose=list(graph.nodes[nodes[0]].pose), init_image=str(graph.image_path(nodes[0])),
        turns=[tuple(a) for a in p.actions[:k]], views=views, target_pose=tgt_pose, target_image=str(graph.image_path(target)),
        sample_id=f"{p.scene}_{tag}_{hashlib.md5(repr((p.key(), target)).encode()).hexdigest()[:10]}",
        decision=decision, decision_moves=tuple(p.actions[-1]) if decision == "move" else (),
        meta={"kind": "submit" if decision == "answer" else "near", "relation": relation,
              "offset": arrival_offset(dp, dr), "dpos": round(dp, 4), "drot": round(dr, 3),
              "decision_turn": k + 1, "walk": walk, "target": target,
              "groups": [list(g) for g in p.actions], "exact": True})


def _keep_spec(graph: ViewGraph, p: GraphPath, reached: List[List[float]], target: str, relation: str,
               dp: float, dr: float, hops: int) -> ArrivalSpec:
    """A "keep" row (recipe v2): the walk v0..vk, then the decision move = the edge vk -> N, the next node of a
    shortest graph path from vk to the target T (``p`` = the walk + that edge; T is not on it)."""
    nodes = p.nodes
    walk = nodes[:-1]
    k = len(walk) - 1
    views = [(q, str(graph.image_path(v))) for q, v in zip(reached, nodes[1:])]
    return ArrivalSpec(
        scene=p.scene, init_pose=list(graph.nodes[nodes[0]].pose), init_image=str(graph.image_path(nodes[0])),
        turns=[tuple(a) for a in p.actions[:k]], views=views, target_pose=list(graph.nodes[target].pose),
        target_image=str(graph.image_path(target)),
        sample_id=f"{p.scene}_ark_{hashlib.md5(repr((p.key(), target)).encode()).hexdigest()[:10]}",
        decision="move", decision_moves=tuple(p.actions[-1]), decision_image=str(graph.image_path(nodes[-1])),
        meta={"kind": "keep", "relation": relation, "offset": arrival_offset(dp, dr), "dpos": round(dp, 4),
              "drot": round(dr, 3), "decision_turn": k + 1, "walk": walk, "target": target, "next": nodes[-1],
              "hops": hops, "groups": [list(g) for g in p.actions], "exact": True})


def _hops_from(adj: Dict[str, List[str]], src: str) -> Dict[str, int]:
    """Breadth-first hop counts from ``src`` over ``adj`` (node -> successor nodes)."""
    dist = {src: 0}
    frontier = [src]
    while frontier:
        nxt = []
        for u in frontier:
            for v in adj.get(u, ()):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    nxt.append(v)
        frontier = nxt
    return dist


def _submit_pool(graph: ViewGraph, replayer: Replayer, scene: str, ids: List[str], index: Dict[str, int], rel,
                 in_region_mask, n: int, rng: random.Random, min_len: int, max_len: int, stats: Counter) -> Dict[Any, List]:
    """"submit" candidates by decision turn: walks v0..vk (exact replay), target T = a random node whose region
    holds vk (``arrival_relation`` == submit; T off the walk, no earlier view a submit / exact view of T)."""
    sub: Dict[Any, List] = defaultdict(list)       # decision turn -> (walk, reached, T, relation, dp, dr)
    for p in sample_paths(graph, scene, ids, n, rng, min_len=min_len, max_len=max_len):
        stats["submit_candidates"] += 1
        reached, flags = path_exactness(graph, replayer, p)
        if not all(flags):
            stats["dropped_inexact"] += 1
            continue
        nodes = p.nodes
        ok = in_region_mask(index[nodes[-1]])
        for v in nodes:
            ok[index[v]] = False
        cands = []
        for j in np.flatnonzero(ok):
            T = ids[int(j)]
            r, dp, dr = rel(reached[-1], graph.nodes[T].pose)
            if r != "submit":
                continue
            if any(rel(q, graph.nodes[T].pose)[0] in ("submit", "exact")
                   for q in [graph.nodes[nodes[0]].pose] + reached[:-1]):
                continue
            cands.append((T, dp, dr))
        if not cands:
            stats["submit_no_target"] += 1
            continue
        T, dp, dr = rng.choice(cands)
        sub[p.length + 1].append((p, reached, T, "submit", dp, dr))
    return sub


def _near_pool(graph: ViewGraph, replayer: Replayer, scene: str, ids: List[str], rel, n: int, rng: random.Random,
               min_len: int, max_len: int, stats: Counter, key) -> Dict[Any, List]:
    """"near" candidates: walks v0..vk -> T (T = the end node, exact replay) whose decision view vk is boundary /
    outside for T, no earlier view a submit / exact view of T; pooled by ``key(relation, walk)``."""
    pools: Dict[Any, List] = defaultdict(list)
    for p in sample_paths(graph, scene, ids, n, rng, min_len=min_len, max_len=max_len):
        stats["near_candidates"] += 1
        reached, flags = path_exactness(graph, replayer, p)
        if not all(flags):
            stats["dropped_inexact"] += 1
            continue
        tpose = reached[-1]
        walk_poses = [graph.nodes[p.nodes[0]].pose] + reached[:-1]
        rels = [rel(q, tpose) for q in walk_poses]
        r, dp, dr = rels[-1]
        if r not in ("boundary", "outside"):
            stats["near_decision_" + r] += 1
            continue
        if any(x[0] in ("submit", "exact") for x in rels[:-1]):
            stats["near_earlier_view_in_region"] += 1
            continue
        pools[key(r, p)].append((p, reached, p.nodes[-1], r, dp, dr))
    return pools


def _keep_pool(graph: ViewGraph, replayer: Replayer, scene: str, ids: List[str], index: Dict[str, int], rel,
               out_of_region_mask, n: int, rng: random.Random, min_len: int, max_len: int, max_hops: int,
               stats: Counter) -> Dict[Any, List]:
    """"keep" candidates by decision turn (recipe v2): walks v0..vk (``min_len``..``max_len`` edges, exact replay);
    the target T: a node outside vk's region (relation outside / far) at a hop count drawn uniformly from the bins
    1 .. max_hops (the last = max_hops or more) present, T off the walk, no earlier view a submit / exact view of T;
    the decision move: an edge vk -> N with hops(N, T) = hops(vk, T) - 1 (a shortest graph path), the walk plus
    that edge replaying exactly."""
    succ: Dict[str, List[str]] = {u: [e[1] for e in graph.out_edges(u)] for u in ids}
    pred: Dict[str, List[str]] = defaultdict(list)
    for u in ids:
        for v in succ[u]:
            pred[v].append(u)
    pools: Dict[Any, List] = defaultdict(list)
    for p in sample_paths(graph, scene, ids, n, rng, min_len=min_len, max_len=max_len):
        stats["keep_candidates"] += 1
        reached, flags = path_exactness(graph, replayer, p)
        if not all(flags):
            stats["dropped_inexact"] += 1
            continue
        nodes = p.nodes
        vk = nodes[-1]
        hops = _hops_from(succ, vk)
        outside = out_of_region_mask(index[vk])
        on_walk = set(nodes)
        bins: Dict[int, List[Tuple[str, int]]] = defaultdict(list)
        for T, h in sorted(hops.items()):
            if h >= 1 and T not in on_walk and T in index and outside[index[T]]:
                bins[min(h, max_hops)].append((T, h))
        earlier = [graph.nodes[nodes[0]].pose] + reached[:-1]
        chosen = None
        for b in rng.sample(sorted(bins), len(bins)):
            for T, h in rng.sample(bins[b], len(bins[b])):
                r, dp, dr = rel(reached[-1], graph.nodes[T].pose)
                if r not in ("outside", "far"):
                    continue
                if any(rel(q, graph.nodes[T].pose)[0] in ("submit", "exact") for q in earlier):
                    continue
                chosen = (T, h, r, dp, dr)
                break
            if chosen is not None:
                break
        if chosen is None:
            stats["keep_no_target"] += 1
            continue
        T, h, r, dp, dr = chosen
        to_t = _hops_from(pred, T)
        firsts = [e for e in graph.out_edges(vk) if to_t.get(e[1]) == h - 1]
        ext = None
        for e in rng.sample(firsts, len(firsts)):
            q = GraphPath(scene, list(p.edges) + [e])
            reached_q, flags_q = path_exactness(graph, replayer, q)
            if all(flags_q):
                ext = (q, reached_q)
                break
        if ext is None:
            stats["keep_next_edge_inexact"] += 1
            continue
        pools[p.length + 1].append((ext[0], ext[1], T, r, dp, dr, h))
    return pools


def generate_arrival(graph: ViewGraph, scenes: SceneIndex, replayer: Replayer, builder: ArrivalBuilder,
                     cfg: ArrivalConfig, rng: random.Random, only_scenes: Optional[Iterable[str]] = None,
                     tol: Tuple[float, float] = (0.5, 30.0)) -> Tuple[List[Conversation], Counter]:
    """Per scene of ``scenes`` (the training rows), recipe v1 (``ArrivalConfig.recipe``):

    submit  walks v0..vk (``min_len``..``max_len`` edges, exact replay); target T = a random node whose
            region holds vk with the margin (``arrival_relation`` == submit; T off the walk, and no
            earlier view of the walk is a submit / exact view of T); ``per_scene`` of them, spread over
            the decision turns (``_spread``: the exactness filter favours short walks);
    near    walks v0..vk -> T (one edge longer, exact replay, T = the end node) whose decision view vk
            is boundary / outside for T (no earlier view a submit / exact view of T); ``per_scene_near``
            of them, spread over (boundary | outside) x decision turn.
    Recipe v2: ``pairs_per_scene`` (submit, move) pairs, both rows at the same decision turn (a pair is kept only
    when both rows build), the turns spread round-robin in a random order; the move row is a "near" row below
    ``keep_from_turn`` and a "keep" row (``_keep_pool``) from it on.
    Relations are taken on the poses the env shows (the replayed poses) and the target's pose."""
    stats: Counter = Counter()
    out: List[Conversation] = []
    near = (float(cfg.near_pos_m), float(cfg.near_rot_deg))
    margin = float(cfg.pos_margin_m)
    if margin < 0 or margin >= tol[0]:
        raise ValueError(f"arrival pos_margin_m must be in [0, {tol[0]}), got {margin}")
    if cfg.min_len < 1 or cfg.max_len < cfg.min_len:
        raise ValueError(f"arrival needs 1 <= min_len <= max_len, got {cfg.min_len}..{cfg.max_len}")
    if cfg.recipe not in ("v1", "v2"):
        raise ValueError(f"arrival recipe must be v1 or v2, got {cfg.recipe!r}")
    if cfg.recipe == "v2" and (cfg.pairs_per_scene < 1 or cfg.keep_max_hops < 1 or cfg.keep_from_turn < 2):
        raise ValueError("arrival recipe v2 needs pairs_per_scene >= 1, keep_max_hops >= 1, keep_from_turn >= 2")

    def rel(a, b) -> Tuple[str, float, float]:
        dp, dr = pos_dist(a, b), rot_dist(a, b)
        return arrival_relation(dp, dr, tol, margin, near), dp, dr
    by_scene = graph.scene_nodes()
    wanted = set(only_scenes) if only_scenes is not None else None
    for scene in sorted(by_scene):
        if scene not in scenes or (wanted is not None and scene not in wanted):
            stats["scenes_not_in_training_rows"] += 1
            continue
        if not scenes[scene].get("topdown_path"):
            stats["scenes_without_topdown"] += 1
            continue
        ids = sorted(by_scene[scene])
        index = {nid: i for i, nid in enumerate(ids)}
        P = np.array([graph.nodes[n].pose[:3] for n in ids], dtype=np.float64)
        R = np.stack([rotation_matrix(graph.nodes[n].pose) for n in ids])

        def in_region_mask(k: int) -> np.ndarray:   # nodes for which node k is a submit / exact view (with float slack)
            dp, dr = _errors_to(P, R, k)
            return (dr <= tol[1] + 1e-3) & (dp <= tol[0] - margin + 1e-3)

        if cfg.recipe == "v2":
            out.extend(_arrival_pairs_v2(graph, replayer, builder, cfg, rng, scene, ids, index, rel, in_region_mask,
                                         P, R, tol, stats))
            stats["scenes"] += 1
            continue
        # ---- submit: the walk ends at a decision view inside the target's region
        sub = _submit_pool(graph, replayer, scene, ids, index, rel, in_region_mask, cfg.per_scene * max(1, cfg.oversample),
                           rng, cfg.min_len, cfg.max_len, stats)
        # ---- near: the walk's last edge goes from the decision view to the target; (relation, decision turn) pools
        pools = _near_pool(graph, replayer, scene, ids, rel, cfg.per_scene_near * max(1, cfg.oversample), rng,
                           cfg.min_len + 1, cfg.max_len + 1, stats, key=lambda r, p: (r, p.length))
        # ---- build (env-produced, as planning): the first per_scene(_near) that succeed (spares replace failures)
        orders = [(cfg.per_scene, sum(_spread(sub, cfg.per_scene, rng), []), "submit"),
                  (cfg.per_scene_near, sum(_spread(pools, cfg.per_scene_near, rng), []), "near")]
        for want, order, kind in orders:
            kept, pos = 0, 0
            while kept < want and pos < len(order):
                chunk = order[pos: pos + (want - kept) + 2]
                pos += len(chunk)
                specs = [_arrival_spec(graph, p, reached, T, "answer" if kind == "submit" else "move", r, dp, dr)
                         for p, reached, T, r, dp, dr in chunk]
                for conv in builder.build(specs, tag=f"{scene}_{kind}_{pos}"):
                    if conv is None:
                        stats["build_failed"] += 1
                        continue
                    if kept < want:
                        out.append(conv)
                        kept += 1
                        stats[f"{kind}_{conv.meta['relation']}_{conv.meta['offset']}"] += 1
                        stats[f"{kind}_decision_turn{conv.meta['decision_turn']}"] += 1
            stats[f"selected_{kind}"] += kept
            stats[f"scenes_short_{kind}"] += int(kept < want)
        stats["scenes"] += 1
    stats["total"] = len(out)
    return out, stats


def _arrival_pairs_v2(graph: ViewGraph, replayer: Replayer, builder: ArrivalBuilder, cfg: ArrivalConfig,
                      rng: random.Random, scene: str, ids: List[str], index: Dict[str, int], rel, in_region_mask,
                      P: np.ndarray, R: np.ndarray, tol: Tuple[float, float], stats: Counter) -> List[Conversation]:
    """Recipe v2 for one scene: (submit, move) pairs at equal decision turns (see ``generate_arrival``)."""
    n = cfg.pairs_per_scene * max(1, cfg.oversample)

    def out_of_region_mask(k: int) -> np.ndarray:   # nodes for which node k is clearly outside the region (float slack)
        dp, dr = _errors_to(P, R, k)
        return (dr > tol[1] + 1e-3) | (dp > tol[0] + 1e-3)

    sub = _submit_pool(graph, replayer, scene, ids, index, rel, in_region_mask, n, rng, cfg.min_len, cfg.max_len, stats)
    moves: Dict[int, List] = defaultdict(list)
    near_hi = min(cfg.max_len + 1, cfg.keep_from_turn - 1)           # near walk length = decision turn
    if near_hi >= cfg.min_len + 1:
        near = _near_pool(graph, replayer, scene, ids, rel, n, rng, cfg.min_len + 1, near_hi, stats,
                          key=lambda r, p: p.length)
        for k, cands in near.items():
            moves[k].extend(("near", c) for c in cands)
    keep_lo = max(cfg.min_len, cfg.keep_from_turn - 1)              # keep walk length = decision turn - 1
    if keep_lo <= cfg.max_len:
        keep = _keep_pool(graph, replayer, scene, ids, index, rel, out_of_region_mask, n, rng, keep_lo, cfg.max_len,
                          cfg.keep_max_hops, stats)
        for k, cands in keep.items():
            moves[k].extend(("keep", c) for c in cands)
    keys = [k for k in sorted(sub) if moves.get(k)]
    rng.shuffle(keys)
    subs = {k: rng.sample(sub[k], len(sub[k])) for k in keys}
    movs = {k: rng.sample(moves[k], len(moves[k])) for k in keys}
    plan = []                                                       # round-robin over the turns, in a random order
    depth = 0
    while True:
        layer = [(k, subs[k][depth], movs[k][depth]) for k in keys if depth < len(subs[k]) and depth < len(movs[k])]
        if not layer:
            break
        plan.extend(layer)
        depth += 1

    def move_spec(kind, c):
        if kind == "near":
            p, reached, T, r, dp, dr = c
            return _arrival_spec(graph, p, reached, T, "move", r, dp, dr)
        p, reached, T, r, dp, dr, h = c
        return _keep_spec(graph, p, reached, T, r, dp, dr, h)

    got: List[Conversation] = []
    kept, pos = 0, 0
    while kept < cfg.pairs_per_scene and pos < len(plan):
        chunk = plan[pos: pos + (cfg.pairs_per_scene - kept) + 2]
        pos += len(chunk)
        specs = []
        for k, s, (mk, m) in chunk:
            p, reached, T, r, dp, dr = s
            specs += [_arrival_spec(graph, p, reached, T, "answer", r, dp, dr), move_spec(mk, m)]
        convs = builder.build(specs, tag=f"{scene}_pairs_{pos}")
        for i in range(len(chunk)):
            a, b = convs[2 * i], convs[2 * i + 1]
            if a is None or b is None:
                stats["pair_build_failed"] += 1
                continue
            if kept < cfg.pairs_per_scene:
                got += [a, b]
                kept += 1
                for c in (a, b):
                    stats[f"{c.meta['kind']}_{c.meta['relation']}_{c.meta['offset']}"] += 1
                    stats[f"{c.meta['kind']}_decision_turn{c.meta['decision_turn']}"] += 1
                if b.meta["kind"] == "keep":
                    stats[f"keep_hops{min(b.meta['hops'], cfg.keep_max_hops)}"] += 1
    stats["selected_pairs"] += kept
    stats["selected_submit"] += kept
    stats["selected_move"] += kept
    stats["scenes_short_pairs"] += int(kept < cfg.pairs_per_scene)
    return got


# ============================================================================ success-only
def success_plan_spec(record: dict, filt=None) -> Tuple[Optional[PlanSpec], str]:
    """A successful episode as a planning demo with its ORIGINAL target, or (None, reason).

    The demo is what the agent did: from the initial view, one turn per executed action group
    with the frame it was shown, then the answer; moves executed in the answer turn stay in the
    final turn. Format-error turns executed nothing and are left out. Episodes with a broken
    chain (a move without a frame before the end) or a filtered frame are dropped.
    """
    if not (record.get("success") and record.get("submitted")):
        return None, "not_successful"
    target = record.get("target") or {}
    if not target.get("pose") or not target.get("image"):
        return None, "no_target"
    obs, trans = observations(record)
    if not obs or obs[0].turn != 0:
        return None, "no_initial_view"
    prev = obs[0]
    for tr in trans:
        if tr.src is not prev:
            return None, "broken_chain"
        prev = tr.dst
    turns = record.get("turns") or []
    last = turns[-1] if turns else {}
    final_moves: Tuple[str, ...] = ()
    final_image: Optional[str] = None
    moved = [t for t in turns if t.get("actions")]
    if last.get("done") and last.get("actions"):       # moves executed in the answer turn itself
        final_moves = tuple(last["actions"])
        moved = moved[:-1]
        if trans and trans[-1].dst.turn == int(last.get("t", -1)):
            final_image = str(trans.pop().dst.image)   # the env rendered it; the agent never saw it
    if len(moved) != len(trans):
        return None, "broken_chain"
    if filt is not None and not all(filt(o.image) for o in [obs[0]] + [t.dst for t in trans]):
        return None, "filtered"
    scene, uid = str(record.get("scene_id")), str(record.get("episode_uid"))
    return PlanSpec(
        scene=scene, init_pose=[float(x) for x in obs[0].pose], init_image=str(obs[0].image),
        turns=[tuple(t.actions) for t in trans], views=[([float(x) for x in t.dst.pose], str(t.dst.image)) for t in trans],
        target_pose=[float(x) for x in target["pose"]], target_image=str(target["image"]),
        sample_id=f"{scene}_succ_{uid[:10]}", final_moves=final_moves, final_image=final_image,
        meta={"source": "success", "episode": uid, "tag": record.get("tag"), "sample": record.get("sample_id"),
              "length": len(trans)},
    ), "ok"


def generate_success_planning(records: Iterable[dict], scenes: SceneIndex, builder: ConversationBuilder,
                              cfg: PlanningConfig, rng: random.Random, filt=None) -> PlanningResult:
    """Planning demos from successful episodes, at most ``cfg.per_scene`` per scene (like the
    graph samples), drawn at random among the scene's valid demos."""
    stats: Counter = Counter()
    by_scene: Dict[str, List[PlanSpec]] = defaultdict(list)
    seen = set()
    for rec in records:
        uid = rec.get("episode_uid")
        if uid in seen:
            continue
        seen.add(uid)
        spec, why = success_plan_spec(rec, filt)
        stats[why] += 1
        if spec is not None and spec.scene in scenes:
            by_scene[spec.scene].append(spec)
    out: List[Conversation] = []
    for scene in sorted(by_scene):
        cands = by_scene[scene]
        rng.shuffle(cands)
        need, i = int(cfg.per_scene), 0
        while need > 0 and i < len(cands):
            chunk = cands[i:i + need]
            i += len(chunk)
            for conv in builder.build(chunk, tag=f"succ_{scene}_{i}"):
                if conv is None:
                    stats["not_success_at_endpoint"] += 1
                    continue
                out.append(conv)
                need -= 1
        stats["scenes"] += 1
        stats["scenes_short"] += int(need > 0)
    stats["selected"] = len(out)
    return PlanningResult(out, stats)


# ============================================================================ writer
class LFDatasetWriter:
    """LLaMA-Factory dataset dir: ``dataset_info.json``, one ``<name>.json`` per dataset,
    ``images/`` at the observation size. Image paths are relative to the dataset dir (use
    ``media_dir: <dataset dir>``)."""

    def __init__(self, out_dir: Path, image_size: Optional[Sequence[int]] = (256, 256)):
        self.out = Path(out_dir)
        self.image_size = image_size
        self.data: Dict[str, List[dict]] = defaultdict(list)
        self.meta: Dict[str, List[dict]] = defaultdict(list)
        self._img: Dict[str, str] = {}
        self._n_pil = 0

    def _image(self, img: Any) -> str:
        if isinstance(img, Image.Image):
            self._n_pil += 1
            rel = f"images/rendered/{self._n_pil:07d}.png"
            export_observation_image(img, self.out / rel, self.image_size)
            return rel
        key = str(Path(img).resolve())
        rel = self._img.get(key)
        if rel is None:
            h = hashlib.md5(key.encode()).hexdigest()
            rel = f"images/{h[:2]}/{h[2:18]}.png"
            export_observation_image(key, self.out / rel, self.image_size)
            self._img[key] = rel
        return rel

    def add(self, name: str, conv: Conversation) -> None:
        n_ph = sum(m["content"].count("<image>") for m in conv.messages)
        if n_ph != len(conv.images):
            raise ValueError(f"{name}: {n_ph} <image> placeholders vs {len(conv.images)} images")
        self.data[name].append({"messages": conv.messages, "images": [self._image(i) for i in conv.images]})
        self.meta[name].append(conv.meta)

    def write(self, extra_stats: Optional[dict] = None) -> dict:
        """``<name>.json`` holds only LLaMA-Factory columns; per-row metadata goes to
        ``<name>.meta.jsonl`` (same order) so Arrow never sees ragged nested columns."""
        self.out.mkdir(parents=True, exist_ok=True)
        info = {}
        for name, rows in self.data.items():
            with open(self.out / f"{name}.json", "w", encoding="utf-8") as fh:
                json.dump(rows, fh, ensure_ascii=False)
            with open(self.out / f"{name}.meta.jsonl", "w", encoding="utf-8") as fh:
                for m in self.meta[name]:
                    fh.write(json.dumps(m, default=str) + "\n")
            info[name] = {"file_name": f"{name}.json", **SHAREGPT_FORMAT}
        (self.out / "dataset_info.json").write_text(json.dumps(info, indent=1))
        stats = {"datasets": {k: len(v) for k, v in self.data.items()}, "images": len(self._img) + self._n_pil,
                 **(extra_stats or {})}
        (self.out / "stats.json").write_text(json.dumps(stats, indent=1, default=str))
        return stats

    @property
    def names(self) -> List[str]:
        return sorted(self.data)


__all__ = [
    "DATASET_NAMES", "LFDatasetWriter", "PlanningConfig", "PlanningResult", "SHAREGPT_FORMAT", "ViewDiffConfig",
    "generate_planning", "generate_success_planning", "generate_view_diff", "plan_specs_for_scene",
    "success_plan_spec",
    "scene_step_t", "unified_label", "view_diff_conversation", "view_diff_system_prompt",
    "ACTION_DIST_QUESTION", "ActionDistConfig", "action_dist_conversation", "action_dist_question", "bin_name",
    "generate_action_dist", "label_bin",
    "ARRIVAL_RELATIONS", "ARRIVAL_THINK", "ArrivalBuilder", "ArrivalConfig", "ArrivalSpec", "arrival_offset",
    "arrival_relation", "generate_arrival",
]
