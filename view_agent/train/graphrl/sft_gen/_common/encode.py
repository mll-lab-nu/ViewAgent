"""Turn a demonstration into SFT rows that are byte-identical to what the environment and
the ``ivp_history`` harness would have shown the policy.

A demonstration is a target frame, a prefix of executed turns and, for the last row, the
answer to imitate (a navigation batch or a ``submit(...)``). Every turn of the prefix is
one row (``no_concat``): a fresh ``[system, user]`` whose user message is the IVP
observation with the earlier turns spliced under TRAJECTORY HISTORY, and the assistant
reply ``<think>..</think><answer>..</answer>``.

``verify_against_pool`` rebuilds real rollout turns from a pool and diffs them against
the dump they came from, so a change in the environment's prompt shows up here first.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from view_agent.envs._common.geometry import fmt_pose6_deg
from view_agent.envs._common.ivp_layout import HISTORY_HEADER, IMAGE, NO_HISTORY, current_block, history_block
from view_agent.train.graphrl.sft_gen._common.pool import Episode, Turn, remap_path

Pose6 = Sequence[float]


@dataclass
class DemoTurn:
    """One turn the demonstration takes, as the policy would have seen and answered it."""
    pose: Pose6                       # CURRENT VIEW pose
    image: str                        # frame at that pose
    incoming: Optional[List[str]]     # actions that led here; None on the initial view
    think: str
    answer: str                       # "a|b|c" or "submit(...)"
    actions: List[str] = field(default_factory=list)   # normalised names when navigating


@dataclass
class Demo:
    demo_id: str
    jsonl_idx: int
    scene_id: str
    target_image: str
    target_pose: Pose6                # what submit must produce (the hindsight goal)
    topdown_image: str
    topdown_pose: Pose6
    turns: List[DemoTurn]             # the last one answers with submit(target)
    meta: Dict[str, object] = field(default_factory=dict)


SETTINGS_LINE = ("scoring: submit the closest pose you can -- position and rotation error are what is "
                 "scored -- and among equally accurate answers, fewer turns is better")


def observation_text(topdown_pose: Pose6, history: Sequence[DemoTurn], current: DemoTurn, turns_used: int,
                     max_turns: int = 10, step_t: float = 0.5, step_r: float = 30.0) -> str:
    """The user text of one turn: ``_observation_payload`` plus the harness' history splice."""
    head = "\n".join([
        "TARGET VIEW (camera pose unknown)", IMAGE, "",
        "TOP-DOWN REFERENCE", IMAGE,
        "camera pose: " + fmt_pose6_deg(topdown_pose), "",
        "EPISODE SETTINGS",
        f"translation step: {step_t:.4f} m",
        f"rotation step: {step_r:.2f} degrees",
        SETTINGS_LINE,
        f"turn limit: {max_turns}", "",
        HISTORY_HEADER,
    ]) + "\n"
    if history:
        blocks = "".join(
            f"turn {i} view\n{IMAGE}\ncamera pose: {fmt_pose6_deg(h.pose)}\nturn {i} action: {h.answer or '(none)'}\n"
            for i, h in enumerate(history, start=1)
        )
        tail_head = ""
    else:
        blocks = ""
        tail_head = NO_HISTORY + "\n"
    tail = [tail_head + "", current_block(current.incoming, fmt_pose6_deg(current.pose))]
    text = head + blocks + "\n".join(tail)
    if current.incoming is not None:
        text += "\n\nLAST ACTION RESULT\nNAVIGATION OK: " + " | ".join(current.incoming)
    text += f"\n\nturns used: {turns_used}/{max_turns}\nnext turn: {turns_used + 1}/{max_turns}"
    return text


def assistant_text(prefix: str, answer: str) -> str:
    """``prefix`` is the reply before ``<answer>`` with its tags (``<think>..</think>`` or
    ``<perception>..</perception><reasoning>..</reasoning>``); bare text is wrapped in
    ``<think>`` for backward compatibility."""
    prefix = prefix or ""
    if prefix.strip() and not prefix.lstrip().startswith("<"):
        prefix = f"<think>{prefix.strip()}</think>"
    return prefix + f"<answer>{answer}</answer>"


def rows_of(demo: Demo, system_prompt: str, max_turns: int = 10) -> List[dict]:
    """One sharegpt sample per turn of the demonstration."""
    out: List[dict] = []
    for k, cur in enumerate(demo.turns):
        history = demo.turns[:k]
        text = observation_text(demo.topdown_pose, history, cur, turns_used=k, max_turns=max_turns)
        images = [demo.target_image, demo.topdown_image] + [h.image for h in history] + [cur.image]
        out.append({
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text},
                {"role": "assistant", "content": assistant_text(cur.think, cur.answer)},
            ],
            "images": images,
            "meta": {"demo_id": demo.demo_id, "turn": k + 1, "jsonl_idx": demo.jsonl_idx, **demo.meta},
        })
    return out


def fmt_submit(pose: Pose6) -> str:
    p = [float(x) for x in pose]
    return f"submit({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f}, {p[3]:.2f}, {p[4]:.2f}, {p[5]:.2f})"


# ---------------------------------------------------------------------- pool helpers
def system_prompt_of(episode: Episode) -> str:
    """The system prompt the episode was collected with, its OUTPUT FORMAT block rewritten
    to the current ``graphrl`` wording when the rollout used the legacy split perception."""
    from view_agent.envs._common.parse import LEGACY_GRAPHRL_INSTRUCTION, get_format_instruction
    src = Path(remap_path(episode.source))
    if (src / "system_prompt.txt").exists():          # verl rollout dump (pool_from_rl)
        text = (src / "system_prompt.txt").read_text(encoding="utf-8")
    else:                                              # eval dump: first sample's system message
        samples = json.loads((src / "sft.json").read_text(encoding="utf-8"))
        text = next(m["content"] for m in samples[0]["messages"] if m["role"] == "system")
    # both templates take the same placeholders; find the legacy block's constant head/tail
    head = LEGACY_GRAPHRL_INSTRUCTION.split("{action_example}")[0]
    tail = LEGACY_GRAPHRL_INSTRUCTION.split("{action_description}")[1]
    if head in text and tail in text:
        start = text.index(head)
        end = text.index(tail, start) + len(tail)
        legacy = text[start:end]
        example = legacy.split("<answer>")[1].split("</answer>")[0]
        desc_start = legacy.index("</answer>\n") + len("</answer>\n")
        desc = legacy[desc_start: legacy.index(tail)]
        text = text[:start] + get_format_instruction("graphrl", example, desc) + text[end:]
    return text


def topdown_pose_of(row: dict) -> List[float]:
    import numpy as np
    from view_agent.envs._common.geometry import c2w_extrinsic_to_se3
    c2w = row["image_detail"]["top_down_view"]["c2w_extrinsics"]
    return [float(x) for x in c2w_extrinsic_to_se3(np.asarray(c2w, dtype=np.float64), degrees=True)]


def demo_turn_of(t: Turn, incoming: Optional[List[str]]) -> DemoTurn:
    return DemoTurn(pose=t.pose_before, image=t.image_current, incoming=incoming,
                    think=t.think, answer=t.answer, actions=list(t.actions))


def episode_as_demo(ep: Episode, row: dict, upto: Optional[int] = None) -> Demo:
    """The episode itself (its own target), optionally truncated to its first ``upto`` turns."""
    turns: List[DemoTurn] = []
    incoming: Optional[List[str]] = None
    for t in ep.turns[: upto if upto is not None else len(ep.turns)]:
        turns.append(demo_turn_of(t, incoming))
        incoming = list(t.actions) if t.ok and t.actions else incoming
    first = ep.turns[0]
    return Demo(demo_id=ep.episode_id, jsonl_idx=ep.jsonl_idx, scene_id=ep.scene_id,
                target_image=first.image_target, target_pose=ep.target_pose,
                topdown_image=first.image_topdown, topdown_pose=topdown_pose_of(row), turns=turns)


def verify_against_pool(episodes: Iterable[Episode], rows: List[dict], n: int = 50, seed: int = 0) -> dict:
    """Rebuild sampled turns and diff them against the dump's own user text."""
    rng = random.Random(seed)
    eps = [e for e in episodes if e.turns and all(t.ok for t in e.turns[:-1])]
    checked = mismatched = 0
    first_diff = None
    for ep in rng.sample(eps, min(n, len(eps))):
        row = rows[ep.jsonl_idx]
        samples = json.loads((Path(remap_path(ep.source)) / "sft.json").read_text(encoding="utf-8"))
        sysmsg = system_prompt_of(ep)
        demo = episode_as_demo(ep, row)
        rebuilt = rows_of(demo, sysmsg)
        by_turn = {}
        for smp in samples:
            u = next(m for m in smp["messages"] if m["role"] == "user")["content"]
            k = int(u.rsplit("turns used: ", 1)[1].split("/", 1)[0]) + 1 if "turns used: " in u else None
            if k:
                by_turn[k] = u
        for r in rebuilt:
            k = r["meta"]["turn"]
            if k not in by_turn:
                continue
            checked += 1
            if by_turn[k] != r["messages"][1]["content"]:
                mismatched += 1
                if first_diff is None:
                    a, b = by_turn[k], r["messages"][1]["content"]
                    i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                    first_diff = {"episode": ep.episode_id, "turn": k, "dump": a[max(0, i - 80): i + 80],
                                  "rebuilt": b[max(0, i - 80): i + 80]}
    return {"checked": checked, "mismatched": mismatched, "first_diff": first_diff}


__all__ = ["Demo", "DemoTurn", "assistant_text", "demo_turn_of", "episode_as_demo", "fmt_submit",
           "observation_text", "rows_of", "system_prompt_of", "topdown_pose_of", "verify_against_pool"]
