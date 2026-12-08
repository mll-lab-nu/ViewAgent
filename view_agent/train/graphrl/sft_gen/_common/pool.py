"""The trajectory pool: what one IVP episode looks like once it is training material.

A pool is a JSONL file, one :class:`Episode` per line. Every consumer downstream (the
view graph, the hindsight builders, the spot-check sampler) reads this and nothing else,
so the two producers -- the evaluation dump (``from_eval_dump``) and, later, the trainer's
rollout dump -- only have to agree here.

Poses are 6-DoF c2w ``[tx, ty, tz, rx, ry, rz]`` in metres / degrees (Euler XYZ), exactly
what the environment prints and what ``submit(...)`` takes.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence

Pose6 = List[float]

_POSE_RE = re.compile(
    r"\[tx=(?P<tx>-?[\d.]+),\s*ty=(?P<ty>-?[\d.]+),\s*tz=(?P<tz>-?[\d.]+),\s*"
    r"rx=(?P<rx>-?[\d.]+)°?,\s*ry=(?P<ry>-?[\d.]+)°?,\s*rz=(?P<rz>-?[\d.]+)°?\]"
)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_SUBMIT_RE = re.compile(r"^(?:submit|answer|submit_pose)\s*\((?P<args>[^)]*)\)\s*$", re.IGNORECASE)


def parse_pose_text(text: str) -> Optional[Pose6]:
    """``[tx=1.0, ty=2.0, tz=0.9, rx=-90.00°, ry=0.00°, rz=-120.00°]`` -> 6 floats."""
    m = _POSE_RE.search(text)
    if not m:
        return None
    return [float(m.group(k)) for k in ("tx", "ty", "tz", "rx", "ry", "rz")]


def split_response(text: str) -> tuple[str, str]:
    """(prefix, answer): the answer is the last ``<answer>`` section; the prefix is every
    tagged section before it, verbatim (``<think>..</think>`` or
    ``<perception>..</perception><reasoning>..</reasoning>``), so a demonstration can
    re-emit the reply exactly. '' when absent."""
    text = text or ""
    answer = _ANSWER_RE.findall(text)
    if not answer:
        return "", ""
    head = text[: text.rfind("<answer>")]
    first_tag = head.find("<")
    return (head[first_tag:] if first_tag >= 0 else ""), answer[-1].strip()


_SECTION_RE = {n: re.compile(rf"<{n}>(.*?)</{n}>", re.DOTALL) for n in ("think", "perception", "current", "goal", "reasoning")}
_LEGACY_PERCEPTION_RE = re.compile(r"<perception>\s*<current>(.*?)</current>\s*(?:<goal>.*?</goal>)?\s*</perception>", re.DOTALL)


def normalize_prefix(prefix: str) -> str:
    """The 2026-09-21 first-cut replies had ``<perception><current>X</current><goal>Y</goal>
    </perception>``; the format is now ``<perception>X</perception>`` (the current view
    only). Rewrite the legacy form in place; anything else passes through unchanged."""
    return _LEGACY_PERCEPTION_RE.sub(lambda m: f"<perception>{m.group(1).strip()}</perception>", prefix or "")


def sections_of(prefix: str) -> dict:
    """Named sections of a reply prefix; keys absent from the format are ''."""
    prefix = normalize_prefix(prefix)
    def last(name: str, text: str) -> str:
        m = _SECTION_RE[name].findall(text)
        return m[-1].strip() if m else ""
    return {
        "think": last("think", prefix),
        "perception": last("perception", prefix),
        "reasoning": last("reasoning", prefix),
    }


def parse_answer(answer: str) -> tuple[List[str], Optional[Pose6]]:
    """The navigation actions of an answer, or the submitted pose.

    ``move_forward|turn_left`` -> (["move_forward", "turn_left"], None);
    ``submit(1,2,3,4,5,6)`` -> ([], [1,2,3,4,5,6]). Unknown tokens are kept verbatim so a
    consumer can decide; an unparsable submit gives ([], None).
    """
    answer = (answer or "").strip()
    if not answer:
        return [], None
    m = _SUBMIT_RE.match(answer)
    if m:
        try:
            vals = [float(x.strip()) for x in m.group("args").split(",") if x.strip()]
        except ValueError:
            return [], None
        return [], (vals if len(vals) == 6 else None)
    return [_norm_action(a) for a in answer.split("|") if a.strip()], None


_ACTION_CALL_RE = re.compile(r"^\s*([A-Za-z_]+)\s*(?:\((?P<arg>[^)]*)\))?\s*$")


def _norm_action(token: str) -> str:
    """``look_down()`` / ``Move_Forward`` / ``move_forward(1.3)`` -> the bare lower-case name.

    The discrete environment accepts an empty argument list; a magnitude belongs to the
    continuous variant and is dropped here (the pool is built for the discrete lattice).
    """
    m = _ACTION_CALL_RE.match(token)
    return m.group(1).lower() if m else token.strip().lower()


@dataclass
class Turn:
    turn: int                        # 1-based
    pose_before: Pose6               # the CURRENT VIEW the model acted from
    pose_after: Optional[Pose6]      # after the actions; None when the turn errored
    think: str                       # the reply before <answer>, tags included (any format)
    answer: str                      # raw text inside <answer>
    actions: List[str]               # navigation action names, [] on submit / error
    submit: Optional[Pose6]          # the submitted pose when this turn submitted
    ok: bool                         # the environment executed the turn
    reward: float
    image_target: str                # absolute image paths, as shown to the model
    image_topdown: str
    image_current: str
    hidden_reasoning: str = ""       # thinking the API returned outside the content (raw_responses.json), if any

    @property
    def sections(self) -> dict:
        return sections_of(self.think)

    @property
    def reasoning_trace(self) -> str:
        """The turn's reasoning in the order it happened: the API's hidden reasoning (or its summary) first,
        then the reply's own <think>. The two stay separate fields; this only joins them for reading/analysis."""
        parts = [x.strip() for x in (self.hidden_reasoning, self.think) if x and x.strip()]
        return "\n\n".join(parts)


@dataclass
class Episode:
    episode_id: str
    source: str                      # rollout folder the episode came from
    scene_id: str
    sample_id: str
    jsonl_idx: int                   # dataset row == prompt; siblings share it
    seed: int
    model: str
    policy_version: str              # "d0", "step_120", ...
    success: bool
    finish_reason: str
    submitted: bool
    pos_err_m: Optional[float]
    ang_err_deg: Optional[float]
    init_pose: Pose6
    target_pose: Pose6
    gt_action_seq: List[str]         # dataset letters, the corpus planner's plan
    turns: List[Turn] = field(default_factory=list)

    # ------------------------------------------------------------------ views
    @property
    def poses(self) -> List[Pose6]:
        """init pose followed by every executed turn's resulting pose."""
        out = [self.init_pose]
        for t in self.turns:
            if t.ok and t.pose_after is not None and t.actions:
                out.append(t.pose_after)
        return out

    @property
    def nav_turns(self) -> List[Turn]:
        return [t for t in self.turns if t.ok and t.actions]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> "Episode":
        turns = [Turn(**t) for t in d.pop("turns", [])]
        for t in turns:
            t.think = normalize_prefix(t.think)
        return cls(turns=turns, **d)


PATH_REMAP = ""   # "<from>=<to>[;<from>=<to>]", set by the tools' --path-remap argument (never from the environment)


def set_path_remap(spec: str | None) -> None:
    global PATH_REMAP
    PATH_REMAP = spec or ""


def remap_path(path: str) -> str:
    """Apply ``PATH_REMAP`` to a stored absolute path, so a pool built on one machine can be
    read from its mirror on another."""
    for pair in PATH_REMAP.split(";"):
        if "=" in pair:
            src, dst = pair.split("=", 1)
            if src and path.startswith(src):
                return dst + path[len(src):]
    return path


def write_pool(path: Path, episodes: Iterable[Episode]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(ep.to_json() + "\n")
            n += 1
    return n


def read_pool(path: Path) -> Iterator[Episode]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield Episode.from_dict(json.loads(line))


def group_by_prompt(episodes: Iterable[Episode]) -> dict[int, List[Episode]]:
    groups: dict[int, List[Episode]] = {}
    for ep in episodes:
        groups.setdefault(ep.jsonl_idx, []).append(ep)
    return groups


def group_by_scene(episodes: Iterable[Episode]) -> dict[str, List[Episode]]:
    groups: dict[str, List[Episode]] = {}
    for ep in episodes:
        groups.setdefault(ep.scene_id, []).append(ep)
    return groups


__all__ = [
    "Episode", "Pose6", "Turn", "group_by_prompt", "parse_answer", "parse_pose_text",
    "normalize_prefix", "read_pool", "remap_path", "sections_of", "split_response", "write_pool",
]
