"""Episode records: what the RL rollouts (and the random collector) leave behind for the graph.

VAGEN's ``trainer.rollout_data_dir`` dump is decoded text without poses (and without
special tokens), so poses would have to be re-derived by parsing and replaying. Instead the
training environment itself (``record_env.RecordingScanNetIVP``) appends one JSON line per
finished episode with the exact camera poses, the executed actions, the frame it rendered
after every turn, the transcript text it produced and the outcome. Schema (``v`` = 1)::

    {"v": 1, "episode_uid": str, "tag": "iter0", "policy": "rl" | "random",
     "scene_id": str, "sample_id": str, "jsonl_idx": int, "jsonl_path": str, "max_turns": 10,
     "init":    {"pose": [6], "image": str},      # the dataset's initial view (first node)
     "target":  {"pose": [6], "image": str},
     "topdown": {"pose": [6], "image": str},
     "system_prompt": str, "reset_obs": str,
     "turns": [{"t": 1, "response": str, "ok": bool, "actions": [str], "error": str | null,
                "pose_before": [6], "pose_after": [6], "image": str | null, "obs": str,
                "submit": [6] | null, "done": bool, "format_correct": bool | null}, ...],
     "submitted": bool, "success": bool, "success_no_submit": bool,
     "pos_err_m": float | null, "ang_err_deg": float | null,
     "reward": float, "finish": "answer" | "done" | "open", "host": str, "pid": int, "time": float}

``actions`` are the navigation actions that actually executed in the turn, and ``image`` is
the frame rendered at ``pose_after`` (None when nothing was rendered). Under
``protocol: paper`` turns are atomic (a reply over the 4-action budget or with an
invalid action runs nothing). A reply ``a|b|answer(..)`` runs the moves and the env renders
the resulting view for its final observation -- the agent never sees it, but it is a true
frame of that pose and is recorded as the turn's image. Without atomic turns a reply can
also fail half way (earlier actions move, the failing one aborts, no render).

``observations(record)`` turns a record into the chain of observed views and the
transitions between consecutive ones that the graph consumes.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

SCHEMA_VERSION = 1


def append_record(path: Path, record: dict) -> None:
    """Append one record as a single line with one write (no torn lines between writers)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)


def trajectory_files(root: Path) -> List[Path]:
    root = Path(root)
    if root.is_file():
        return [root]
    if not root.is_dir():
        return []
    return sorted(p for p in root.rglob("*.jsonl") if p.is_file())


def read_records(path: Path, offset: int = 0) -> Tuple[List[dict], int]:
    """Complete records of ``path`` from byte ``offset`` on, and the offset after them.

    A trailing line without its newline is a write in progress: it is left for the next
    call. A corrupt complete line is skipped (and counted in ``read_records.bad``).
    """
    out: List[dict] = []
    with open(path, "rb") as fh:
        fh.seek(offset)
        data = fh.read()
    end = data.rfind(b"\n")
    if end < 0:
        return out, offset
    for raw in data[: end + 1].splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError:
            read_records.bad += 1
            continue
        if isinstance(rec, dict) and rec.get("episode_uid"):
            out.append(rec)
    return out, offset + end + 1


read_records.bad = 0  # type: ignore[attr-defined]


def iter_records(root: Path) -> Iterator[dict]:
    for f in trajectory_files(root):
        recs, _ = read_records(f)
        yield from recs


@dataclass
class Observation:
    """A view the agent actually saw: the initial view or the frame after a turn."""
    pose: List[float]
    image: Optional[str]
    turn: int                      # 0 = initial view


@dataclass
class Transition:
    src: Observation
    actions: Tuple[str, ...]
    dst: Observation


def resolve_path(p: Optional[str], base: Optional[Path]) -> Optional[str]:
    if not p:
        return None
    q = Path(p)
    if not q.is_absolute() and base is not None:
        q = base / q
    return str(q)


def observations(record: dict, base: Optional[Path] = None) -> Tuple[List[Observation], List[Transition]]:
    """Observed views and the transitions between consecutive observed views.

    A transition needs an observed source, executed actions and a rendered destination. A
    turn that moved the camera without rendering (failed half way) breaks the chain: the
    next turn starts from an unobserved pose, so it yields no transition. Pure format
    errors (nothing executed) leave the chain intact.
    """
    obs: List[Observation] = []
    trans: List[Transition] = []
    init = record.get("init") or {}
    if init.get("pose") is None:
        return obs, trans
    last: Optional[Observation] = Observation(list(map(float, init["pose"])), resolve_path(init.get("image"), base), 0)
    obs.append(last)
    for turn in record.get("turns") or []:
        actions = tuple(turn.get("actions") or ())
        image = resolve_path(turn.get("image"), base)
        pose_after = turn.get("pose_after")
        if not actions:
            continue                       # nothing moved (format error or a bare answer)
        if image is None or pose_after is None:
            last = None                    # moved but unobserved: chain broken
            continue
        cur = Observation(list(map(float, pose_after)), image, int(turn.get("t", len(obs))))
        obs.append(cur)
        if last is not None:
            trans.append(Transition(last, actions, cur))
        last = cur
    return obs, trans


def record_base_dir(path: Path) -> Path:
    """Relative image paths in a record are relative to the directory of its file."""
    return Path(path).resolve().parent


__all__ = [
    "Observation", "SCHEMA_VERSION", "Transition", "append_record", "iter_records", "observations",
    "read_records", "record_base_dir", "resolve_path", "trajectory_files",
]
