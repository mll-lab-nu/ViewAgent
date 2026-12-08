"""Ground-truth planning demonstrations: the SFT data of the SFT -> RL baseline (variant ``ground_truth``).

    python -m view_agent.train.graphrl.vgd.sft_build --config <exp>/config.yaml --iteration 0 --out <exp>/iter_000/sft_data

(``sft_build`` hands a ``ground_truth`` config to ``build_ground_truth_dataset``.)

One demonstration per IVP training pair. The training environment itself -- the experiment's env class and
``env.config``, with the render service of the RL stages -- runs the pair's ground-truth action sequence
(``gt_action_seq``) as a scripted policy:

- ``env.reset(row)`` on the training jsonl gives the system prompt and the first user message: the text and images
  an RL or evaluation episode of that pair starts with (the row itself, no synthetic row);
- the actions are split into ``min(n, max_move_turns)`` move turns (default 5, the longest planning path of the main
  method's demonstrations), as evenly as possible, earlier turns taking the extra action (``split_turns``; 1-2
  actions per turn for the 2-10 actions of the ScanNet rows). Each move turn is ``ResponseStyle.move``, the main
  method's planning-demonstration template, and its observation is the env's own render of the reached pose;
- a final turn submits the reached pose (``ResponseStyle.answer``, the same template). The env grades it; a pair whose
  demonstration does not end in a success is left out and counted (none of the 3,419 ScanNet training pairs: their
  sequences replay exactly to the target pose).

The demonstrations form one LLaMA-Factory dataset, ``ground_truth_planning`` (``sft_data.LFDatasetWriter``: the three
reset images by their corpus files, the rendered observations as written by the env). No view-difference tasks and no
graph: the ground truth is the only source of supervision. Only training rows are read (``data.train_jsonl``).
"""
from __future__ import annotations

import asyncio
import json
import math
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from view_agent.train.graphrl.vgd.conversation import (
    ACTION_LETTER, DEFAULT_ENV_CLASS, Conversation, ResponseStyle, effective_env_config, env_config_from,
    import_object, run_sync,
)

DATASET_NAME = "ground_truth_planning"
LETTER_ACTION = {v: k for k, v in ACTION_LETTER.items()}


@dataclass
class GroundTruthConfig:
    max_move_turns: int = 5          # the main method's planning demos have 3-5 move turns (paths of 3-5 edges)
    limit: Optional[int] = None      # the first `limit` training rows only (a smoke run); None = every row
    concurrency: int = 16            # env instances building demonstrations at once (render-service bound)
    retries: int = 2                 # a row whose build raises (render service hiccup) is tried again

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "GroundTruthConfig":
        d = dict(d or {})
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


def split_turns(actions: Sequence[str], max_move_turns: int = 5, max_per_turn: int = 4,
                max_turns: int = 10) -> List[Tuple[str, ...]]:
    """``actions`` in order as ``min(n, max_move_turns)`` move turns of sizes differing by at most one, larger first
    (more turns only if a turn would exceed ``max_per_turn``). The answer takes one more turn, so the move turns
    must leave it room within ``max_turns``."""
    n = len(actions)
    if n == 0:
        return []
    m = max(min(n, max_move_turns), math.ceil(n / max_per_turn))
    if m + 1 > max_turns:
        raise ValueError(f"{n} actions need {m} move turns of <= {max_per_turn} actions plus the answer turn: "
                         f"more than the {max_turns}-turn budget")
    base, extra = divmod(n, m)
    out, i = [], 0
    for k in range(m):
        size = base + (1 if k < extra else 0)
        out.append(tuple(actions[i:i + size]))
        i += size
    return out


def row_actions(row: Dict[str, Any]) -> List[str]:
    """The row's ground-truth action sequence as action names (``gt_action_seq`` letters)."""
    seq = row.get("gt_action_seq")
    if seq is None:
        seq = (row.get("meta") or {}).get("gt_action_seq_letters")
    if not seq:
        raise ValueError(f"row {row.get('sample_id')} has no gt_action_seq")
    return [LETTER_ACTION[a] if a in LETTER_ACTION else a for a in seq]


class DemoFailed(RuntimeError):
    """The env did not accept the scripted turns, or the answer was not a success."""


async def demo_for_row(env, idx: int, row: Dict[str, Any], style: ResponseStyle, max_move_turns: int = 5,
                       max_per_turn: int = 4, max_turns: int = 10, reset_images: Optional[Sequence[Any]] = None
                       ) -> Conversation:
    """The demonstration of training row ``idx`` (``row`` = that line of the env's jsonl), run by ``env``."""
    obs, _info = await env.reset(idx)
    # after reset, as the concat harness reads it (the row's meta can change what the system prompt quotes)
    system = (await env.system_prompt())["obs_str"]
    reset_text = obs["obs_str"]
    if reset_text.count("<image>") != 3:
        raise DemoFailed(f"reset observation carries {reset_text.count('<image>')} images, expected 3")
    images: List[Any] = list(reset_images) if reset_images is not None else list(obs["multi_modal_input"]["<image>"])
    if len(images) != 3:
        raise DemoFailed(f"{len(images)} reset images, expected 3")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": reset_text}]
    groups = split_turns(row_actions(row), max_move_turns, max_per_turn, max_turns)
    for grp in groups:
        resp = style.move(grp)
        obs, _r, done, info = await env.step(resp)
        if done or not (isinstance(info, dict) and info.get("format_correct", True)) or info.get("error"):
            raise DemoFailed(f"move turn {list(grp)} not accepted: {info}")
        text = obs["obs_str"]
        frames = obs["multi_modal_input"]["<image>"]
        if text.count("<image>") != 1 or not frames:
            raise DemoFailed(f"turn observation without exactly one image: {text!r}")
        messages += [{"role": "assistant", "content": resp}, {"role": "user", "content": text}]
        images.append(frames[-1])
    final_pose = [float(x) for x in env.current_pose6()]
    resp = style.answer(final_pose)
    _obs, _r, done, info = await env.step(resp)
    if not (done and isinstance(info, dict) and info.get("success")):
        raise DemoFailed(f"answer at the reached pose was not a success: {info}")
    messages.append({"role": "assistant", "content": resp})
    return Conversation(messages, images, {
        "source": "ground_truth", "row": idx, "sample_id": row.get("sample_id"), "scene": row.get("scene_id"),
        "n_actions": sum(len(g) for g in groups), "n_move_turns": len(groups), "n_turns": len(groups) + 1,
        "turn_sizes": [len(g) for g in groups], "final_pose": final_pose,
    })


def reset_image_paths(row: Dict[str, Any], jsonl: Path, dataset_root: Optional[str]) -> List[str]:
    """The three reset images (target, initial, top-down: the order ``ProxyToolEnv._load_sample_views`` loads them
    and the reset text names them) as their corpus files, so the dataset links them instead of re-encoding."""
    from view_agent.envs._common.data import resolve_rel_image

    det = row.get("image_detail") or {}
    return [str(resolve_rel_image(jsonl, det[nm]["path"], dataset_root).resolve())
            for nm in ("target_view", "init_view", "top_down_view")]


async def build_demos(make_env: Callable[[], Any], rows: Sequence[Tuple[int, Dict[str, Any]]], style: ResponseStyle,
                      gcfg: GroundTruthConfig, max_turns: int = 10,
                      reset_images: Optional[Callable[[Dict[str, Any]], Sequence[Any]]] = None,
                      ) -> Tuple[List[Optional[Conversation]], Counter, List[Dict[str, Any]]]:
    """Demonstrations of ``rows`` ((row index, row) pairs), in order; None where a row failed."""
    out: List[Optional[Conversation]] = [None] * len(rows)
    stats: Counter = Counter()
    failures: List[Dict[str, Any]] = []
    queue: asyncio.Queue = asyncio.Queue()
    for k in range(len(rows)):
        queue.put_nowait(k)

    async def worker() -> None:
        env = make_env()
        try:
            while True:
                try:
                    k = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                idx, row = rows[k]
                last: Optional[str] = None
                for attempt in range(gcfg.retries + 1):
                    try:
                        out[k] = await demo_for_row(env, idx, row, style, gcfg.max_move_turns, max_turns=max_turns,
                                                    reset_images=reset_images(row) if reset_images else None)
                        stats["retried_ok" if attempt else "built"] += 1
                        break
                    except DemoFailed as exc:          # deterministic: no retry
                        last = f"DemoFailed: {exc}"
                        break
                    except Exception as exc:  # noqa: BLE001  (render service / transport: try again)
                        last = f"{type(exc).__name__}: {exc}"
                if out[k] is None:
                    stats["failed"] += 1
                    failures.append({"row": idx, "sample_id": row.get("sample_id"), "error": (last or "")[:500]})
        finally:
            close = getattr(env, "close", None)
            if close is not None:
                await close()

    await asyncio.gather(*(worker() for _ in range(max(1, min(gcfg.concurrency, len(rows))))))
    return out, stats, failures


def read_rows(jsonl: Path, limit: Optional[int] = None) -> List[Tuple[int, Dict[str, Any]]]:
    rows = []
    with open(jsonl, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if line.strip():
                rows.append((i, json.loads(line)))
    return rows if limit is None else rows[: int(limit)]


def build_ground_truth_dataset(cfg: Dict[str, Any], out_dir: Path, work_dir: Optional[Path] = None,
                               make_env: Optional[Callable[[], Any]] = None) -> Dict[str, Any]:
    """The ``ground_truth`` variant's SFT dataset in ``out_dir`` (``dataset_info.json``, ``ground_truth_planning.json``,
    images, ``stats.json``). ``make_env`` (tests) replaces the training env with the render service."""
    from view_agent.train.graphrl.vgd.sft_data import LFDatasetWriter

    t0 = time.time()
    dist = cfg.get("distill") or {}
    gens = list(dist.get("generators") or ["planning"])
    if gens != ["planning"]:
        raise ValueError(f"variant ground_truth builds planning demonstrations only; distill.generators is {gens}")
    gcfg = GroundTruthConfig.from_dict(dist.get("ground_truth"))
    data = cfg.get("data") or {}
    jsonl = Path(data["train_jsonl"])
    env_class = (cfg.get("env") or {}).get("class", DEFAULT_ENV_CLASS)
    env_cfg = env_config_from(cfg, jsonl=str(jsonl))   # the RL stages' env config: env.config + data + render service
    for k in ("vgd_record", "frame_cache", "frame_cache_max_gb", "state_reward"):
        env_cfg.pop(k, None)
    eff = effective_env_config(env_cfg)
    max_turns = int(eff.get("max_turns", 10))
    image_size = eff.get("image_size", [256, 256])
    style = ResponseStyle(think=str(dist.get("think", "template")))
    if make_env is None:
        cls = import_object(env_class)

        def make_env():
            return cls(env_config=dict(env_cfg))

    rows = read_rows(jsonl, gcfg.limit)
    convs, st, failures = run_sync(build_demos(
        make_env, rows, style, gcfg, max_turns=max_turns,
        reset_images=lambda r: reset_image_paths(r, jsonl, data.get("dataset_root"))))
    out_dir = Path(out_dir)
    writer = LFDatasetWriter(out_dir, image_size)
    turns, sizes, n_act = Counter(), Counter(), Counter()
    for c in convs:
        if c is None:
            continue
        writer.add(DATASET_NAME, c)
        turns[c.meta["n_turns"]] += 1
        n_act[c.meta["n_actions"]] += 1
        for s in c.meta["turn_sizes"]:
            sizes[s] += 1
    stats: Dict[str, Any] = {
        "variant": "ground_truth", "iteration": 0, "generators": gens, "train_jsonl": str(jsonl),
        "rows": len(rows), "demonstrations": sum(c is not None for c in convs), "failed": int(st.get("failed", 0)),
        "retried_ok": int(st.get("retried_ok", 0)), "failures": failures[:50],
        "config": vars(gcfg), "max_turns": max_turns, "think": style.think,
        "assistant_turns_hist": dict(sorted(turns.items())), "actions_per_move_turn_hist": dict(sorted(sizes.items())),
        "actions_per_demo_hist": dict(sorted(n_act.items())),
    }
    stats.update(writer.write(stats))
    stats["seconds"] = round(time.time() - t0, 1)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=1, default=str))
    if failures:
        (out_dir / "failures.jsonl").write_text("".join(json.dumps(f) + "\n" for f in failures))
    return stats


__all__ = ["DATASET_NAME", "DemoFailed", "GroundTruthConfig", "build_demos", "build_ground_truth_dataset",
           "demo_for_row", "read_rows", "reset_image_paths", "row_actions", "split_turns"]
