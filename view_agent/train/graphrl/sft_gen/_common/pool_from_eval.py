"""Build a trajectory pool from a VAGEN evaluation dump (what ``collect/run_d0.sh`` writes).

    python -m view_agent.train.graphrl.sft_gen._common.pool_from_eval \
        --dump exps/collect/d0_scannet_half_pass8/scannet \
        --jsonl data/viewagent15k_scannet/interactive_view_planning_train.jsonl \
        --policy-version d0 --out exps/pools/d0_scannet.jsonl

One rollout folder = one episode: ``metrics.json`` carries the per-turn ``infos`` (the
environment's ``current_pose`` after each turn, success, errors), ``sft.json`` one sample
per conversation the harness opened (one per turn under ``ivp_history``, plus a re-ask
when a reply came back empty -- the last sample of a turn wins). Images are referenced
by absolute path; nothing is copied.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np

from view_agent.envs._common.geometry import c2w_extrinsic_to_se3
from view_agent.train.graphrl.sft_gen._common.nav import apply_actions, poses_close
from view_agent.train.graphrl.sft_gen._common.pool import (
    Episode, Turn, normalize_prefix, parse_answer, parse_pose_text, split_response, write_pool,
)

_TURNS_USED_RE = re.compile(r"turns used:\s*(\d+)/(\d+)")
NORMAL_FINISH = {"done", "max_turns", "no_room"}


class RowMismatch(ValueError):
    """The rollout's sample is not the row the jsonl holds at its index (renumbered corpus)."""


def _load_rows(jsonl: Path) -> List[dict]:
    return [json.loads(line) for line in open(jsonl, encoding="utf-8")]


def _current_pose_from_text(text: str) -> Optional[List[float]]:
    """The CURRENT VIEW pose printed in the user message (the last pose line)."""
    tail = text.split("CURRENT VIEW", 1)[1] if "CURRENT VIEW" in text else text
    return parse_pose_text(tail)


_ROWS_INDEX: Dict[int, Dict[str, tuple]] = {}


def _rows_by_sample_id(rows: List[dict]) -> Dict[str, tuple]:
    idx = _ROWS_INDEX.get(id(rows))
    if idx is None:
        idx = {r["sample_id"]: (i, r) for i, r in enumerate(rows)}
        _ROWS_INDEX[id(rows)] = idx
    return idx


def target_pose_of(row: dict) -> List[float]:
    """The target view's 6-DoF c2w pose from the row's extrinsics (``gt_answer`` is a
    6-vector in some corpora and a ``{"pose_c2w": 4x4}`` dict in others)."""
    c2w = row["image_detail"]["target_view"]["c2w_extrinsics"]
    return [float(x) for x in c2w_extrinsic_to_se3(np.asarray(c2w, dtype=np.float64), degrees=True)]


def episode_from_folder(folder: Path, rows: List[dict], policy_version: str) -> Optional[Episode]:
    metrics_path, sft_path = folder / "metrics.json", folder / "sft.json"
    if not metrics_path.is_file() or not sft_path.is_file():
        return None
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if metrics.get("finish_reason") not in NORMAL_FINISH:
        return None
    infos: List[dict] = metrics.get("infos") or []
    if not infos or "current_pose" not in infos[0]:
        return None
    reset_info, step_infos = infos[0], infos[1:]
    rewards: List[float] = list(metrics.get("rewards") or [])
    # The row is the prompt. Prefer the sample id the environment recorded (a corpus can be
    # renumbered between the run and now); the recorded jsonl_idx is the fallback.
    meta_sid = (reset_info.get("rollout_metadata") or {}).get("sample_id") or reset_info.get("sample_id")
    by_sid = _rows_by_sample_id(rows)
    if meta_sid in by_sid:
        jsonl_idx, row = by_sid[meta_sid]
    else:
        jsonl_idx = int(reset_info.get("jsonl_idx", metrics.get("seed", -1) % max(1, len(rows))))
        row = rows[jsonl_idx]
        if meta_sid and row.get("sample_id") != meta_sid:
            raise RowMismatch(f"{folder.name}: rollout sample {meta_sid} is not in the jsonl and row {jsonl_idx} "
                              f"is {row.get('sample_id')}; the run used "
                              f"{metrics.get('env_config', {}).get('jsonl_path')}")
    samples = json.loads(sft_path.read_text(encoding="utf-8"))
    hidden = _hidden_reasoning(folder)          # one entry per model call, in the order the calls were made

    # One sample per turn: key them by the "turns used: k/N" line (turn = k + 1); a
    # re-asked turn appears twice and the later sample is the one that was answered.
    by_turn: Dict[int, dict] = {}
    for i, smp in enumerate(samples):
        user = next((m for m in smp["messages"] if m["role"] == "user"), None)
        if user is None:
            continue
        m = _TURNS_USED_RE.search(user["content"])
        turn = int(m.group(1)) + 1 if m else len(by_turn) + 1
        smp = dict(smp); smp["_hidden"] = hidden[i] if i < len(hidden) else ""
        by_turn[turn] = smp

    turns: List[Turn] = []
    for k in sorted(by_turn):
        smp = by_turn[k]
        user = next(m for m in smp["messages"] if m["role"] == "user")
        assistant = next((m for m in smp["messages"] if m["role"] == "assistant"), None)
        reply = assistant["content"] if assistant else ""
        think, answer = split_response(reply)
        think = normalize_prefix(think)
        actions, submit = parse_answer(answer)
        # Poses come from the environment's per-step info (exact floats); the text the
        # model saw prints 4 decimals, and replaying from a rounded pose drifts off the
        # lattice key. The text is only a fallback for a dump without infos.
        prev_info = step_infos[k - 2] if k >= 2 else reset_info
        pose_before = prev_info.get("current_pose") or _current_pose_from_text(user["content"])
        info = step_infos[k - 1] if k - 1 < len(step_infos) else {}
        pose_after = info.get("current_pose")
        images = [str((folder / p).resolve()) for p in smp.get("images", [])]
        if pose_before is None or len(images) < 3:
            continue
        # A navigation turn "executed" when replaying its actions from the pose before
        # lands on the pose the environment reports after it: a rejected batch is rolled
        # back (pose unchanged) and a partially valid one never happens (atomic batches).
        submitted_now = bool(info.get("submitted")) and submit is not None
        ok = submitted_now
        if actions and pose_after is not None and not submitted_now:
            try:
                ok = poses_close(apply_actions(pose_before, actions), pose_after)
            except ValueError:      # an action name the manipulator does not know
                ok = False
        turns.append(Turn(
            turn=k, pose_before=pose_before, pose_after=pose_after if ok else None,
            think=think, answer=answer, actions=actions if ok and not submitted_now else [],
            submit=submit if submitted_now else None, ok=ok,
            reward=float(rewards[k - 1]) if k - 1 < len(rewards) else 0.0,
            image_target=images[0], image_topdown=images[1], image_current=images[-1],
            hidden_reasoning=smp.get("_hidden", ""),
        ))
    last = step_infos[-1] if step_infos else {}
    return Episode(
        episode_id=str(metrics.get("rollout_id") or folder.name),
        source=str(folder.resolve()),
        scene_id=str(reset_info.get("scene_id") or row.get("scene_id")),
        sample_id=str(reset_info.get("sample_id") or row.get("sample_id")),
        jsonl_idx=jsonl_idx,
        seed=int(metrics.get("seed", -1)),
        model=str(metrics.get("model") or ""),
        policy_version=policy_version,
        success=bool(metrics.get("success")),
        finish_reason=str(metrics.get("finish_reason")),
        submitted=bool(last.get("submitted")),
        pos_err_m=last.get("pos_err_m"),
        ang_err_deg=last.get("ang_err_deg"),
        init_pose=list(reset_info["current_pose"]),
        target_pose=target_pose_of(row),
        gt_action_seq=list(row.get("gt_action_seq") or reset_info.get("gt_action_seq") or []),
        turns=turns,
    )


def _hidden_reasoning(folder: Path) -> List[str]:
    """Per call: the thinking an API returned outside the content, from raw_responses.json.
    OpenRouter chat completions: ``message.reasoning`` (or ``reasoning_details[*].text``);
    OpenAI/Azure Responses: the ``reasoning`` output items' ``summary[*].text``. "" when absent."""
    p = folder / "raw_responses.json"
    if not p.is_file():
        return []
    try:
        convs = json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return []
    out: List[str] = []
    for conv in convs or []:
        for raw in conv or []:
            text = ""
            if isinstance(raw, dict):
                msg = ((raw.get("choices") or [{}])[0].get("message") or {}) if raw.get("choices") else {}
                if msg.get("reasoning"):
                    text = str(msg["reasoning"])
                elif msg.get("reasoning_details"):
                    text = "\n".join(str(d.get("text") or d.get("summary") or "") for d in msg["reasoning_details"] if isinstance(d, dict))
                elif raw.get("output"):
                    parts = []
                    for item in raw["output"]:
                        if isinstance(item, dict) and item.get("type") == "reasoning":
                            parts += [str(x.get("text") or "") for x in (item.get("summary") or []) if isinstance(x, dict)]
                    text = "\n".join(parts)
            out.append(text.strip())
    return out


def iter_rollout_folders(dump: Path) -> Iterator[Path]:
    for tag in sorted(dump.glob("tag_*")):
        for folder in sorted(p for p in tag.iterdir() if p.is_dir()):
            yield folder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True, help="<dump_dir>/scannet holding tag_*/ folders")
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--policy-version", default="d0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = _load_rows(Path(args.jsonl))
    episodes, skipped, mismatched = [], 0, 0
    first_mismatch = None
    for folder in iter_rollout_folders(Path(args.dump)):
        try:
            ep = episode_from_folder(folder, rows, args.policy_version)
        except RowMismatch as e:
            mismatched += 1
            first_mismatch = first_mismatch or str(e)
            continue
        if ep is None:
            skipped += 1
            continue
        episodes.append(ep)
    if mismatched:
        print(f"WARNING: {mismatched} rollouts do not match the jsonl rows and were dropped; e.g. {first_mismatch}")
    n = write_pool(Path(args.out), episodes)
    prompts = len({e.jsonl_idx for e in episodes})
    succ = sum(e.success for e in episodes)
    print(f"{args.out}: {n} episodes over {prompts} prompts, {succ} successes, {skipped} folders skipped")


if __name__ == "__main__":
    main()
