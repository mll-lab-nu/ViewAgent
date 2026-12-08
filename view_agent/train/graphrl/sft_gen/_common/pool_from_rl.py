"""Trajectory pool from a verl rollout dump (``trainer.rollout_data_dir/<step>.jsonl``).

The dump has no images and no poses: one line per conversation (= one turn under the
ivp_history harness) with the decoded prompt (``input``), the model reply (``output``), the
per-row score and VAGEN's identity columns (``episode_id``, ``turn_idx``, ``jsonl_idx``,
``scene_id``, ``sample_id``). Poses are recovered by replaying the parsed actions on the
lattice from the dataset row's initial pose, exactly as the environment did. Each turn's
current view points at the frame cache the environments wrote during the rollout
(``frame_cache.frame_path(frames, scene, pose_before)``; ``render_pool`` renders any that are
missing), target / top-down views at the dataset row's own files.

    python -m view_agent.train.graphrl.sft_gen._common.pool_from_rl --dump exps/rl/<run>/rollout_data \
        --jsonl data/viewagent15k_scannet/interactive_view_planning_train.jsonl \
        --policy-version rl_iter1 --out exps/pools/rl_iter1.jsonl [--steps 1-71]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from view_agent.envs._common.frame_cache import frame_path
from view_agent.envs._common.geometry import c2w_extrinsic_to_se3
from view_agent.train.graphrl.sft_gen._common.nav import apply_actions
from view_agent.train.graphrl.sft_gen._common.pool import Episode, Turn, parse_answer, split_response, write_pool

MAX_ACTIONS_PER_TURN = 4


def _pose_of(c2w) -> List[float]:
    return [float(x) for x in c2w_extrinsic_to_se3(np.asarray(c2w, dtype=np.float64), degrees=True)]


def _steps_in_range(name: str, steps: Optional[str]) -> bool:
    if not steps:
        return True
    lo, _, hi = steps.partition("-")
    n = int(Path(name).stem)
    return int(lo) <= n <= (int(hi) if hi else int(lo))


def system_prompt_from_input(text: str) -> str:
    """System prompt from a dump row's decoded ``input`` (chat template rendered without
    special tokens: ``system\n<system>\nuser\n<user>\nassistant\n``)."""
    if not text.startswith("system\n"):
        return ""
    body = text[len("system\n"):]
    end = body.find("\nuser\n")
    return body[:end] if end >= 0 else ""


def _rel(path: Path, root: Path) -> str:
    """Path relative to the repo root when inside it (LLaMA-Factory resolves against media_dir = root)."""
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def episodes_from_dump(dump: Path, rows: List[dict], policy_version: str, steps: Optional[str] = None,
                       max_turns: int = 10, frames: Optional[Path] = None, jsonl_dir: Optional[Path] = None,
                       root: Optional[Path] = None) -> List[Episode]:
    lines: Dict[str, List[dict]] = collections.defaultdict(list)
    for f in sorted(dump.glob("*.jsonl"), key=lambda p: int(p.stem) if p.stem.isdigit() else -1):
        if not _steps_in_range(f.name, steps):
            continue
        with f.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    d = json.loads(line)
                    lines[str(d.get("episode_id"))].append(d)
    out: List[Episode] = []
    skipped = collections.Counter()
    # The dump has no sft.json (the eval dumps do); keep the system prompt the rollouts were
    # collected with beside the dump so the builders can read it (encode.system_prompt_of).
    for turns_raw in lines.values():
        text = system_prompt_from_input(turns_raw[0].get("input") or "")
        if text:
            (dump / "system_prompt.txt").write_text(text, encoding="utf-8")
            break
    for eid, turns_raw in lines.items():
        turns_raw.sort(key=lambda d: int(d.get("turn_idx", 0)))
        first = turns_raw[0]
        idx = first.get("jsonl_idx")
        if idx is None:
            skipped["no_jsonl_idx"] += 1
            continue
        row = rows[int(idx)]
        init_pose = _pose_of(row["image_detail"]["init_view"]["c2w_extrinsics"])
        target_pose = _pose_of(row["image_detail"]["target_view"]["c2w_extrinsics"])
        pose = list(init_pose)
        turns: List[Turn] = []
        submitted = False
        success = False
        target_img = topdown_img = ""
        if jsonl_dir is not None:
            target_img = str(jsonl_dir / row["image_detail"]["target_view"]["path"])
            topdown_img = str(jsonl_dir / row["image_detail"]["top_down_view"]["path"])
        scene = str(first.get("scene_id", row.get("scene_id")))
        for j, d in enumerate(turns_raw):
            text = d.get("output") or ""
            prefix, answer = split_response(text)
            actions, submit = parse_answer(answer)
            ok = bool(actions) and len(actions) <= MAX_ACTIONS_PER_TURN and submit is None
            pose_after: Optional[List[float]] = None
            if ok:
                try:
                    pose_after = apply_actions(pose, actions)
                except Exception:
                    ok, pose_after = False, None
            if submit is not None:
                submitted = True
            cur_img = _rel(frame_path(frames, scene, pose), root or Path(".")) if frames is not None else ""
            turns.append(Turn(turn=j + 1, pose_before=list(pose), pose_after=pose_after, think=prefix, answer=answer,
                              actions=list(actions) if ok else [], submit=submit, ok=ok,
                              reward=float(d.get("score") or 0.0), image_target=target_img, image_topdown=topdown_img,
                              image_current=cur_img))
            if ok and pose_after is not None:
                pose = pose_after
            if submit is not None:
                break
        last = turns_raw[-1]
        succ = last.get("success")
        if succ is None:
            succ = last.get("traj_success")
        success = bool(succ) if succ is not None else float(last.get("score") or 0.0) >= 1.0
        out.append(Episode(
            episode_id=eid, source=str(dump), scene_id=scene,
            sample_id=str(first.get("sample_id", row.get("sample_id"))), jsonl_idx=int(idx),
            seed=int(first.get("traj_idx", 0) or 0), model="rl", policy_version=policy_version,
            success=success, finish_reason="done" if submitted else ("max_turns" if len(turns) >= max_turns else "other"),
            submitted=submitted, pos_err_m=None, ang_err_deg=None, init_pose=init_pose, target_pose=target_pose,
            gt_action_seq=list(row.get("gt_action_seq") or []), turns=turns))
    if skipped:
        print("skipped:", dict(skipped))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--policy-version", default="rl")
    ap.add_argument("--steps", default=None, help="inclusive step range, e.g. 1-71")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default=None,
                    help="frame cache the environments wrote (default $VIEWAGENT_FRAME_CACHE or <root>/exps/rl/frames)")
    ap.add_argument("--root", default=".", help="repo root (frame paths are written relative to it)")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    frames = Path(args.frames or root / "exps" / "rl" / "frames")
    rows = [json.loads(l) for l in open(args.jsonl, encoding="utf-8")]
    eps = episodes_from_dump(Path(args.dump), rows, args.policy_version, args.steps,
                             frames=frames, jsonl_dir=Path(args.jsonl).resolve().parent, root=root)
    n = write_pool(Path(args.out), eps)
    prompts = len({e.jsonl_idx for e in eps})
    views = {t.image_current for e in eps for t in e.turns}
    cached = sum(1 for v in views if (root / v).is_file() or Path(v).is_file())
    print(f"{args.out}: {n} episodes over {prompts} prompts, {sum(e.success for e in eps)} successes, "
          f"{sum(e.submitted for e in eps)} submitted; {sum(len(e.turns) for e in eps)} turns -> "
          f"{len(views)} unique views, {cached} already in {frames}")


if __name__ == "__main__":
    main()
