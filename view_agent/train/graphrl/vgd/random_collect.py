"""Random-action exploration episodes (the random-graph ablation's collection policy).

Same environment, data rows, turn budget and per-turn action limit as the RL rollouts
(``RecordingScanNetIVP`` on the training jsonl, rendered by the same service); only the
policy differs: every turn draws ``k ~ U{min_actions..max_actions}`` actions uniformly from
the env's own action vocabulary (the default action space, no roll), for ``max_turns - 1`` turns, then
answers with the current pose. Episodes are written in the trajectories schema with
``policy: random``, so the graph code is shared with the main method.

    python -m view_agent.train.graphrl.vgd.random_collect --config <exp>/resolved_config.yaml \
        --iteration 0 --out <exp>/trajectories/random_iter0 [--episodes 7680] [--concurrency 64]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from view_agent.train.graphrl.vgd.conversation import ResponseStyle, env_config_from, import_object

RECORD_CLASS = "view_agent.train.graphrl.vgd.record_env.RecordingScanNetIVP"


def episode_rows(n_rows: int, n_episodes: int, seed: int) -> List[int]:
    """Row indices: whole shuffled passes over the rows (like RL epochs), cut to n."""
    rng = random.Random(seed)
    out: List[int] = []
    while len(out) < n_episodes:
        perm = list(range(n_rows))
        rng.shuffle(perm)
        out.extend(perm)
    return out[:n_episodes]


async def random_episode(env, row: int, rng: random.Random, min_a: int, max_a: int,
                         style: ResponseStyle) -> Dict[str, Any]:
    """One random-policy episode on a live env: ``max_turns - 1`` turns of 1-4 uniformly drawn
    navigation actions, then ``answer`` at the current pose (the record is written on done)."""
    try:
        await env.reset(row)
        await env.system_prompt()
        vocab = [a for a in env._action_only_allowed if a not in ("submit", "answer")]
        turns = int(env.max_turns)
        done = False
        info: Dict[str, Any] = {}
        for _ in range(turns - 1):
            acts = [rng.choice(vocab) for _ in range(rng.randint(min_a, max_a))]
            _obs, _r, done, info = await env.step(f"<think>random exploration</think><action>{'|'.join(acts)}</action>")
            if done:
                break
        if not done:
            _obs, _r, done, info = await env.step(style.answer([float(x) for x in env.current_pose6()]))
        return {"row": row, "ok": True, "success": bool(info.get("success"))}
    except Exception as exc:  # noqa: BLE001
        return {"row": row, "ok": False, "error": repr(exc)}


async def collect(cfg: Dict[str, Any], out_dir: Path, tag: str, n_episodes: int, seed: int, concurrency: int = 64,
                  min_actions: int = 1, max_actions: int = 4, record_class: str = RECORD_CLASS,
                  max_retries: int = 3, retry_wait_s: float = 15.0) -> Dict[str, Any]:
    """``concurrency`` workers, each with ONE long-lived env (one render client and TLS session
    for its lifetime, as the render service asks); a failed episode (service down) recreates the
    worker's env after a back-off and retries the row. A failed attempt still leaves its
    partial record: valid exploration up to the failure, under its own episode uid."""
    env_cls = import_object(record_class)
    data = cfg.get("data") or {}
    # one process on the driver node writing its own files; a write failure fails the episode (retried)
    env_cfg = env_config_from(cfg, record={"dir": str(out_dir.parent), "tag": out_dir.name, "policy": "random",
                                           "frames_dir": str(out_dir.parent / "frames"), "sink": "direct",
                                           "strict": True})
    n_rows = sum(1 for line in open(data["train_jsonl"], encoding="utf-8") if line.strip())
    rows = episode_rows(n_rows, n_episodes, seed)
    queue: "asyncio.Queue" = asyncio.Queue()
    for item in enumerate(rows):
        queue.put_nowait(item)
    style = ResponseStyle()
    t0 = time.time()
    results: List[Dict[str, Any]] = []

    async def worker() -> None:
        env = env_cls(env_config=env_cfg)
        try:
            while True:
                try:
                    i, row = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                for attempt in range(max_retries + 1):
                    rng = random.Random(seed * 1_000_003 + i + 7919 * attempt)
                    r = await random_episode(env, row, rng, min_actions, max_actions, style)
                    if r["ok"]:
                        break
                    await env.close()                      # flushes the partial record
                    await asyncio.sleep(retry_wait_s * (attempt + 1))
                    env = env_cls(env_config=env_cfg)
                r["attempts"] = attempt + 1
                results.append(r)
                if len(results) % 500 == 0:
                    print(f"[random_collect] {len(results)}/{len(rows)} episodes, {time.time() - t0:.0f}s", flush=True)
        finally:
            await env.close()

    await asyncio.gather(*(worker() for _ in range(max(1, min(concurrency, len(rows))))))
    bad = [r for r in results if not r["ok"]]
    summary = {"tag": tag, "episodes": len(results), "failed": len(bad), "successes": sum(r.get("success", False) for r in results),
               "seconds": round(time.time() - t0, 1), "first_errors": [r["error"] for r in bad[:5]]}
    (out_dir / "collect_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--iteration", type=int, required=True)
    ap.add_argument("--out", required=True, help="trajectory dir for this round (its name is the tag)")
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=None)
    args = ap.parse_args()
    import yaml

    cfg = yaml.safe_load(Path(args.config).read_text())
    rc = ((cfg.get("distill") or {}).get("random_collect") or {})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n = args.episodes or int(rc.get("episodes_per_iter", 7680))
    # the recording env of the experiment's environment (env.record_class; default the ScanNet one)
    record_class = (cfg.get("env") or {}).get("record_class") or RECORD_CLASS
    s = asyncio.run(collect(cfg, out, out.name, n, int(rc.get("seed", 1234)) + args.iteration,
                            args.concurrency or int(rc.get("concurrency", 64)),
                            int(rc.get("min_actions", 1)), int(rc.get("max_actions", 4)), record_class=record_class))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
