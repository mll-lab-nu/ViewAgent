"""Push the metrics of a finished run's console log to Weights & Biases.

Runs before wandb was enabled (loop round 1, epochs 1-2) only have the verl console logger's
lines ``step:N - key:value - key:value ...``; LLaMA-Factory writes ``trainer_log.jsonl``.
Both are replayed into a wandb run with the same step axis as a live run would have had.

    python -m view_agent.train.graphrl.eval.console_to_wandb --verl ~/epoch1.log --name rl_graph_near_miss_epoch_1
    python -m view_agent.train.graphrl.eval.console_to_wandb --lf ~/runs/scene_near_miss_e1 --name sft_scene_near_miss_e1
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

_NUM = re.compile(r"^(?:np\.(?:float|int)\d*\()?(-?[0-9.]+(?:e-?\d+)?)\)?$")
_STEP = re.compile(r"(?:^|\s)step:(\d+) - (.*)$")


def _val(text: str):
    m = _NUM.match(text.strip())
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def verl_steps(log: Path):
    """(step, {metric: value}) for every ``step:N - ...`` line (the last line per step wins)."""
    out: dict[int, dict] = {}
    for line in log.open(encoding="utf-8", errors="replace"):
        line = re.sub(r"\x1b\[[0-9;]*m", "", line)          # strip ray colour codes
        m = _STEP.search(line)
        if not m:
            continue
        step = int(m.group(1))
        metrics = {}
        for part in m.group(2).split(" - "):
            if ":" not in part:
                continue
            k, v = part.rsplit(":", 1)
            k = k.strip()
            fv = _val(v)
            if fv is not None and k and not k.startswith("step"):
                metrics[k] = fv
        if metrics:
            out.setdefault(step, {}).update(metrics)
    return sorted(out.items())


def lf_steps(run_dir: Path):
    f = run_dir / "trainer_log.jsonl"
    for line in f.open(encoding="utf-8"):
        d = json.loads(line)
        step = int(d.get("current_steps", 0))
        yield step, {k: float(v) for k, v in d.items() if isinstance(v, (int, float)) and k != "current_steps"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verl", help="verl console log (epochN.log / run.log)")
    ap.add_argument("--lf", help="LLaMA-Factory output dir with trainer_log.jsonl")
    ap.add_argument("--name", required=True, help="wandb run name, e.g. rl_graph_near_miss_epoch_1")
    ap.add_argument("--project", default="viewagent", help="wandb project (the scripts pass WANDB_PROJECT from .env)")
    ap.add_argument("--note", default="replayed from the console log after the run")
    ap.add_argument("--config", default=None, help="json string of config values to attach")
    args = ap.parse_args()
    import wandb
    rows = verl_steps(Path(args.verl)) if args.verl else list(lf_steps(Path(args.lf)))
    if not rows:
        raise SystemExit("no metrics found")
    run = wandb.init(project=args.project, name=args.name, notes=args.note, reinit=True,
                     config=json.loads(args.config) if args.config else None, tags=["replayed"])
    for step, metrics in rows:
        run.log(metrics, step=step)
    run.summary["replayed_steps"] = len(rows)
    run.finish()
    print(f"{args.name}: {len(rows)} steps -> {run.url}")


if __name__ == "__main__":
    main()
