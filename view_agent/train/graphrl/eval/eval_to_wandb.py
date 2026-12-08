"""Push eval-harness pass@k results (eval_pass8.sh summaries) to Weights & Biases.

The training runs log verl's own validation (``val-aux/.../traj_success``), which is not the
metric of record; every checkpoint is scored offline by ``eval_pass8.sh`` (560 eval prompts x 8
samples, strict success), whose summary line looks like

    <name>  <eps>  <p@1 incl>  <p@1 strict> | <prompts> <p@8 incl> <p@8 strict>  <short>%(n) / <medium>%(n) / <long>%(n)

This reads those lines from the eval logs and writes one wandb run per model (``eval_<name>``,
summary metrics) plus a board run holding a table of all of them.

    python -m view_agent.train.graphrl.eval.eval_to_wandb ~/eval_one_*.log --board eval_pass8_board
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

_ROW = re.compile(r"^(\S+)\s+(\d+)\s+([\d.]+)%\s+([\d.]+)%\s+\|\s+(\d+)\s+([\d.]+)%\s+([\d.]+)%\s+"
                  r"([\d.]+)%\((\d+)\)\s*/\s*([\d.]+)%\((\d+)\)\s*/\s*([\d.]+)%\((\d+)\)")


def rows_from_logs(paths):
    out = {}
    for p in paths:
        for line in Path(p).open(encoding="utf-8", errors="replace"):
            m = _ROW.match(line.strip())
            if m:
                g = m.groups()
                out[g[0]] = {"model": g[0], "episodes": int(g[1]), "pass@1": float(g[3]), "pass@8": float(g[6]),
                             "prompts8": int(g[4]), "short": float(g[7]), "n_short": int(g[8]),
                             "medium": float(g[9]), "n_medium": int(g[10]), "long": float(g[11]), "n_long": int(g[12]),
                             "log": str(p)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--project", default="viewagent", help="wandb project (the scripts pass WANDB_PROJECT from .env)")
    ap.add_argument("--board", default="eval_pass8_board", help="run name for the table of all models")
    ap.add_argument("--no-per-model", action="store_true")
    ap.add_argument("--stage", default=None, help="json {model: stage label} to attach")
    args = ap.parse_args()
    import json
    import wandb
    rows = rows_from_logs(args.logs)
    stages = json.loads(args.stage) if args.stage else {}
    if not rows:
        raise SystemExit("no summary rows found")
    if not args.no_per_model:
        for name, r in rows.items():
            run = wandb.init(project=args.project, name=f"eval_{name}", job_type="eval", reinit=True, tags=["eval_pass8", "strict"],
                             config={"model": name, "stage": stages.get(name, ""), "eval_split": "560 x 8", "rule": "pos<0.5m & rot<30deg"})
            run.summary.update({k: v for k, v in r.items() if k not in ("model", "log")})
            run.finish()
    cols = ["model", "stage", "pass@1", "pass@8", "short", "medium", "long", "episodes", "n_short", "n_medium", "n_long"]
    table = wandb.Table(columns=cols)
    for name, r in sorted(rows.items(), key=lambda kv: -kv[1]["pass@8"]):
        table.add_data(name, stages.get(name, ""), r["pass@1"], r["pass@8"], r["short"], r["medium"], r["long"],
                       r["episodes"], r["n_short"], r["n_medium"], r["n_long"])
    run = wandb.init(project=args.project, name=args.board, job_type="eval", reinit=True, tags=["eval_pass8", "board"])
    run.log({"eval_pass8": table})
    for name, r in rows.items():
        run.summary[f"pass@8/{name}"] = r["pass@8"]
    run.finish()
    print(f"{len(rows)} models -> {run.url}")


if __name__ == "__main__":
    main()
