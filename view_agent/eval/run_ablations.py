"""Run the ablation tables: turn budget, reasoning effort, continuous actions.

Each is the main table's IVP setting changed in one place, over the same rows, so
the comparison is against the main table rather than against a separate baseline:

  budget     the main table runs 10 turns; this adds 20 and 30
  effort     the main table runs reasoning effort "low"; this adds medium and high
  continuous the action space takes a magnitude -- move_forward(1.3) rather than a
             fixed 0.5 m step -- through the *_ivp_continuous environments

Only IVP is affected: P2V and V2P are single-turn, spend no hidden thinking worth
varying, and do not move a camera.

    python -m view_agent.eval.run_ablations --table budget --dry_run
    python -m view_agent.eval.run_ablations --table effort
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

from view_agent.eval.build_corpus import CORPUS_DIR, TASK_STEM
from view_agent.eval.run_all import CONCURRENCY, MODELS, TASK_INDEX, done_in, rows_in

#: The three OpenRouter models every ablation covers.
ABLATION_MODELS = ["google_gemini-3.8-flash", "meta_muse-spark-1.3-contributor",
                   "z-ai_glm-5.3-flash"]
#: gpt-6 belongs in every arm eventually -- it is the only model that solves IVP at
#: all, so whether more turns, more thinking or a finer action space help is a
#: question only it can answer -- but it is a second pass for budget and effort,
#: where the three cheaper models already show the shape. Add it with --with-gpt6.
CONTINUOUS_MODELS = ABLATION_MODELS + ["azure_gpt-6-astra"]


#: Endings that mean the episode never got an attempt at all, so it is work still to
#: do. Running out of output budget is NOT one of them: the budget is the same in
#: every arm, and spending it on thinking with nothing to show is a result.
UNSCORED = {"error", "env_error"}


def models_for(table: str, with_gpt6: bool = False) -> list:
    if table == "continuous":
        return CONTINUOUS_MODELS
    return ABLATION_MODELS + (["azure_gpt-6-astra"] if with_gpt6 else [])

#: Environment class per corpus for the continuous action space.
CONTINUOUS_ENV = {"ai2thor": "Ai2ThorIVPContinuous",
                  "habitat_gs": "HabitatGSIVPContinuous",
                  "scannet": "ScanNetIVPContinuous"}


def variants(table: str) -> List[Tuple[str, Dict]]:
    """(tag suffix, what to change) for each arm of an ablation."""
    if table == "budget":
        return [(f"B{n}", {"max_turns": n}) for n in (20, 30)]
    if table == "effort":
        # Every arm gets the same output budget, so effort is the only thing that
        # changes. `high` spends much more of it -- 21k tokens a call against 2.4k at
        # `low` -- and at 32k one model put 20% of its calls into the cap and returned
        # empty content, ending 29% of its episodes. Those count as failures: a model
        # that spends its whole budget thinking and answers nothing has failed the
        # turn, and how much thinking the budget buys is part of what this table is
        # for. Report the rate of them beside the score rather than editing them out.
        return [(f"effort-{e}", {"effort": e}) for e in ("medium", "high")]
    if table == "continuous":
        return [("continuous", {"continuous": True})]
    raise ValueError(table)


def build_config(root: Path, corpus: str, change: Dict, tag: str, out_dir: Path) -> Path:
    src = root / "view_agent" / "eval" / "configs" / "suite" / f"{corpus}_test.yaml"
    cfg = yaml.safe_load(src.read_text())
    cfg["envs"] = [cfg["envs"][TASK_INDEX["ivp"]]]
    env = cfg["envs"][0]
    env["tag_id"] = f"{corpus}_ivp_{tag}"
    cfg["defaults"] = [str(root / "view_agent" / "eval" / "configs" / "suite" / "_base")]

    if "max_turns" in change:
        env["max_turns"] = change["max_turns"]
        env.setdefault("config", {})["max_turns"] = change["max_turns"]
        cfg.setdefault("experiment", {})["default_max_turns"] = change["max_turns"]
    if change.get("continuous"):
        env["name"] = CONTINUOUS_ENV[corpus]
    if "max_tokens" in change:
        env["response_length_per_turn"] = change["max_tokens"]

    out = out_dir / f"{corpus}_ivp_{tag}.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


def cell_cmd(root: Path, model: str, corpus: str, change: Dict, tag: str,
             cfg_dir: Path, concurrency: int) -> List[str]:
    model_args = list(MODELS[model])
    effort = change.get("effort")
    # A model whose spec clears extra_body -- gpt-6, because the OpenRouter keys that
    # live there are not Responses parameters -- leaves no `reasoning` key for a dotted
    # override to land on, and the override is refused rather than ignored. Keep the
    # block for the effort arms: the Responses backend reads extra_body.reasoning.effort
    # and passes it as the native `reasoning` argument, and drops every other key in
    # there, so clearing it was never what made those keys safe.
    if effort and "default_chat_config.extra_body=null" in model_args:
        model_args.remove("default_chat_config.extra_body=null")

    cmd = [sys.executable, "-m", "view_agent.eval",
           "--config", str(build_config(root, corpus, change, tag, cfg_dir)),
           f"eval_tag={model}_{tag}", *model_args,
           f"run.max_concurrent_jobs={concurrency}",
           f"backends.openrouter.max_concurrency={concurrency}"]
    if effort:
        cmd.append(f"default_chat_config.extra_body.reasoning.effort={effort}")
    if "max_tokens" in change:
        cmd.append(f"default_chat_config.max_tokens={change['max_tokens']}")
    return cmd


def scored(root: Path, model: str, tag: str, corpus: str) -> int:
    d = root / "exps" / "eval" / f"{model}_{tag}" / corpus / f"tag_{corpus}_ivp_{tag}"
    if not d.is_dir():
        return 0
    n = 0
    for m in d.glob("2026*/metrics.json"):
        try:
            # ★ An episode the output budget killed is not a scored episode. Counting
            # it as done let resume skip it forever, so a cell that lost a quarter of
            # its rows to empty replies looked complete and kept its depressed score.
            if json.loads(m.read_text()).get("finish_reason") not in UNSCORED:
                n += 1
        except Exception:                                   # noqa: BLE001
            pass
    return n


#: Errors no retry can clear. A run that meets one should stop, not work through
#: every remaining cell producing failures.
FATAL = ("Insufficient credits", "402")


def credits_gone(log_path: Path, since: int = 0) -> bool:
    """Whether a cell has hit the one error that retrying cannot fix, this run.

    An exhausted balance took 12281 calls to notice: every cell kept its
    concurrency, the SDK retried each 402, and three tables' worth of episodes
    were written as failures before anyone looked.

    ``since`` is where the log stood when this cell started, and it is the whole
    point. Cell logs are appended across runs, so reading the tail found a 402
    from a run that had already been paid for and killed a healthy one on the
    spot -- an aborted table on a funded account.
    """
    try:
        size = log_path.stat().st_size
        if size <= since:
            return False
        with log_path.open("rb") as fh:
            fh.seek(since)
            fresh = fh.read().decode("utf-8", "replace")
    except OSError:
        return False
    return all(s in fresh for s in FATAL)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--table", required=True, choices=("budget", "effort", "continuous"))
    ap.add_argument("--corpora", nargs="*", default=sorted(CORPUS_DIR))
    ap.add_argument("--max_parallel", type=int, default=18)
    ap.add_argument("--with-gpt6", action="store_true",
                    help="include gpt-6; a second pass for budget and effort")
    ap.add_argument("--models", nargs="*", default=None,
                    help="run only these models, e.g. when one provider is unavailable")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    logs = root / "exps" / "eval" / "_logs"
    cfg_dir = root / "exps" / "eval" / "_cfg"
    for d in (logs, cfg_dir):
        d.mkdir(parents=True, exist_ok=True)

    models = args.models or models_for(args.table, args.with_gpt6)
    pending = []
    for model in models:
        for corpus in args.corpora:
            want = rows_in(root, corpus, "ivp")
            if not want:
                continue
            for tag, change in variants(args.table):
                have = scored(root, model, tag, corpus)
                if have < want:
                    pending.append((model, corpus, tag, change, want - have))

    print(f"{args.table}: {len(pending)} cells, {sum(p[4] for p in pending)} episodes outstanding")
    for model, corpus, tag, _, missing in pending[:6]:
        print(f"  {model:34s} {corpus:11s} {tag:12s} {missing} left")
    if len(pending) > 6:
        print(f"  ... and {len(pending) - 6} more")
    if args.dry_run or not pending:
        return

    running: Dict[Tuple, subprocess.Popen] = {}
    #: where each cell's log stood when it started, so a 402 from an older run
    #: cannot be read as this one's
    started_at: Dict[Tuple, int] = {}
    queue = list(pending)
    while queue or running:
        while queue and len(running) < args.max_parallel:
            model, corpus, tag, change, _ = queue.pop(0)
            conc = CONCURRENCY.get(model, 48)
            log_path = logs / f"{model}_{tag}_{corpus}_ivp.log"
            started_at[(model, corpus, tag)] = (
                log_path.stat().st_size if log_path.exists() else 0)
            log = open(log_path, "ab")
            proc = subprocess.Popen(
                cell_cmd(root, model, corpus, change, tag, cfg_dir, conc),
                cwd=str(root), stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True)
            running[(model, corpus, tag)] = proc
            print(f"[{time.strftime('%H:%M:%S')}] start {model} {corpus} {tag} "
                  f"(concurrency {conc})", flush=True)
        for key, proc in list(running.items()):
            model, corpus, tag = key
            if credits_gone(logs / f"{model}_{tag}_{corpus}_ivp.log",
                            started_at.get(key, 0)):
                print(f"\n!! {model} {corpus} {tag}: the account is out of credit. "
                      f"Stopping every cell -- retrying cannot clear a 402, and a run "
                      f"left going writes failures over work that is not done.",
                      flush=True)
                for other in running.values():
                    other.terminate()
                queue.clear()
                running.clear()
                raise SystemExit(2)
            if proc.poll() is not None:
                print(f"[{time.strftime('%H:%M:%S')}] done  {model} {corpus} {tag} -> "
                      f"{scored(root, model, tag, corpus)}/{rows_in(root, corpus, 'ivp')} "
                      f"(exit {proc.returncode})", flush=True)
                del running[key]
        time.sleep(5)
    print(f"{args.table} finished")


if __name__ == "__main__":
    main()
