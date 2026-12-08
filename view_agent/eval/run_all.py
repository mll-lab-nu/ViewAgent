"""Run every (model, corpus, task) cell of the main table as its own process.

One process per cell rather than one per corpus: a cell is independent work, the
runner is async inside so a process keeps many episodes in flight at once, and a
model that rate-limits or a corpus whose service stalls then holds up only its own
cell instead of everything queued behind it.

Cells already covered are skipped by the runner itself -- resume keys on
(env_name, seed, tag_id, model) -- so this is safe to re-run after an interruption
and will only pick up what is missing.

    python -m view_agent.eval.run_all --dry_run
    python -m view_agent.eval.run_all --models azure_gpt-6-astra --corpora scannet

Progress goes to exps/eval/_logs/<tag>.log, one per cell.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from view_agent.eval.build_corpus import CORPUS_DIR, TASK_STEM

#: run tag -> the arguments that select that model
MODELS: Dict[str, List[str]] = {
    # An Azure Responses-API deployment. VAGEN main has one backend (OpenRouter's format) and
    # no azure_responses any more, so this goes through an OpenRouter-format proxy (e.g.
    # LiteLLM in front of the deployment) whose URL is AZURE_PROXY_BASE_URL; see cell_cmd.
    "azure_gpt-6-astra": [
        "backends.openrouter.model=gpt-6-astra",
        "default_chat_config.extra_body=null", "default_chat_config.max_tokens=65536"],
    "google_gemini-3.8-flash": ["backends.openrouter.model=google/gemini-3.8-flash"],
    "openai_gpt-5.6-sol": ["backends.openrouter.model=openai/gpt-5.6-sol"],
    "meta_muse-spark-1.3-contributor": ["backends.openrouter.model=meta/muse-spark-1.3-contributor"],
    "z-ai_glm-5.3-flash": ["backends.openrouter.model=z-ai/glm-5.3-flash"],
    "qwen_qwen3.8-max-0902": ["backends.openrouter.model=qwen/qwen3.8-max-0902"],
}
#: index of each task inside a corpus config's `envs` list
TASK_INDEX = {"p2v": 0, "v2p": 1, "ivp": 2}

#: Episodes a cell keeps in flight, per model. Endpoints differ by an order of
#: magnitude -- measured on 256 parallel trivial calls, gpt-5.6 sustained 94 req/s
#: with no rate limiting while gemini managed 37 and returned 429 for 8% of them,
#: and a twelfth of the MCQ cells came back with `empty_generation`, which is a
#: silent failure: the episode is written, just empty. So the cap is per model, and
#: set where the endpoint was clean rather than where it was fastest.
CONCURRENCY = {
    "openai_gpt-5.6-sol": 128,
    # The Azure deployment's per-minute quota is the ceiling, not this number:
    # measured at 16 and at 48, throughput was 6.5 and 7.2 episodes a minute while
    # the error rate went from 1.8% to 6.9%. More concurrency buys retry churn and
    # nothing else, so stay at the lower one.
    "azure_gpt-6-astra": 16,
    "meta_muse-spark-1.3-contributor": 96,
    "qwen_qwen3.8-max-0902": 96,
    # Capped by OpenRouter at 300 requests a minute, which six cells at 48 blew
    # through by a factor of 26 -- 80% of calls came back 429. The ceiling is the
    # provider's, so a lower number here costs nothing and stops the retry storm.
    "google_gemini-3.8-flash": 16,
    "z-ai_glm-5.3-flash": 48,
}


def rows_in(root: Path, corpus: str, task: str) -> int:
    f = root / "data" / CORPUS_DIR[corpus] / f"{TASK_STEM[task]}_test.jsonl"
    return sum(1 for _ in f.open()) if f.is_file() else 0


def done_in(root: Path, model: str, corpus: str, task: str) -> int:
    d = root / "exps" / "eval" / model / corpus / f"tag_{corpus}_{task}"
    if not d.is_dir():
        return 0
    n = 0
    for m in d.glob("2026*/metrics.json"):
        try:
            if json.loads(m.read_text()).get("finish_reason") != "error":
                n += 1
        except Exception:                                   # noqa: BLE001
            pass
    return n


def cell_config(root: Path, corpus: str, task: str, out_dir: Path) -> Path:
    """A copy of the corpus config holding only this task's env.

    The CLI has no syntax for removing a list entry, so the one env we want is
    written out on its own rather than the other two being deleted.
    """
    import yaml

    src = root / "view_agent" / "eval" / "configs" / "suite" / f"{corpus}_test.yaml"
    cfg = yaml.safe_load(src.read_text())
    cfg["envs"] = [cfg["envs"][TASK_INDEX[task]]]
    cfg["defaults"] = [str(root / "view_agent" / "eval" / "configs" / "suite" / "_base")]
    out = out_dir / f"{corpus}_{task}.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


def cell_cmd(root: Path, model: str, corpus: str, task: str, concurrency: int,
             cfg_dir: Path) -> List[str]:
    return [sys.executable, "-m", "view_agent.eval",
            "--config", str(cell_config(root, corpus, task, cfg_dir)),
            f"eval_tag={model}", *MODELS[model], *_proxy_overrides(model),
            f"run.max_concurrent_jobs={concurrency}",
            f"backends.openrouter.max_concurrency={concurrency}"]


def _proxy_overrides(model: str) -> List[str]:
    """The Azure model is reached through an OpenRouter-format proxy (see MODELS)."""
    if not model.startswith("azure_"):
        return []
    url = os.environ.get("AZURE_PROXY_BASE_URL", "")
    if not url:
        raise SystemExit(f"{model}: set AZURE_PROXY_BASE_URL to an OpenRouter-format proxy (e.g. LiteLLM) "
                         "in front of the Azure deployment; VAGEN main has no azure_responses backend")
    return [f"backends.openrouter.base_url={url}",
            f"backends.openrouter.api_key={os.environ.get('AZURE_PROXY_API_KEY', 'EMPTY')}"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--models", nargs="*", default=sorted(MODELS), choices=sorted(MODELS))
    ap.add_argument("--corpora", nargs="*", default=sorted(CORPUS_DIR), choices=sorted(CORPUS_DIR))
    ap.add_argument("--tasks", nargs="*", default=["ivp", "p2v", "v2p"], choices=sorted(TASK_INDEX))
    ap.add_argument("--concurrency", type=int, default=0,
                    help="episodes a cell keeps in flight; 0 uses the per-model table")
    ap.add_argument("--max_parallel", type=int, default=54,
                    help="cells running at once across all models")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    logs = root / "exps" / "eval" / "_logs"
    logs.mkdir(parents=True, exist_ok=True)
    cfg_dir = root / "exps" / "eval" / "_cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    pending: List[Tuple[str, str, str, int]] = []
    for model in args.models:
        for corpus in args.corpora:
            for task in args.tasks:
                want = rows_in(root, corpus, task)
                if not want:
                    continue
                have = done_in(root, model, corpus, task)
                if have >= want:
                    continue
                pending.append((model, corpus, task, want - have))

    total = sum(p[3] for p in pending)
    print(f"{len(pending)} cells to run, {total} episodes outstanding")
    for model, corpus, task, missing in pending[:8]:
        print(f"  {model:34s} {corpus:11s} {task}  {missing} left")
    if len(pending) > 8:
        print(f"  ... and {len(pending) - 8} more")
    if args.dry_run or not pending:
        return

    running: Dict[Tuple[str, str, str], subprocess.Popen] = {}
    queue = list(pending)
    while queue or running:
        while queue and len(running) < args.max_parallel:
            model, corpus, task, _ = queue.pop(0)
            log = open(logs / f"{model}_{corpus}_{task}.log", "ab")
            conc = args.concurrency or CONCURRENCY.get(model, 48)
            proc = subprocess.Popen(cell_cmd(root, model, corpus, task, conc, cfg_dir),
                                    cwd=str(root), stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
            running[(model, corpus, task)] = proc
            print(f"[{time.strftime('%H:%M:%S')}] start {model} {corpus} {task} "
                  f"(concurrency {conc})", flush=True)
        for key, proc in list(running.items()):
            if proc.poll() is not None:
                model, corpus, task = key
                have, want = done_in(root, model, corpus, task), rows_in(root, corpus, task)
                print(f"[{time.strftime('%H:%M:%S')}] done  {model} {corpus} {task} "
                      f"-> {have}/{want} scored (exit {proc.returncode})", flush=True)
                del running[key]
        time.sleep(5)
    print("all cells finished")


if __name__ == "__main__":
    main()
