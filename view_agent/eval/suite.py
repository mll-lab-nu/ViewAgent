"""Evaluate several models on several ViewAgent tasks from one yaml.

    python -m view_agent.eval.suite examples/eval_zero_shot/suite/configs/api_models.yaml
    python -m view_agent.eval.suite examples/eval_zero_shot/suite/configs/local_models.yaml --limit 20

Two modes, chosen by ``mode`` in the yaml:

``api``    the models are API endpoints (OpenRouter by default). The render services run
           on this box, one worker per test scene spread over all GPUs, and every model's
           jobs run in parallel against the API.
``local``  the models are checkpoints. The render services come up first (they are small),
           then each model in turn is served with SGLang (data parallel over the GPUs the
           yaml names) and evaluated through the same OpenAI-compatible path.

A "task" is one of the nine ``<corpus>_<p2v|v2p|ivp>`` ids or a corpus name (= its three
tasks). Per model, each corpus becomes an MCQ job (P2V + V2P, no service) and an IVP job,
all launched at once as detached ``python -m view_agent.eval`` processes; VAGEN resumes
from whatever is on disk, and a repair pass reruns each job once so episodes that ended in
an empty reply are redone. Results: ``exps/eval/<tag>/`` per model (``summary_table.md``,
VAGEN rollouts) and ``exps/eval/_suites/<suite>/comparison.md`` across models.

The yaml (see examples/eval_zero_shot/suite/configs/*.yaml for annotated ones):

    mode: api | local
    tasks: [scannet, ai2thor_ivp, ...]
    limit: null                 # rows per task, for smoke tests
    services: {gpus: [0..7], replicas: api|local|{scannet: 4, ...}, reuse_running: true}   # null = do not touch
    serve: {gpus: [0..7], data_parallel: 8, tensor_parallel: 1, port: 8311, ...}  # local only
    run: {max_jobs: 40, max_concurrency: 20, repair: true, models_in_parallel: false}
    overrides: [VAGEN CLI overrides applied to every model]
    models:
      - model: google/gemini-3.8-flash            # api: backends.openrouter.model
        tag: google_gemini-3.8-flash              # result folder; default from the name
        overrides: [...]
      - path: /ckpts/step_200                     # local: checkpoint dir or HF id
        name: qwen3vl-8b-step200                  # served name and tag
        serve: {tensor_parallel: 2}               # per-model serve override
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from view_agent.eval import services as svc
from view_agent.eval.serve import ModelServer, ServeSpec
from view_agent.eval.summarize import collect, render

CORPORA = svc.CORPORA
TASKS = [f"{c}_{t}" for c in CORPORA for t in ("p2v", "v2p", "ivp")]
_CONFIG_DIR = Path(__file__).resolve().parent / "configs" / "suite"


# ------------------------------------------------------------------ config
@dataclass
class ModelSpec:
    tag: str
    model: str                          # API model id, or served name for local
    path: Optional[str] = None          # local checkpoint
    overrides: List[str] = field(default_factory=list)
    serve: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Suite:
    name: str
    mode: str
    tasks: List[str]
    models: List[ModelSpec]
    limit: Optional[int] = None
    services: Optional[Dict[str, Any]] = None
    serve: Dict[str, Any] = field(default_factory=dict)
    run: Dict[str, Any] = field(default_factory=dict)
    overrides: List[str] = field(default_factory=list)

    @property
    def corpora(self) -> List[str]:
        return [c for c in CORPORA if any(t.rsplit("_", 1)[0] == c for t in self.tasks)]

    def needs_services(self) -> bool:
        return any(t.endswith("_ivp") for t in self.tasks)


def expand_tasks(items: List[str]) -> List[str]:
    out: List[str] = []
    for it in items:
        if it in CORPORA:
            # Exact corpus match, not a prefix: `scannet_gs_p2v` starts with "scannet_" too,
            # so a prefix test silently pulled the 3DGS corpus into every ScanNet run.
            out += [t for t in TASKS if t.rsplit("_", 1)[0] == it]
        elif it in TASKS:
            out.append(it)
        else:
            raise ValueError(f"unknown task {it!r}; use a corpus ({CORPORA}) or one of {TASKS}")
    return [t for t in TASKS if t in set(out)]


def tag_of(name: str) -> str:
    return re.sub(r"[/:]", "_", name)


def load_suite(path: Path, models: Optional[List[str]] = None, tasks: Optional[List[str]] = None,
               limit: Optional[int] = None) -> Suite:
    cfg = yaml.safe_load(path.read_text()) or {}
    mode = cfg.get("mode", "api")
    if mode not in ("api", "local"):
        raise ValueError(f"mode must be api or local, got {mode!r}")
    specs: List[ModelSpec] = []
    for m in (cfg.get("models") or []):
        if isinstance(m, str):
            m = {"model": m} if mode == "api" else {"path": m}
        if mode == "local":
            path_ = m.get("path") or m.get("model")
            # A relative checkpoint dir is relative to the repo root (an HF id stays as it is).
            root = Path(os.environ.get("VIEWAGENT_ROOT") or Path(__file__).resolve().parents[2])
            if path_ and not os.path.isabs(str(path_)) and (root / str(path_)).is_dir():
                path_ = str(root / str(path_))
            name = m.get("name") or m.get("model") or Path(str(path_).rstrip("/")).name
            specs.append(ModelSpec(tag=m.get("tag") or tag_of(name), model=name, path=path_,
                                   overrides=list(m.get("overrides") or []), serve=dict(m.get("serve") or {})))
        else:
            specs.append(ModelSpec(tag=m.get("tag") or tag_of(m["model"]), model=m["model"],
                                   overrides=list(m.get("overrides") or [])))
    if models:   # CLI: replace the model list
        specs = [ModelSpec(tag=tag_of(Path(x.rstrip("/")).name if mode == "local" else x),
                           model=Path(x.rstrip("/")).name if mode == "local" else x,
                           path=x if mode == "local" else None) for x in models]
    if not specs:
        raise ValueError("no models given (yaml `models:` or --models)")
    limit = limit if limit is not None else cfg.get("limit")
    if limit:   # a smoke test must never resume into, or pollute, the full run's folder
        for m in specs:
            m.tag = f"{m.tag}_limit{int(limit)}"
    return Suite(
        name=cfg.get("name") or path.stem,
        mode=mode,
        tasks=expand_tasks(tasks or cfg.get("tasks") or CORPORA),
        models=specs,
        limit=limit,
        services=cfg.get("services", {}),
        serve=dict(cfg.get("serve") or {}),
        run=dict(cfg.get("run") or {}),
        overrides=list(cfg.get("overrides") or []),
    )


# ------------------------------------------------------------------ job configs
def build_job_configs(corpus: str, tasks: List[str], out_dir: Path, limit: Optional[int] = None) -> List[Path]:
    """Split ``<corpus>_test.yaml`` into an MCQ and an IVP job holding only ``tasks``."""
    src = _CONFIG_DIR / f"{corpus}_test.yaml"
    cfg = yaml.safe_load(src.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = {
        "mcq": [e for e in cfg["envs"] if e["tag_id"] in tasks and not str(e["tag_id"]).endswith("_ivp")],
        "ivp": [e for e in cfg["envs"] if e["tag_id"] in tasks and str(e["tag_id"]).endswith("_ivp")],
    }
    written: List[Path] = []
    for group, envs in groups.items():
        if not envs:
            continue
        part = dict(cfg)
        part["envs"] = []
        for e in envs:
            e = dict(e)
            if limit:
                n = min(int(limit), int(e["n_envs"]))
                e["n_envs"] = n
                e["seed"] = [1, n, 1]
            part["envs"].append(e)
        part["defaults"] = [str(d) if os.path.isabs(str(d)) else str((src.parent / str(d)).resolve())
                            for d in cfg.get("defaults", [])]
        p = out_dir / f"{corpus}_{group}.yaml"
        p.write_text(yaml.safe_dump(part, sort_keys=False))
        written.append(p)
    return written


# ------------------------------------------------------------------ jobs
class Jobs:
    """Detached ``python -m view_agent.eval`` processes of one model, tracked in _logs/pids."""

    def __init__(self, run_dir: Path, log=print):
        self.run_dir = run_dir
        self.log_dir = run_dir / "_logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log = log
        self.procs: Dict[str, subprocess.Popen] = {}

    def launch(self, name: str, config: Path, overrides: List[str]) -> None:
        # eval_tag picks the dump dir (${fileroot}/exps/eval/${eval_tag}/<corpus>, see _base.yaml).
        tag = self.run_dir.name
        cmd = [sys.executable, "-m", "view_agent.eval", "--config", str(config), f"eval_tag={tag}"] + overrides
        env = {**os.environ, "EVAL_TAG": tag}
        with open(self.log_dir / f"{name}.log", "ab") as f:
            f.write((" ".join(shlex.quote(c) for c in cmd) + "\n").encode())
            p = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 start_new_session=True)
        self.procs[name] = p
        with open(self.log_dir / "pids", "a") as f:
            f.write(f"{name} {p.pid}\n")
        self.log(f"  launched {name} (pid {p.pid}, log {self.log_dir / f'{name}.log'})")

    def wait(self) -> Dict[str, int]:
        codes: Dict[str, int] = {}
        while len(codes) < len(self.procs):
            for name, p in self.procs.items():
                if name not in codes and p.poll() is not None:
                    codes[name] = p.returncode
                    self.log(f"  {name} finished (exit {p.returncode})")
            time.sleep(10)
        return codes

    def kill(self) -> None:
        for p in self.procs.values():
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass


def model_overrides(suite: Suite, m: ModelSpec, base_url: Optional[str], resolve: bool = True) -> List[str]:
    """VAGEN CLI overrides for one model. ``resolve=False`` (``--plan``) never starts a
    subprocess: the thinking-budget processor is shown as a placeholder."""
    run = suite.run
    ov = [
        f"backends.openrouter.model={m.model}",
        f"run.max_concurrent_jobs={run.get('max_jobs', 40 if suite.mode == 'api' else 256)}",
        f"backends.openrouter.max_concurrency={run.get('max_concurrency', 20 if suite.mode == 'api' else 128)}",
    ]
    if base_url:  # a local SGLang server: no key, no vendor-specific reasoning block
        # max_tokens must leave room for the prompt inside the server's context window: the
        # API default (32768, for hidden thinking) equals SGLang's context_length, so every
        # request was rejected with "Requested token count exceeds the model's maximum
        # context length". 8192 leaves the prompt ~24k tokens and is plenty for instruct checkpoints.
        max_new = int(run.get("local_max_tokens", 8192))
        ov += [f"backends.openrouter.base_url={base_url}", "backends.openrouter.api_key=EMPTY",
               "default_chat_config.extra_body=null",
               f"default_chat_config.max_tokens={max_new}"]
        serve = {**suite.serve, **m.serve}
        if serve.get("thinking_budget") is not None:
            # SGLang's thinking-budget logit processor: after N tokens inside <think> it forces
            # a newline and </think>, the local counterpart of reasoning.effort for API models.
            body = {"custom_logit_processor": thinking_budget_processor(serve) if resolve
                    else f"<{serve.get('thinking_budget_processor') or DEFAULT_THINKING_BUDGET_PROCESSOR}.to_str()>",
                    "custom_params": {"thinking_budget": int(serve["thinking_budget"])}}
            ov.append("default_chat_config.extra_body=" + json.dumps(body))
    return ov + list(suite.overrides) + list(m.overrides)


#: SGLang processor class used for ``serve.thinking_budget``; Qwen3's <think>/</think> ids
#: (151667/151668) are shared by Qwen3-based checkpoints such as InternVL3.5.
DEFAULT_THINKING_BUDGET_PROCESSOR = "Qwen3ThinkingBudgetLogitProcessor"


def thinking_budget_processor(serve: Dict[str, Any]) -> str:
    """The serialized SGLang logit processor, produced by the interpreter that has sglang."""
    cls = str(serve.get("thinking_budget_processor") or DEFAULT_THINKING_BUDGET_PROCESSOR)
    py = os.environ.get("SGLANG_PY") or str(serve.get("python") or "") or sys.executable
    code = ("from sglang.srt.sampling import custom_logit_processor as m; "
            f"print(getattr(m, {cls!r}).to_str())")
    out = subprocess.run([py, "-c", code], capture_output=True, text=True)
    if out.returncode != 0 or not out.stdout.strip():
        raise RuntimeError(
            f"serve.thinking_budget needs an interpreter with sglang to serialize {cls}; {py} failed "
            f"(set serve.python or SGLANG_PY): {out.stderr.strip().splitlines()[-1] if out.stderr.strip() else 'no output'}")
    return out.stdout.strip().splitlines()[-1]


def eval_model(suite: Suite, m: ModelSpec, base_url: Optional[str], root: Path, log=print,
               wait: bool = True) -> Optional[Jobs]:
    run_dir = root / "exps/eval" / m.tag
    gen_dir = run_dir / "_configs"
    jobs = Jobs(run_dir, log=log)
    log(f"== {m.tag}: model={m.model} tasks={[t for t in suite.tasks]} -> {run_dir}")
    configs = [c for corpus in suite.corpora for c in build_job_configs(corpus, suite.tasks, gen_dir, suite.limit)]
    ov = model_overrides(suite, m, base_url)
    for c in configs:
        jobs.launch(c.stem, c, ov)
    if not wait:
        return jobs
    jobs.wait()
    if suite.run.get("repair", True):
        log(f"== {m.tag}: repair pass (rerun once; only empty-reply episodes are redone)")
        repair = Jobs(run_dir, log=log)
        for c in configs:
            repair.launch(f"{c.stem}_repair", c, ov)
        repair.wait()
    write_summary(run_dir, log)
    return None


def write_summary(run_dir: Path, log=print) -> List[Dict[str, Any]]:
    rows = collect(run_dir)
    table = render(rows, 5) if rows else "(no results)"
    (run_dir / "summary_table.md").write_text(table + "\n")
    (run_dir / "summary_table.json").write_text(json.dumps(rows, indent=2))
    log(table)
    return rows


def write_comparison(suite: Suite, root: Path, log=print) -> None:
    """One table across models: All success per task, plus Short/Long."""
    out_dir = root / "exps/eval" / "_suites" / suite.name
    out_dir.mkdir(parents=True, exist_ok=True)
    per_model = {m.tag: {r["task"]: r for r in collect(root / "exps/eval" / m.tag)} for m in suite.models}
    tasks = [t for t in TASKS if any(t in rows for rows in per_model.values())]

    def pct(x):
        return "-" if x is None else f"{100 * x:.1f}"

    lines = [f"# {suite.name}", "", "Success rate (%), All samples. Short/Long (GT action length <= 5 / > 5) below.", "",
             "| model | " + " | ".join(tasks) + " | avg |", "|---|" + "---|" * (len(tasks) + 1)]
    for tag, rows in per_model.items():
        vals = [rows[t]["all"] if t in rows else None for t in tasks]
        known = [v for v in vals if v is not None]
        lines.append(f"| {tag} | " + " | ".join(pct(v) for v in vals) + f" | {pct(sum(known) / len(known)) if known else '-'} |")
    lines += ["", "| model | " + " | ".join(f"{t} S/L" for t in tasks) + " |", "|---|" + "---|" * len(tasks)]
    for tag, rows in per_model.items():
        cells = [f"{pct(rows[t]['short'])}/{pct(rows[t]['long'])}" if t in rows else "-" for t in tasks]
        lines.append(f"| {tag} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    (out_dir / "comparison.md").write_text(text)
    (out_dir / "comparison.json").write_text(json.dumps(per_model, indent=2))
    log(text)
    log(f"comparison: {out_dir / 'comparison.md'}")


# ------------------------------------------------------------------ modes
def ensure_services(suite: Suite, root: Path, log=print) -> None:
    if not suite.needs_services():
        return
    ivp_corpora = [c for c in suite.corpora if f"{c}_ivp" in suite.tasks]
    if suite.services is None:  # yaml says `services: null`: URLs are someone else's problem
        missing = [c for c in ivp_corpora if not svc.running(c)]
        if missing:
            raise RuntimeError(f"services: null but no healthy service for {missing} (client_url*.txt)")
        return
    s = suite.services
    gpus = [int(g) for g in (s.get("gpus") or [0])]
    svc.start(ivp_corpora, gpus, workers=dict(s.get("workers") or {}),
              replicas=s.get("replicas", suite.mode),   # preset name or per-corpus dict
              reuse_running=bool(s.get("reuse_running", True)),
              ports=s.get("ports"), public=s.get("public"), proxy_ports=s.get("proxy_ports"), log=log)


def run_api(suite: Suite, root: Path, log=print) -> None:
    ensure_services(suite, root, log)
    if suite.run.get("models_in_parallel", False):
        pending = [(m, eval_model(suite, m, None, root, log, wait=False)) for m in suite.models]
        for m, jobs in pending:
            jobs.wait()
        for m in suite.models:     # repair passes, sequentially (they are short)
            run_dir = root / "exps/eval" / m.tag
            if suite.run.get("repair", True):
                repair = Jobs(run_dir, log=log)
                for c in sorted((run_dir / "_configs").glob("*.yaml")):
                    repair.launch(f"{c.stem}_repair", c, model_overrides(suite, m, None))
                repair.wait()
            write_summary(run_dir, log)
    else:
        for m in suite.models:
            eval_model(suite, m, None, root, log)
    write_comparison(suite, root, log)


def run_local(suite: Suite, root: Path, log=print) -> None:
    ensure_services(suite, root, log)
    for m in suite.models:
        s = {**suite.serve, **m.serve}
        spec = ServeSpec(
            model_path=m.path, served_name=m.model,
            gpus=[int(g) for g in (s.get("gpus") or list(range(8)))],
            data_parallel=int(s.get("data_parallel", 0)), tensor_parallel=int(s.get("tensor_parallel", 1)),
            port=int(s.get("port", 8311)), mem_fraction_static=float(s.get("mem_fraction_static", 0.85)),
            context_length=int(s.get("context_length", 32768)), dtype=str(s.get("dtype", "bfloat16")),
            python=str(s.get("python") or ""),
            extra_args=list(s.get("extra_args") or [])
            + (["--enable-custom-logit-processor"]
               if s.get("thinking_budget") is not None and "--enable-custom-logit-processor" not in (s.get("extra_args") or [])
               else []),
            env=dict(s.get("env") or {}), startup_timeout_s=float(s.get("startup_timeout_s", 1800)),
        )
        log_path = root / "exps/eval" / m.tag / "_logs" / "sglang.log"
        with ModelServer(spec, log_path, log=log) as server:
            eval_model(suite, m, server.spec.base_url, root, log)
    write_comparison(suite, root, log)


# ------------------------------------------------------------------ CLI
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path)
    ap.add_argument("--models", nargs="*", help="replace the yaml's model list (API ids, or checkpoint paths in local mode)")
    ap.add_argument("--tasks", nargs="*", help="replace the yaml's tasks (corpus names or <corpus>_<p2v|v2p|ivp>)")
    ap.add_argument("--limit", type=int, help="rows per task (smoke test)")
    ap.add_argument("--overrides", nargs="*", default=[], help="extra VAGEN CLI overrides for every model")
    ap.add_argument("--plan", action="store_true", help="print what would run and exit")
    args = ap.parse_args(argv)

    root = svc.viewagent_root()
    # A SIGTERM (stop.sh, tmux kill) must still run the `with ModelServer` exit and stop the server.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    suite = load_suite(args.config, args.models, args.tasks, args.limit)
    suite.overrides += list(args.overrides or [])
    log_dir = root / "exps/eval" / "_suites" / suite.name
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(log_dir / "suite.log", "a")

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_file.write(line + "\n"); log_file.flush()

    log(f"suite {suite.name}: mode={suite.mode} tasks={suite.tasks} limit={suite.limit} "
        f"models={[m.tag for m in suite.models]}")
    if args.plan:
        if suite.needs_services() and suite.services:
            gpus = [int(g) for g in suite.services.get("gpus") or [0]]
            try:
                w = {c: (suite.services.get("workers") or {}).get(c) or svc.default_workers(c)
                     for c in suite.corpora if f"{c}_ivp" in suite.tasks}
                reps = svc.resolve_replicas(suite.services.get("replicas", suite.mode))
                plan = svc.plan_gpus(w, gpus, reps)
                log(f"services: workers/instance={w} replicas={reps} per-gpu workers={svc.per_gpu_load(w, plan)}")
            except FileNotFoundError as e:
                log(f"services: {e}")
        for m in suite.models:
            log(f"model {m.tag}: {model_overrides(suite, m, 'http://127.0.0.1:PORT/v1' if suite.mode == 'local' else None, resolve=False)}")
        return 0
    if suite.mode == "api":
        # VAGEN main has one backend (OpenRouter's format); a base_url override (a proxy or a
        # self-hosted server) brings its own key or none.
        proxied = any(o.startswith("backends.openrouter.base_url=") for o in suite.overrides)
        needed = () if proxied else ("OPENROUTER_API_KEY", "OPENAI_API_KEY")
        if needed and not any(os.environ.get(k) for k in needed):
            raise SystemExit(f"set {' or '.join(needed)} (in .env)")
        run_api(suite, root, log)
    else:
        run_local(suite, root, log)
    # A task whose every episode errored was not evaluated at all; say so with the exit code so
    # a smoke gate (`run_suite.sh --limit 5 || stop`) cannot pass it as a score of zero.
    failed = [f"{m.tag}/{r['task']}" for m in suite.models
              for r in collect(root / "exps/eval" / m.tag) if r["n"] and r["errors"] >= r["n"]]
    if failed:
        log(f"FAILED: every episode errored in {len(failed)} task(s): {failed}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
