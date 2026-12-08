"""Serve a local checkpoint behind an OpenAI-compatible endpoint with SGLang, for evaluation.

    python -m view_agent.eval.serve /path/to/ckpt --name my-model --gpus 0,1,2,3,4,5,6,7 --dp 8
    python -m view_agent.eval.serve stop --port 8311

The evaluator only speaks the OpenAI chat API, so a trained model is evaluated exactly
like an API model once it sits behind ``python -m sglang.launch_server``. Data parallel
(one full replica per GPU) is the default because the checkpoints we train fit one 80 GB
card and the evaluator is embarrassingly parallel; set ``tp`` for a model that does not.

The render services share the same GPUs: at one worker per test scene they hold a few
GB per card, which is why ``mem_fraction_static`` defaults to 0.85 rather than 0.9.
SGLang lives in its own env on most boxes; ``SGLANG_PY`` (or ``serve.python`` in the
suite yaml) names that interpreter, default: the current one.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

DEFAULT_PORT = 8311   # VAGEN's local-server default; 8000 collides with env servers


@dataclass
class ServeSpec:
    model_path: str
    served_name: str
    gpus: List[int]
    data_parallel: int = 0            # 0 -> len(gpus) // tensor_parallel
    tensor_parallel: int = 1
    port: int = DEFAULT_PORT
    mem_fraction_static: float = 0.85
    context_length: int = 32768
    dtype: str = "bfloat16"
    python: str = ""                  # interpreter with sglang; SGLANG_PY env, else sys.executable
    extra_args: List[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)   # extra environment for the server
    startup_timeout_s: float = 1800.0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def interpreter(self) -> str:
        return os.environ.get("SGLANG_PY") or self.python or sys.executable

    def command(self) -> List[str]:
        dp = self.data_parallel or max(1, len(self.gpus) // self.tensor_parallel)
        cmd = [
            self.interpreter(), "-m", "sglang.launch_server",
            "--model-path", self.model_path,
            "--served-model-name", self.served_name,
            "--port", str(self.port),
            "--host", "127.0.0.1",
            "--dtype", self.dtype,
            "--tp-size", str(self.tensor_parallel),
            "--dp-size", str(dp),
            "--mem-fraction-static", str(self.mem_fraction_static),
            "--context-length", str(self.context_length),
            "--trust-remote-code",
            "--log-level", "warning",
        ]
        cmd += [str(a) for a in self.extra_args]
        return cmd


def _models_ok(base_url: str, name: str, timeout: float = 3.0) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url}/models", timeout=timeout) as r:
            data = json.loads(r.read().decode())
        return any(m.get("id") == name for m in data.get("data", []))
    except Exception:
        return False


class ModelServer:
    """Start the SGLang server detached, wait for it, and stop it (whole process group)."""

    def __init__(self, spec: ServeSpec, log_path: Path, log=print):
        self.spec = spec
        self.log_path = Path(log_path)
        self.log = log
        self.proc: Optional[subprocess.Popen] = None

    def start(self) -> str:
        if _models_ok(self.spec.base_url, self.spec.served_name):
            self.log(f"sglang: {self.spec.served_name} already served at {self.spec.base_url}, reusing")
            return self.spec.base_url
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in self.spec.gpus)
        env.update({k: str(v) for k, v in self.spec.env.items()})
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = self.spec.command()
        self.log(f"sglang: {' '.join(cmd)}  (log: {self.log_path})")
        with open(self.log_path, "ab") as f:
            self.proc = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, start_new_session=True)
        self.log_path.with_suffix(".pid").write_text(str(self.proc.pid))
        deadline = time.time() + self.spec.startup_timeout_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"sglang exited with code {self.proc.returncode}; see {self.log_path}")
            if _models_ok(self.spec.base_url, self.spec.served_name):
                self.log(f"sglang: {self.spec.served_name} ready at {self.spec.base_url}")
                return self.spec.base_url
            time.sleep(5)
        self.stop()
        raise RuntimeError(f"sglang not ready after {self.spec.startup_timeout_s:.0f}s; see {self.log_path}")

    def stop(self) -> None:
        if self.proc is None:
            return
        _kill_group(self.proc.pid, self.log)
        self.proc = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()


def _kill_group(pid: int, log=print, grace_s: float = 60.0) -> None:
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.time() + grace_s
    while time.time() < deadline:
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            log("sglang: stopped")
            return
        time.sleep(1)
    try:
        os.killpg(pid, signal.SIGKILL)
        log("sglang: killed")
    except ProcessLookupError:
        pass


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_path", help="checkpoint directory or HF id; or 'stop'")
    ap.add_argument("--name", help="served model name (default: basename of the path)")
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--dp", type=int, default=0)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--mem-fraction-static", type=float, default=0.85)
    ap.add_argument("--context-length", type=int, default=32768)
    ap.add_argument("--python", default="", help="interpreter with sglang (default: $SGLANG_PY or this one)")
    ap.add_argument("--log", default=None)
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="extra sglang.launch_server args after --")
    args = ap.parse_args(argv)

    root = Path(os.environ.get("VIEWAGENT_ROOT") or Path(__file__).resolve().parents[2])
    default_log = root / "exps" / "serve" / f"sglang_{args.port}.log"
    if args.model_path == "stop":
        pidfile = Path(args.log or default_log).with_suffix(".pid")
        if pidfile.exists():
            _kill_group(int(pidfile.read_text()))
        return 0
    spec = ServeSpec(
        model_path=args.model_path, served_name=args.name or Path(args.model_path.rstrip("/")).name,
        gpus=[int(g) for g in args.gpus.split(",")], data_parallel=args.dp, tensor_parallel=args.tp,
        port=args.port, mem_fraction_static=args.mem_fraction_static, context_length=args.context_length,
        python=args.python, extra_args=[a for a in args.extra if a != "--"],
    )
    ModelServer(spec, Path(args.log or default_log)).start()
    print(f"serving {spec.served_name} at {spec.base_url}; stop with: python -m view_agent.eval.serve stop --port {spec.port}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
