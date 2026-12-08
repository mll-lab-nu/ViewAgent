#!/usr/bin/env python3
"""Shell settings of one open-weight model profile (openweight_models.yaml) for eval_data_parallel.sh.

    eval "$(python openweight/model_profile.py <key> [--model-dir DIR] [--file openweight_models.yaml])"
        exports SERVED_MODEL SERVER_TP EVALS_PER_SERVER CONTEXT_LENGTH MEM_FRACTION SGLANG_ATTN SGLANG_EXTRA
        EVAL_OVERRIDES (one override per line) and OW_HF_ID OW_REVISION OW_ENV OW_NNODES OW_TP OW_REASONING_PARSER
        OW_SERVER_ENV (space-separated K=V for the servers' environment, from the profile's server_env mapping)
        OW_SERVE_PATCHES (space-separated names of the profile's serve_patches: opt-in SGLang patches of the serving
        env, sglang_patches/sitecustomize.py; empty for every profile without them)
        OW_ANSWER_REFINE (the profile's answer_refine: post-processing reported next to the strict table, or empty)
        OW_DIR_NAME (the name of the local model directory: the profile's dir_name, else the key)
        OW_QUANT_IGNORE_DROP (the profile's quant_ignore_drop: a pattern of FP8 not-converted entries that
        quant_ignore_fix.py removes from the downloaded config.json before serving; empty for every profile without it).
        A profile with thinking_budget needs --model-dir (the downloaded model: its tokenizer gives the id of the
        end-of-thinking token, </think> or the profile's think_end_token)
        and the SGLang of the job (thinking_budget.py serializes the logit processor with it); --basic skips that
        part (for the submitter, before any download).
    python openweight/model_profile.py --list  # key, hf_id, env, hosts, tp
Not profile.py: scripts of this directory import torch, whose dynamo imports the standard library's profile module,
which a profile.py here would shadow.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
# the opt-in SGLang patches of sglang_patches/sitecustomize.py (its KNOWN), for a profile's serve_patches
SERVE_PATCHES = ("dsv41_text_think_end",)


def flow(v) -> str:
    """A value as one line of YAML flow style (what the evaluator's override parser reads back)."""
    s = yaml.safe_dump(v, default_flow_style=True, width=1 << 20).strip()
    return s[:-4].strip() if s.endswith("\n...") else s.removesuffix("...").strip()


def settings(key: str, prof: dict, model_dir: str | None, basic: bool = False) -> dict:
    nn, tp = int(prof.get("nnodes", 1)), int(prof["tp"])
    if nn > 1 and tp != 8 * nn:
        raise SystemExit(f"{key}: nnodes {nn} needs tp {8 * nn} (one server across the hosts), got {tp}")
    if nn == 1 and 8 % tp:
        raise SystemExit(f"{key}: tp {tp} does not divide 8")
    extra = []
    if prof.get("reasoning_parser"):
        extra += ["--reasoning-parser", prof["reasoning_parser"]]
    ovr = []
    chat = dict(prof.get("chat") or {})
    if "max_tokens" in chat:
        ovr.append(f"default_chat_config.max_tokens={int(chat.pop('max_tokens'))}")
    for k, v in chat.items():
        ovr.append(f"+default_chat_config.{k}={flow(v)}")
    client = prof.get("client") or {}
    if "timeout" in client:
        ovr.append(f"+backends.openrouter.timeout={float(client['timeout'])}")
    if "max_concurrency" in client:
        ovr.append(f"backends.openrouter.max_concurrency={int(client['max_concurrency'])}")
    if prof.get("thinking_budget") is not None and not basic:
        if not model_dir:
            raise SystemExit(f"{key}: thinking_budget needs --model-dir")
        out = subprocess.run([sys.executable, os.path.join(HERE, "thinking_budget.py"), model_dir,
                              prof.get("think_end_token") or "</think>"],
                             check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1]
        tb = json.loads(out)
        extra.append("--enable-custom-logit-processor")
        # single-quoted: the override parser reads values as YAML, and the processor must stay a JSON string
        ovr.append(f"+default_chat_config.custom_logit_processor='{tb['processor']}'")
        params = {"thinking_budget": int(prof["thinking_budget"]), "think_end_id": tb["think_end_id"]}
        if tb.get("newline_id") is not None:
            params["newline_id"] = tb["newline_id"]
        ovr.append(f"+default_chat_config.custom_params={flow(params)}")
    if prof.get("answer_refine") not in (None, "", "paper_glm"):
        raise SystemExit(f"{key}: unknown answer_refine {prof['answer_refine']!r} (known: paper_glm)")
    if prof.get("sglang_args"):
        extra += shlex.split(prof["sglang_args"])
    patches = list(prof.get("serve_patches") or [])
    unknown = [p for p in patches if p not in SERVE_PATCHES]
    if unknown:
        raise SystemExit(f"{key}: unknown serve_patches {unknown} (known: {', '.join(SERVE_PATCHES)})")
    if patches and prof.get("env", "base") != "serve":
        raise SystemExit(f"{key}: serve_patches apply to the serving env's SGLang only (env: serve)")
    qdrop = str(prof.get("quant_ignore_drop") or "")
    if qdrop:
        try:
            re.compile(qdrop)
        except re.error as exc:
            raise SystemExit(f"{key}: quant_ignore_drop {qdrop!r} is not a regular expression ({exc})")
    dir_name = str(prof.get("dir_name") or key)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", dir_name):
        raise SystemExit(f"{key}: dir_name {dir_name!r} must be one plain directory name")
    return {
        "SERVED_MODEL": prof["served_name"], "SERVER_TP": str(tp if nn == 1 else 1),
        "EVALS_PER_SERVER": str(int(prof.get("evals_per_server", 1))),
        "CONTEXT_LENGTH": str(int(prof.get("context_length", 32768))),
        "MEM_FRACTION": str(prof.get("mem_fraction", 0.85)),
        "SGLANG_ATTN": prof.get("attention_backend") or "", "SGLANG_EXTRA": shlex.join(extra),
        "EVAL_OVERRIDES": "\n".join(ovr),
        "OW_HF_ID": prof["hf_id"], "OW_REVISION": prof["revision"], "OW_ENV": prof.get("env", "base"),
        "OW_NNODES": str(nn), "OW_TP": str(tp), "OW_REASONING_PARSER": prof.get("reasoning_parser") or "",
        "OW_SERVER_ENV": " ".join(f"{k}={v}" for k, v in (prof.get("server_env") or {}).items()),
        "OW_SERVE_PATCHES": " ".join(patches),
        "OW_ANSWER_REFINE": prof.get("answer_refine") or "",
        "OW_DIR_NAME": dir_name, "OW_QUANT_IGNORE_DROP": qdrop,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("key", nargs="?")
    ap.add_argument("--model-dir")
    ap.add_argument("--file", default=os.path.join(os.path.dirname(HERE), "openweight_models.yaml"))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--json", action="store_true", help="print the settings as JSON instead of shell exports")
    ap.add_argument("--basic", action="store_true", help="skip the thinking-budget processor (no model dir needed)")
    a = ap.parse_args()
    models = yaml.safe_load(open(a.file))["models"]
    if a.list:
        for k, p in models.items():
            print(f"{k:<18} {p['hf_id']:<42} env={p.get('env', 'base'):<6} hosts={p.get('nnodes', 1)} tp={p['tp']}")
        return 0
    if a.key not in models:
        raise SystemExit(f"unknown model {a.key!r}; known: {', '.join(models)}")
    s = settings(a.key, models[a.key], a.model_dir, a.basic)
    if a.json:
        print(json.dumps(s, indent=1))
    else:
        for k, v in s.items():
            print(f"export {k}={shlex.quote(v)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
