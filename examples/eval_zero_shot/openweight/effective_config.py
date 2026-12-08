#!/usr/bin/env python3
"""The request settings an evaluation actually used: the eval config plus the same overrides, through the evaluator's
own loader (VAGEN cli._load_config), printed as JSON (for the result manifests).

    python openweight/effective_config.py [--config CFG] [--rep-penalty 1.0] [--overrides-env EVAL_OVERRIDES]
        -> {"default_chat_config": {...}, "backend": {model, max_concurrency, timeout, ...}, "run": {...}}
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="view_agent/eval/configs/scannet_test.yaml")
    ap.add_argument("--rep-penalty", default=os.environ.get("REP_PENALTY", "1.0"))
    ap.add_argument("--overrides-env", default="EVAL_OVERRIDES")
    a = ap.parse_args()
    repo = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    for p in (repo, os.path.join(repo, "VAGEN")):   # as eval_data_parallel.sh's PYTHONPATH
        if p not in sys.path:
            sys.path.insert(0, p)
    from omegaconf import OmegaConf
    from vagen.evaluation.cli import _load_config

    ovr = []
    if a.rep_penalty:
        ovr.append(f"+default_chat_config.repetition_penalty={a.rep_penalty}")
    ovr += [o for o in os.environ.get(a.overrides_env, "").splitlines() if o.strip()]
    os.environ.setdefault("VIEWAGENT_ROOT", os.getcwd())
    cfg = _load_config(a.config, ovr)
    chat = OmegaConf.to_container(cfg.get("default_chat_config"), resolve=False) or {}
    if isinstance(chat.get("custom_logit_processor"), str):
        chat["custom_logit_processor"] = f"<serialized processor, {len(chat['custom_logit_processor'])} chars>"
    be = OmegaConf.to_container(cfg.backends.openrouter, resolve=False)
    be.pop("api_key", None)
    run = OmegaConf.to_container(cfg.get("run"), resolve=False)
    print(json.dumps({"config": a.config, "overrides": ovr, "default_chat_config": chat, "backend": be, "run": run},
                     indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
