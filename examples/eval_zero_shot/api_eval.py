#!/usr/bin/env python3
"""The evaluator for API models: `python -m view_agent.eval` with the API key handed to the client only.

    OPENAI_BASE_URL=<OpenAI-compatible endpoint> OPENAI_API_KEY=... FRONTIER_MODEL=<model id> EVAL_TAG=<tag> \
        python examples/eval_zero_shot/api_eval.py --config view_agent/eval/configs/scannet_api_test.yaml \
        [key=value overrides ...]

VAGEN's backend sends OPENROUTER_API_KEY to OpenRouter only and nothing to other endpoints, and the evaluator prints
its resolved config, so a key must never be a config override. This wrapper registers a client factory that adds
OPENAI_API_KEY (else OPENROUTER_API_KEY) when the client is created; without either it is VAGEN's own client.
run_api.sh (same directory) sets the protocol, the corpus, the row counts and the paper table around it.
"""
from __future__ import annotations

import os
import sys

from vagen.evaluation.backends import REGISTRY, build_client_openrouter
from vagen.evaluation.cli import main as vagen_main

import view_agent.harness  # noqa: F401  registers the ivp_history harness
from view_agent.envs import register_with_vagen


def main() -> None:
    register_with_vagen()
    key = os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY") or ""
    if key:
        REGISTRY.register_client("openrouter", lambda cfg: build_client_openrouter({**cfg, "api_key": key}))
    vagen_main()


if __name__ == "__main__":
    sys.exit(main())
