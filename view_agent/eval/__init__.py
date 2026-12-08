"""Evaluation = VAGEN's evaluator plus ViewAgent's environments and harnesses.

    python -m view_agent.eval --config view_agent/eval/configs/suite/scannet_test.yaml \
        backends.openrouter.model=google/gemini-3.8-flash

The entry point registers the nine environments and the ``ivp_history`` harness with
VAGEN and then hands over to ``vagen.evaluation.cli``; configs, CLI overrides, output
layout and ``summary.json`` are VAGEN's (see VAGEN/vagen/evaluation/README.md).
"""
