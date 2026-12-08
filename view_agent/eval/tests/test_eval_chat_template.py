"""Regression test: the evaluator serves InternVL checkpoints with their own chat template (InternVL3-8B main method).

SGLang picks a built-in conversation template from the model PATH for some families: any path containing "internvl"
gets "internvl-2-5", which moves every image to the front of its message and adds InternVL's default system prompt --
not the template the RL rollouts and the SFT data use (the checkpoint's chat_template.jinja). Nothing fails; the
evaluated prompts are silently different. examples/eval_checkpoint/eval_data_parallel.sh therefore passes
``--chat-template <checkpoint>/chat_template.jinja`` for model_type internvl (CHAT_TEMPLATE overrides, empty = none).
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "examples" / "eval_checkpoint" / "eval_data_parallel.sh"
INTERNVL_DIR = os.environ.get("VGD_TEST_INTERNVL_MODEL", str(REPO / "models" / "InternVL3-8B-hf"))


def test_sglang_guesses_its_own_internvl_template_from_the_path():
    conv_mod = pytest.importorskip("sglang.srt.parser.conversation")
    assert conv_mod.get_conv_template_by_model_path("/ckpt/InternVL3-8B-hf") == "internvl-2-5"
    conv = conv_mod.chat_templates["internvl-2-5"]
    assert conv.image_token_at_prefix and "InternVL" in conv.system_message


def chat_template_block() -> str:
    """The CHAT_TEMPLATE selection of eval_data_parallel.sh, from its comment to the line that applies it."""
    text = SCRIPT.read_text()
    m = re.search(r"^# CHAT_TEMPLATE:.*?^\[ -n \"\$CHAT_TEMPLATE\" \][^\n]*\n", text, re.S | re.M)
    assert m, "CHAT_TEMPLATE block not found in eval_data_parallel.sh"
    return m.group(0)


def sglang_extra(model_dir: Path, **env) -> str:
    prog = ('set -euo pipefail\nSGLANG_EXTRA="--disable-cuda-graph --attention-backend fa3"\n'
            + chat_template_block() + 'printf "%s" "$SGLANG_EXTRA"\n')
    full = {"PATH": os.environ["PATH"], "MODEL_PATH": str(model_dir), "PY": sys.executable, **env}
    return subprocess.run(["bash", "-c", prog], env=full, check=True, capture_output=True, text=True).stdout


def model_dir(tmp: Path, model_type: str, template_file: str) -> Path:
    tmp.mkdir(parents=True)
    (tmp / "config.json").write_text(json.dumps({"model_type": model_type}))
    (tmp / template_file).write_text("{{ messages }}")
    return tmp


def test_eval_script_serves_the_checkpoint_template_for_internvl(tmp_path):
    ivl = model_dir(tmp_path / "InternVL3-8B-hf", "internvl", "chat_template.jinja")
    assert sglang_extra(ivl).endswith(f" --chat-template {ivl}/chat_template.jinja")
    assert "--chat-template" not in sglang_extra(ivl, CHAT_TEMPLATE="")                 # explicit off
    assert sglang_extra(ivl, CHAT_TEMPLATE="/t/other.jinja").endswith(" --chat-template /t/other.jinja")
    qwen = model_dir(tmp_path / "Qwen2.5-VL-7B-Instruct", "qwen2_5_vl", "chat_template.json")
    assert sglang_extra(qwen) == "--disable-cuda-graph --attention-backend fa3"         # unchanged for Qwen


@pytest.mark.skipif(not Path(INTERNVL_DIR, "chat_template.jinja").is_file(), reason="needs the InternVL3-8B-hf checkpoint")
def test_served_template_is_the_rollout_template():
    """The file the evaluator serves is the template the processor (VAGEN's rollouts, LLaMA-Factory's data) applies."""
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(INTERNVL_DIR)
    assert proc.chat_template == Path(INTERNVL_DIR, "chat_template.jinja").read_text()
