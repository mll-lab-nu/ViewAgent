"""Regression test for the output head of InternVL3-hf start models (the InternVL3-8B main-method run).

The Hugging Face checkpoint OpenGVLab/InternVL3-8B-hf stores its own ``lm_head`` and its text config is untied, but its
config.json has no top-level ``tie_word_embeddings``, and transformers resolves the unset key to true. verl's HF export
(``verl.utils.transformers_compat.drop_tied_target_keys``) then drops the trained ``lm_head`` as an alias of the input
embeddings, and every later stage loads a model whose output layer is the embedding matrix -- nothing fails, the model
is silently a different one. The start model therefore sets ``"tie_word_embeddings": false`` at the top level of its
config.json, and ``controller.check_output_head`` refuses a start model that does not.

Tiny random InternVL models on the CPU (a few seconds); skipped when transformers or verl are not importable.
"""
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
safetensors_torch = pytest.importorskip("safetensors.torch")

from view_agent.train.graphrl.vgd.controller import check_output_head  # noqa: E402

VERL_SRC = Path(__file__).resolve().parents[5] / "VAGEN" / "verl"


def tiny_config(top_level_tie):
    """A tiny InternVL3-hf config: untied text config; top-level key absent (None, as on the Hub) or set."""
    from transformers import InternVLConfig, InternVLVisionConfig, Qwen2Config

    text = Qwen2Config(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                       num_key_value_heads=2, vocab_size=1024, tie_word_embeddings=False)
    vision = InternVLVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                                  image_size=[448, 448], patch_size=[14, 14])
    d = InternVLConfig(text_config=text.to_dict(), vision_config=vision.to_dict(), image_token_id=1000).to_dict()
    d.pop("tie_word_embeddings", None)
    if top_level_tie is not None:
        d["tie_word_embeddings"] = top_level_tie
    return d


def write_model(path: Path, top_level_tie, with_lm_head=True) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(tiny_config(top_level_tie)))
    weights = {"language_model.model.embed_tokens.weight": torch.zeros(1024, 64)}
    if with_lm_head:   # the Hub checkpoint's own key names
        weights["language_model.lm_head.weight"] = torch.ones(1024, 64)
    safetensors_torch.save_file(weights, str(path / "model.safetensors"))
    return path


def test_unset_top_level_key_resolves_to_tied(tmp_path):
    """The root cause: the Hub layout (key absent) loads as tied although the text config is untied."""
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(str(write_model(tmp_path / "hub", None)))
    assert cfg.text_config.tie_word_embeddings is False
    assert cfg.tie_word_embeddings is True
    assert AutoConfig.from_pretrained(str(write_model(tmp_path / "prepared", False))).tie_word_embeddings is False


def test_check_output_head(tmp_path):
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        check_output_head(write_model(tmp_path / "hub", None))           # tied config + own lm_head: refused
    check_output_head(write_model(tmp_path / "prepared", False))          # the prepared start model
    check_output_head(write_model(tmp_path / "tied", True, with_lm_head=False))   # a really tied model: fine
    check_output_head(tmp_path / "no_config")                             # no config.json (dry runs): no-op


@pytest.mark.parametrize("top_level_tie, kept", [(None, False), (False, True)], ids=["hub_config", "prepared_config"])
def test_verl_export_keeps_lm_head_only_when_untied(tmp_path, top_level_tie, kept):
    """What verl's HF export does with the trained head: dropped under the Hub config, kept under the prepared one."""
    if str(VERL_SRC) not in sys.path:
        sys.path.insert(0, str(VERL_SRC))
    try:
        from verl.utils.transformers_compat import drop_tied_target_keys
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"verl not importable here: {exc}")
    from transformers import AutoConfig, AutoModelForImageTextToText

    cfg = AutoConfig.from_pretrained(str(write_model(tmp_path / "m", top_level_tie)))
    model = AutoModelForImageTextToText.from_config(cfg)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    head = [k for k in state if k.endswith("lm_head.weight")]
    assert head, "the model has an lm_head parameter"
    state[head[0]] = torch.randn_like(state[head[0]])                     # a trained head, unlike the embeddings
    drop_tied_target_keys(state, model, cfg)
    assert (head[0] in state) is kept
