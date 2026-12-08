"""Golden tests: a generated SFT planning sample IS the concat-harness transcript.

1. Text + images: the sample's messages equal, message by message, what VAGEN's
   ``ConcatHarness`` (through ``run_episode`` / ``ScoringSeam`` / ``GymEnvAdapter`` /
   ``TurnLimit``, exactly the training rollout path) hands the model when the env replays
   the same actions -- system prompt, reset observation, every per-turn observation, the
   ``<image>`` positions, and the image pixels in order.
2. Tokens (needs the model's processor + LLaMA-Factory; skipped otherwise): LLaMA-Factory's
   encoding of the sample (the template ``launch_sft`` picks for the model family, on the
   dataset view ``launch_sft.lf_dataset_dir`` gives it) equals the processor's rendering of
   the harness conversation token for token -- Qwen2.5-VL (``VGD_TEST_MODEL``) and InternVL3-hf
   (``VGD_TEST_INTERNVL_MODEL``).
3. The recording env inside the same rollout path writes a record whose transitions are
   the executed turns.
"""
import asyncio
import copy
import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from view_agent.train.graphrl.vgd.conversation import (
    DEFAULT_ENV_CONFIG, ConversationBuilder, EnvFactory, FrameServer, SceneIndex,
)
from view_agent.train.graphrl.vgd.graph import GraphConfig, ViewGraph
from view_agent.train.graphrl.vgd.sft_data import PlanningConfig, plan_specs_for_scene

MODEL_DIR = os.environ.get("VGD_TEST_MODEL", str(Path(__file__).resolve().parents[5] / "models" / "Qwen2.5-VL-7B-Instruct"))
INTERNVL_DIR = os.environ.get("VGD_TEST_INTERNVL_MODEL", str(Path(__file__).resolve().parents[5] / "models" / "InternVL3-8B-hf"))
LF_SRC = Path(__file__).resolve().parents[5] / "LLaMA-Factory" / "src"


class ScriptedClient:
    """The harness's client: returns the scripted responses, records each request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.rewards = []

    async def create(self, messages, **kw):
        self.calls.append(copy.deepcopy([{k: v for k, v in m.items() if k != "images"} for m in messages]))
        self.images = [list(m.get("images") or []) for m in messages]
        text = self.responses.pop(0)
        return SimpleNamespace(text=text, call_id=len(self.calls), usage=SimpleNamespace(response_tokens=0),
                               is_empty=False, token_ids=None, tokenizer=None)

    def size(self, msgs):
        return 0

    def reward_call(self, call_id, reward):
        self.rewards.append((call_id, reward))


def _text(content):
    if isinstance(content, str):
        return content
    return "".join(p["text"] if p.get("type") == "text" else "<image>" for p in content)


def _run_harness(env_cls, cfg, views, responses, seed=0):
    from vagen.envs import build_env
    from vagen.envs._common.adapter import GymEnvAdapter
    from vagen.harness import build_harness
    from vagen.rollout.runner import run_episode

    wrapped = build_env(env_cls, cfg, max_turns=int(cfg.get("max_turns", 10)))
    base = wrapped
    while not hasattr(base, "renderer") or type(base).__name__ == "TurnLimit":
        base = base.env
    base.renderer = FrameServer(base)
    base.renderer.expect(views)
    adapter = GymEnvAdapter(wrapped, "ScanNetIVP", {})
    client = ScriptedClient(responses)
    result = asyncio.run(run_episode(adapter, build_harness("concat"), client, seed=seed, max_turns=10))
    return client, result, base


@pytest.fixture(scope="module")
def golden(world, tmp_path_factory):
    g = ViewGraph(None, GraphConfig(copy_images=False))
    rng = random.Random(5)
    for i in range(30):
        g.add_episode(world.episode(i % len(world.rows), world.random_groups(rng.randint(4, 8), rng)))
    scenes = SceneIndex([str(world.jsonl)])
    work = tmp_path_factory.mktemp("golden")
    builder = ConversationBuilder(EnvFactory(), scenes, work)
    scene = g.scenes()[0]
    specs = plan_specs_for_scene(g, scene, sorted(g.scene_nodes()[scene]), world.replayer,
                                 PlanningConfig(per_scene=3, oversample=2), random.Random(0))
    spec = specs[0][0]
    conv = builder.build([spec], tag="golden")[0]
    assert conv is not None
    return conv, spec, work / "rows_golden.jsonl"


def test_sample_equals_concat_harness_transcript(golden):
    from view_agent.envs.scannet.scannet_ivp.env import ScanNetIVP

    conv, spec, rows = golden
    cfg = {**DEFAULT_ENV_CONFIG, "jsonl_path": str(rows), "client_url": "http://unused.invalid"}
    responses = [m["content"] for m in conv.messages if m["role"] == "assistant"]
    client, result, _env = _run_harness(ScanNetIVP, cfg, spec.views, responses)
    assert result.terminated and result.info.get("success") is True
    harness_msgs = client.calls[-1] + [{"role": "assistant", "content": responses[-1]}]
    assert [m["role"] for m in harness_msgs] == [m["role"] for m in conv.messages]
    for hm, sm in zip(harness_msgs, conv.messages):
        assert _text(hm["content"]) == sm["content"]
    # every request is a prefix of the final conversation (concat keeps the whole history)
    for k, req in enumerate(client.calls):
        assert [_text(m["content"]) for m in req] == [m["content"] for m in conv.messages[: len(req)]]
    # images, in <image> order, pixel-identical to the sample's files at the observation size
    h_imgs = [im for per_msg in client.images for im in per_msg]
    assert len(h_imgs) == len(conv.images)
    for him, path in zip(h_imgs, conv.images):
        ref = Image.open(path).convert("RGB")
        if ref.size != him.size:
            ref = ref.resize(him.size, resample=Image.Resampling.LANCZOS)
        assert np.array_equal(np.asarray(him.convert("RGB")), np.asarray(ref))


def test_recording_env_in_rollout_path(golden, tmp_path):
    from view_agent.train.graphrl.vgd.record_env import RecordingScanNetIVP
    from view_agent.train.graphrl.vgd.trajectories import iter_records, observations

    conv, spec, rows = golden
    cfg = {**DEFAULT_ENV_CONFIG, "jsonl_path": str(rows), "client_url": "http://unused.invalid",
           "vgd_record": {"dir": str(tmp_path / "traj"), "tag": "iter0"}}
    responses = [m["content"] for m in conv.messages if m["role"] == "assistant"]
    client, result, env = _run_harness(RecordingScanNetIVP, cfg, spec.views, responses)
    recs = list(iter_records(tmp_path / "traj"))
    assert len(recs) == 1
    rec = recs[0]
    assert rec["success"] is True and rec["submitted"] is True and rec["tag"] == "iter0"
    assert rec["system_prompt"] == conv.messages[0]["content"] and rec["reset_obs"] == conv.messages[1]["content"]
    obs, trans = observations(rec)
    assert [t.actions for t in trans] == [tuple(g) for g in spec.turns]
    for (q, _img), o in zip(spec.views, obs[1:]):
        assert np.allclose(q, o.pose, atol=1e-9)
        assert Path(o.image).is_file()
    # the recorded per-turn observation text is the transcript's
    users = [m["content"] for m in conv.messages if m["role"] == "user"][1:]
    assert [t["obs"] for t in rec["turns"][: len(users)]] == users


@pytest.mark.parametrize("model_dir", [MODEL_DIR, INTERNVL_DIR], ids=["qwen2_5_vl", "internvl3"])
def test_lf_tokens_equal_vagen_render(golden, model_dir, tmp_path):
    if not Path(model_dir, "preprocessor_config.json").is_file() or not LF_SRC.is_dir():
        pytest.skip(f"needs the processor of {model_dir} and the LLaMA-Factory checkout")
    os.environ.setdefault("DISABLE_VERSION_CHECK", "1")
    sys.path.insert(0, str(LF_SRC))
    try:
        from llamafactory.data import get_template_and_fix_tokenizer
        from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
        from llamafactory.hparams import get_train_args  # noqa: F401  (import check)
        from llamafactory.hparams import DataArguments, ModelArguments
        from llamafactory.model import load_tokenizer
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"LLaMA-Factory not importable here: {exc}")
    from vagen.models import build_model_adapter

    from view_agent.train.graphrl.vgd.launch_sft import lf_dataset_dir, lf_template

    conv, spec, rows = golden
    margs = ModelArguments(model_name_or_path=model_dir)
    tok_mod = load_tokenizer(margs)
    tokenizer, processor = tok_mod["tokenizer"], tok_mod["processor"]
    dargs = DataArguments(template=lf_template(model_dir), cutoff_len=16384)
    template = get_template_and_fix_tokenizer(tokenizer, dargs)
    proc = SupervisedDatasetProcessor(template=template, tokenizer=tokenizer, processor=processor, data_args=dargs)
    images = [Image.open(p).convert("RGB") for p in conv.images]
    msgs = conv.messages
    # the sample as LLaMA-Factory reads it: the dataset view launch_sft gives it for this template
    data = tmp_path / "sft_data"
    data.mkdir()
    (data / "vgd_planning.json").write_text(json.dumps([{"messages": msgs, "images": list(map(str, conv.images))}]))
    (data / "dataset_info.json").write_text(json.dumps({"vgd_planning": {
        "file_name": "vgd_planning.json", "formatting": "sharegpt", "columns": {"messages": "messages", "images": "images"},
        "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant",
                 "system_tag": "system"}}}))
    lf_msgs = json.loads((lf_dataset_dir(data, dargs.template, tmp_path / "sft") / "vgd_planning.json").read_text())[0]["messages"]
    lf_ids, labels = proc._encode_data_example(prompt=lf_msgs[1:-1], response=lf_msgs[-1:], system=lf_msgs[0]["content"],
                                               tools=None, images=images, videos=[], audios=[])
    # VAGEN: the processor's chat template over the harness messages (content parts, images in order)
    def parts(text):
        out = []
        for i, seg in enumerate(text.split("<image>")):
            if i:
                out.append({"type": "image"})
            if seg:
                out.append({"type": "text", "text": seg})
        return out

    vmsgs, k = [], 0
    for m in msgs:
        n = m["content"].count("<image>")
        content = parts(m["content"]) if m["role"] != "assistant" else m["content"]
        vmsgs.append({"role": m["role"], "content": content, "images": images[k: k + n]})
        k += n
    adapter = build_model_adapter("auto", tokenizer, processor)     # the family's adapter, as the RL rollouts
    v_ids, v_imgs = adapter.render(vmsgs, opening=True)
    gen_prompt = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    assert v_ids[-len(gen_prompt):] == gen_prompt
    assert v_ids[: -len(gen_prompt)] == list(lf_ids)
    # the trained tokens are exactly the assistant turns (+ their <|im_end|>\n)
    n_trained = sum(1 for x in labels if x != -100)
    want = sum(len(tokenizer.encode(m["content"] + "<|im_end|>\n", add_special_tokens=False))
               for m in msgs if m["role"] == "assistant")
    assert n_trained == want
