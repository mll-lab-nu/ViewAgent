"""P2V / V2P under the paper's interface: App. A.6 system prompt and answer(x) in <action>."""
from __future__ import annotations

import asyncio
import json

import pytest
from PIL import Image

from view_agent.envs._common.parse import parse_no_tool_action_str
from view_agent.envs.scannet.scannet_p2v.env import ScanNetP2V
from view_agent.envs.scannet.scannet_v2p.env import ScanNetV2P

PAPER_SYSTEM_PROMPT = (
    "You are a spatial reasoning agent. You are given a question and a set of images. You need to answer "
    "the question based on the images.\nYou can think first, which is optional, then answer, respond in this "
    "format:\n<think>...</think><action>answer(x)</action>\nwhere x is A, B, C, or D."
)


@pytest.mark.parametrize("reply,expected", [
    ("<think>the view turns right</think><action>answer(C)</action>", (True, "C")),
    ("<action>answer(b)|</action>", (True, "B")),                       # think optional, trailing | ok
    ("I pick: <action>answer( D )</action> done", (True, "D")),          # lenient container (paper eval_mode)
    ("<action>B</action>", (False, "")),                                # must be answer(x)
    ("<action>answer(A)|answer(B)</action>", (False, "")),              # exactly one action
    ("<action>answer()</action>", (False, "")),
    ("<answer>B</answer>", (False, "")),
])
@pytest.mark.parametrize("fmt", ["action_legacy", "eval_mode"])
def test_paper_mcq_parse(fmt, reply, expected):
    assert parse_no_tool_action_str(reply, fmt) == expected


def _write(tmp_path, gt="C", n_images=6):
    for i in range(n_images):
        Image.new("RGB", (512, 512), (i * 30, 0, 0)).save(tmp_path / f"im{i}.png")
    row = {"scene_id": "scene0000_00", "sample_id": "s0", "gt_answer": gt,
           "prompt": "Given the initial view <image> and a top-down reference <image>, ... A. <image>\nB. <image>\n"
                     "C. <image>\nD. <image>",
           "image_path": [f"im{i}.png" for i in range(n_images)]}
    path = tmp_path / "p2v.jsonl"
    path.write_text(json.dumps(row) + "\n")
    return path


@pytest.mark.parametrize("cls", [ScanNetP2V, ScanNetV2P])
def test_paper_prompt_256_images_and_scoring(tmp_path, cls):
    env = cls({"jsonl_path": str(_write(tmp_path)), "format": "action_legacy", "image_size": [256, 256],
               "is_snap_every_step": False})
    assert asyncio.run(env.system_prompt())["obs_str"] == PAPER_SYSTEM_PROMPT
    obs, info = asyncio.run(env.reset(0))
    assert "(Note:" not in obs["obs_str"]                      # the paper's full P2V prompt has no snap note
    assert [im.size for im in obs["multi_modal_input"]["<image>"]] == [(256, 256)] * 6
    _, reward, done, info = asyncio.run(env.step("<think>x</think><action>answer(C)</action>"))
    assert done and info["success"] and reward == pytest.approx(1.1)
    asyncio.run(env.reset(0))
    _, reward, done, info = asyncio.run(env.step("<action>answer(A)</action>"))
    assert done and not info["success"] and reward == pytest.approx(0.1)


def test_answer_format_prompt_is_unchanged(tmp_path):
    env = ScanNetP2V({"jsonl_path": str(_write(tmp_path)), "format": "answer"})
    text = asyncio.run(env.system_prompt())["obs_str"]
    assert "<answer>X</answer>" in text and "answer(x)" not in text
