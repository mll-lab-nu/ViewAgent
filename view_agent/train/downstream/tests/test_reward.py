"""Reward of the downstream GRPO runs (paper App. D.2): weighted binary format + answer, first-character match.

P2V / V2P: r = 0.1 * format + 0.9 * answer; MindCube: r = 0.2 * format + 0.8 * answer. The environments are the ones
the runs train with (the env configs of env_yamls.TASKS), so these are the rewards of the actual rollouts.
"""
from __future__ import annotations

import asyncio
import copy

import pytest

from view_agent.envs.mindcube.env import MindCube, build_question_prompt, build_system_prompt
from view_agent.envs.scannet.scannet_p2v.env import ScanNetP2V
from view_agent.envs.scannet.scannet_v2p.env import ScanNetV2P
from view_agent.train.downstream.env_yamls import TASKS

# reply -> (format ok, parsed letter or None); key is "C" below
REPLIES = [
    ("<think>the camera turns right, so C</think><action>answer(C)</action>", True, "C"),
    ("<think>x</think>\n<action>answer(C)</action>", True, "C"),
    ("<action>answer(C)</action>", True, "C"),                       # think optional (the paper's eval_mode)
    ("<action>answer(c)</action>", True, "C"),                       # case-insensitive
    ("<action>answer( C )|</action>", True, "C"),                    # spaces, a trailing separator
    ("<ACTION>answer(C)</ACTION>", True, "C"),                       # tags case-insensitive
    ("<action>answer(Couch)</action>", True, "C"),                   # first-character match of the argument
    ("I think C. <action>answer(C)</action> done", True, "C"),       # text around the tags tolerated
    ("<action>answer(C)</action><action>answer(A)</action>", True, "C"),   # the first <action> block is read
    ("<think>C</think><action>answer(A)</action>", True, "A"),       # well-formed, wrong
    ("<action>C</action>", False, None),                             # the action must be answer(x)
    ("<action>answer()</action>", False, None),
    ("<action>answer(A)|answer(C)</action>", False, None),           # exactly one action
    ("<action>move_forward</action>", False, None),
    ("<answer>C</answer>", False, None),                             # another tag
    ("The answer is C.", False, None),
    ("<think>C</think><action>answer(C)", False, None),              # unclosed action
    ("", False, None),
]

# MindCube also takes the letter alone or the letter with its option text (view_agent/envs/mindcube/env.py: the
# untrained model answers that way on MindCube; the paper's answer(x) rule would give it no reward at all)
MINDCUBE_REPLIES = [(r, True, "C") if r == "<action>C</action>" else (r, ok, letter) for r, ok, letter in REPLIES] + [
    ("<think>the window is left</think><action>C. Window</action>", True, "C"),
    ("<action>c) window</action>", True, "C"),
    ("<action> C: Window |</action>", True, "C"),
    ("<think>a</think><action>B. No</action>", True, "B"),
    ("<action>Yes</action>", False, None),
    ("<action>E</action>", False, None),                              # not an option letter
    ("<action>C, D</action>", False, None),
    ("<action>Couch</action>", False, None),                          # a word, not a letter
    ("<action>C|D</action>", False, None),                            # two actions
    ("<action>C D</action>", False, None),                            # two letters
    ("<action>After the turn the window is left</action>", False, None),   # a word starting with A is not answer A
    ("<action>A window</action>", False, None),
    ("<action>answer(C)|B</action>", False, None),
]


@pytest.mark.parametrize("reply,fmt_ok,letter", REPLIES + [("<action>C. Window</action>", False, None),
                                                           ("<action>c) window</action>", False, None)])
def test_p2v_v2p_parse_is_the_paper_rule(reply, fmt_ok, letter):
    """The MindCube forms do not leak into P2V / V2P: the ScanNet evaluation's parser, unchanged."""
    from view_agent.envs._common.parse import parse_no_tool_action_str
    from view_agent.envs.mindcube.env import parse_mindcube_answer

    ok, ans = parse_no_tool_action_str(reply, "action_legacy")
    assert ok == fmt_ok and (not ok or ans[0] == letter)
    if ok:                                                            # whatever answer(x) parses, MindCube parses alike
        assert parse_mindcube_answer(reply, "eval_mode") == (ok, ans)


def _p2v_env(scannet, cls=ScanNetP2V, name="path_to_view_train.jsonl"):
    cfg = copy.deepcopy(TASKS["p2v_v2p"]["config"])
    return cls({"jsonl_path": str(scannet / name), **cfg})


def _mc_env(mindcube):
    cfg = copy.deepcopy(TASKS["mindcube"]["config"])
    return MindCube({"jsonl_path": str(mindcube / "raw" / "MindCube_train.jsonl"), "dataset_root": str(mindcube), **cfg})


def _score(env, seed, reply):
    asyncio.run(env.reset(seed))
    _, reward, done, info = asyncio.run(env.step(reply))
    assert done
    return reward, info


def _seed_with_key(env_rows_key, key="C"):
    return next(i for i, k in enumerate(env_rows_key) if k == key)


def test_task_presets_are_the_paper_weights():
    assert (TASKS["p2v_v2p"]["config"]["format_reward"], TASKS["p2v_v2p"]["config"]["answer_reward"]) == (0.1, 0.9)
    assert (TASKS["mindcube"]["config"]["format_reward"], TASKS["mindcube"]["config"]["answer_reward"]) == (0.2, 0.8)
    assert TASKS["p2v_v2p"]["config"]["format"] == "action_legacy"          # = the scannet_dev / scannet_test eval configs
    assert TASKS["mindcube"]["config"]["format"] == "eval_mode"             # = the paper's MindCube env


@pytest.mark.parametrize("cls,name", [(ScanNetP2V, "path_to_view_train.jsonl"), (ScanNetV2P, "view_to_path_train.jsonl")])
@pytest.mark.parametrize("reply,fmt_ok,letter", REPLIES)
def test_p2v_v2p_reward(scannet, cls, name, reply, fmt_ok, letter):
    env = _p2v_env(scannet, cls, name)
    seed = 2                                                               # rows cycle A, B, C, D: row 2 is "C"
    reward, info = _score(env, seed, reply)
    correct = fmt_ok and letter == "C"
    assert info["success"] == correct
    assert reward == pytest.approx(0.1 * fmt_ok + 0.9 * correct)
    assert info["format_reward"] == pytest.approx(0.1 * fmt_ok)


@pytest.mark.parametrize("reply,fmt_ok,letter", MINDCUBE_REPLIES)
def test_mindcube_reward(mindcube, reply, fmt_ok, letter):
    env = _mc_env(mindcube)
    seed = 2                                                               # among_obj_0_q2: key "C"
    reward, info = _score(env, seed, reply)
    correct = fmt_ok and letter == "C"
    assert info["success"] == correct
    assert reward == pytest.approx(0.2 * fmt_ok + 0.8 * correct)


def test_reward_range_and_answer_needs_format(scannet, mindcube):
    # max = 1.0 for both tasks; a correct letter without a valid format earns nothing
    assert _score(_p2v_env(scannet), 2, "<action>answer(C)</action>")[0] == pytest.approx(1.0)
    assert _score(_mc_env(mindcube), 2, "<action>answer(C)</action>")[0] == pytest.approx(1.0)
    assert _score(_p2v_env(scannet), 2, "answer(C)")[0] == 0.0
    assert _score(_mc_env(mindcube), 2, "C")[0] == 0.0
    # P2V / V2P keep the paper's answer(x) rule: the letter alone is a format error there
    assert _score(_p2v_env(scannet), 2, "<action>C</action>")[0] == 0.0
    assert _score(_mc_env(mindcube), 2, "<action>C</action>")[0] == pytest.approx(1.0)


def test_mindcube_prompt_and_images(mindcube):
    env = _mc_env(mindcube)
    sys_prompt = asyncio.run(env.system_prompt())["obs_str"]
    assert sys_prompt == build_system_prompt("eval_mode")
    assert sys_prompt.startswith("[Task]\nYour task is to analyze the spatial arrangement of objects in the scene")
    assert "[Answer Instruction]\nYou can think first (optional), then answer. Respond in EXACTLY this format:" in sys_prompt
    assert "<think>your reasoning here</think><action>answer(x)</action>" in sys_prompt
    assert sys_prompt.rstrip().endswith("where x is A, B, C, or D.")
    obs, info = asyncio.run(env.reset(0))
    imgs = obs["multi_modal_input"]["<image>"]
    assert [im.size for im in imgs] == [(512, 512)] * 4                     # among: 4 views, resized as the paper
    assert obs["obs_str"] == build_question_prompt(env.current_item["question"], 4)
    assert obs["obs_str"].startswith("[Question]\n<image> <image> <image> <image>\nBased on these images")
    assert obs["obs_str"].count("<image>") == len(imgs)
    assert info["jsonl_idx"] == 0 and info["setting"] == "among"


def test_mindcube_split_by_name_and_missing_view(mindcube):
    env = MindCube({"data_path": str(mindcube), "split": "test"})
    assert env.total_lines == 1 and (env.format_reward, env.answer_reward) == (0.2, 0.8)
    obs, _ = asyncio.run(env.reset(1))
    assert obs["obs_str"].count("<image>") == 2
    assert _score(env, 0, "<think>no</think><action>answer(B)</action>")[0] == pytest.approx(1.0)
    (mindcube / "other_all_image/among/test0/view_1.jpg").unlink()
    with pytest.raises(FileNotFoundError):                                 # never a question with a view missing
        asyncio.run(env.reset(0))
    with pytest.raises(ValueError):
        MindCube({"data_path": str(mindcube), "split": "val"})


def test_mindcube_is_registered():
    from view_agent.envs import get_env_cls

    assert get_env_cls("MindCube") is MindCube
