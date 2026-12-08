"""The default IVP speaks the ViewAgent (paper-era) interface the released checkpoints were trained on."""
from __future__ import annotations

import asyncio

import pytest

from view_agent.envs._common.parse import FormatRegistry, get_format_instruction
from view_agent.envs.ai2thor.ai2thor_ivp.env import Ai2ThorIVP
from view_agent.envs.habitat_gs.habitat_gs_ivp.env import HabitatGSIVP
from view_agent.envs.scannet.scannet_ivp.env import ScanNetIVP
from view_agent.envs.scannet.scannet_ivp.legacy import LEGACY_SYSTEM_PROMPT


def _bare_env(cls, **overrides):
    values = {
        "step_translation": 0.5, "step_rotation_deg": 30.0, "is_discrete": True,
        "is_snap_every_step": True, "pitch_limit_deg": 60.0, "action_only_mode": True,
        "allow_rotate": False, "max_turns": 10, "format": "action_legacy",
    }
    values.update(overrides)
    env = cls.__new__(cls)
    for name, value in values.items():
        setattr(env, name, value)
    return env


def _prompt(env) -> str:
    return asyncio.run(env.system_prompt())["obs_str"]


@pytest.mark.parametrize("cls", [ScanNetIVP, Ai2ThorIVP])
def test_system_prompt_is_the_released_transcript(cls):
    expected = LEGACY_SYSTEM_PROMPT.format(max_turns=10, step_t="0.5", step_r="30.0").strip()
    assert _prompt(_bare_env(cls)) == expected


def test_turn_limit_and_steps_are_filled_in():
    text = _prompt(_bare_env(ScanNetIVP, max_turns=7, step_translation=0.25, step_rotation_deg=15.0))
    assert "within 7 turns" in text and "by 0.25 meters" in text and "by 15.0 degrees" in text


def test_habitat_gs_prompt_has_its_camera_model_and_rounded_steps():
    text = _prompt(_bare_env(HabitatGSIVP, step_translation=0.6501199, step_rotation_deg=30.0))
    assert "strafe left on the ground plane by 0.65 meters." in text
    assert "CAMERA MODEL" in text and "There is no roll action" in text
    assert "- translation step: 0.65 meters" in text and "- rotation step: 30 degrees" in text
    assert "taken.\n- The episode terminates" in text


@pytest.mark.parametrize("cls", [ScanNetIVP, Ai2ThorIVP, HabitatGSIVP])
def test_vocabulary_is_the_current_camera_with_answer(cls):
    env = _bare_env(cls)
    assert env._action_only_allowed[-1] == "answer"
    assert "submit" not in env._action_only_allowed
    assert not {"rotate_cw", "rotate_ccw"} & set(env._action_only_allowed)   # no roll


def test_eval_mode_prompt_uses_the_public_repo_text():
    text = _prompt(_bare_env(ScanNetIVP, format="eval_mode"))
    assert get_format_instruction("eval_mode", action_example="action_1|action_2|action_3...") in text


@pytest.mark.parametrize("fmt", ["action_legacy", "eval_mode"])
def test_paper_formats_parse_think_optional_action(fmt):
    r = FormatRegistry.parse(fmt, "<think>go</think><action>move_forward|turn_left</action>")
    assert r["ok"] and r["answer"] == "move_forward|turn_left" and r["format_correct"] and r["reasoning"] == "go"
    r = FormatRegistry.parse(fmt, "<action>answer(1,2,3,4,5,6)</action>")
    assert r["ok"] and r["format_correct"]
    r = FormatRegistry.parse(fmt, "sure: <ACTION>move_up</ACTION> trailing")
    assert r["ok"] and r["answer"] == "move_up" and not r["format_correct"]
    assert not FormatRegistry.parse(fmt, "<answer>move_up</answer>")["ok"]


def test_answer_parses_to_the_terminal_action_and_validates():
    env = _bare_env(ScanNetIVP)
    ok, actions = env._parse_action_str("<action>move_forward|answer(1,2,3,4,5,6)</action>", format="action_legacy")
    assert ok and [a.name for a in actions] == ["move_forward", "submit"]
    env._has_active_camera = True
    assert env._validate_action(actions[1]) is None
    assert env._validate_action(actions[0]) is None


def test_structured_formats_are_rejected():
    with pytest.raises(ValueError, match="ViewAgent interface"):
        ScanNetIVP({"format": "grail", "jsonl_path": "/nonexistent"})
