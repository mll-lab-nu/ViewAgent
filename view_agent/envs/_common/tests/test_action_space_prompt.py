"""The ACTION SPACE prompt is one mode-aware section, worded per corpus."""
from __future__ import annotations

import pytest

from view_agent.envs._common.parse import ParsedAction
from view_agent.envs.ai2thor.ai2thor_ivp.env import Ai2ThorIVPStructured
from view_agent.envs.habitat_gs._common.manipulator import HabitatGSViewManipulator
from view_agent.envs.habitat_gs.habitat_gs_ivp.env import HabitatGSIVPStructured
from view_agent.envs.scannet.scannet_ivp.env import ScanNetIVPStructured


def _bare_env(cls, **overrides):
    """An instance without __init__: only the attributes the prompt reads are set."""
    values = {
        "step_translation": 0.5,
        "step_rotation_deg": 30.0,
        "is_discrete": True,
        "is_snap_every_step": True,
        "image_y_down": True,
        "pitch_limit_deg": 60.0,
        "action_only_mode": True,
        "allow_rotate": False,
        "camera_local_movement": True,
        # The magnitude knobs are read even for the fixed-step actions; ToolEnv.__init__ defaults.
        "continuous_actions": False,
        "integer_rotation_deg": True,
        "max_translation_m": 3.0,
        "max_rotation_deg": 90.0,
    }
    values.update(overrides)
    env = cls.__new__(cls)
    for name, value in values.items():
        setattr(env, name, value)
    return env


@pytest.mark.parametrize(
    ("cls", "mode_detail", "coordinates", "snap_detail"),
    [
        (ScanNetIVPStructured, "full camera-local translation", "horizontal plane is XY; world up is +Z", "c2w Euler XYZ angles"),
        (Ai2ThorIVPStructured, "full camera-local translation", "horizontal plane is XY; world up is +Z", "controller yaw, pitch, and roll"),
        (HabitatGSIVPStructured, "native Habitat viewer movement", "horizontal plane is XY; world up is +Z", "controller yaw and pitch"),
    ],
)
def test_legacy_prompt_is_one_mode_aware_action_space(cls, mode_detail, coordinates, snap_detail):
    prompt = _bare_env(cls)._tool_instruction

    assert prompt.startswith("ACTION SPACE\n------------")
    assert "LEGACY_V1" not in prompt
    assert "DISCRETE, SNAPPED" not in prompt
    assert mode_detail in prompt
    assert coordinates in prompt
    assert snap_detail in prompt
    assert prompt.count("0.5 meters") == 1
    assert prompt.count("30.0 degrees") == 1
    assert prompt.count("This action is terminal") == 1
    assert "SUPPORTED ACTIONS" not in prompt
    assert "DISCRETE MODE" not in prompt
    assert "GROUND-PLANE MOVEMENT" not in prompt
    assert "taken.- The episode" not in prompt


@pytest.mark.parametrize(
    ("cls", "movement_detail", "vertical_detail"),
    [
        (ScanNetIVPStructured, "horizontal heading", "move along world +Z"),
        (Ai2ThorIVPStructured, "yaw-only horizontal heading", "move along world +Z"),
        (HabitatGSIVPStructured, "yaw-only horizontal heading", "move along world +Z"),
    ],
)
def test_default_prompt_explains_each_environment_axes(cls, movement_detail, vertical_detail):
    prompt = _bare_env(cls, camera_local_movement=False)._tool_instruction

    assert prompt.startswith("ACTION SPACE\n------------")
    assert "GROUND_PLANE_V1" not in prompt
    assert movement_detail in prompt
    assert vertical_detail in prompt


@pytest.mark.parametrize("cls", [ScanNetIVPStructured, Ai2ThorIVPStructured, HabitatGSIVPStructured])
def test_prompt_reports_disabled_snap_knob(cls):
    prompt = _bare_env(cls, is_snap_every_step=False)._tool_instruction

    assert "Rotation snapping: disabled" in prompt
    assert "`is_snap_every_step=false`" in prompt


@pytest.mark.parametrize("cls", [ScanNetIVPStructured, Ai2ThorIVPStructured, HabitatGSIVPStructured])
def test_non_discrete_mode_disables_snapping_even_if_requested(cls):
    prompt = _bare_env(cls, is_discrete=False, is_snap_every_step=True)._tool_instruction

    assert "`is_discrete=false`" in prompt


@pytest.mark.parametrize("cls", [ScanNetIVPStructured, Ai2ThorIVPStructured])
def test_allow_rotate_controls_roll_action_vocabulary(cls):
    without_roll = _bare_env(cls, allow_rotate=False, action_only_mode=False)
    with_roll = _bare_env(cls, allow_rotate=True, action_only_mode=False)

    assert "- rotate_ccw:" not in without_roll._tool_instruction
    assert "- rotate_cw:" not in without_roll._tool_instruction
    assert "- rotate_ccw:" in with_roll._tool_instruction
    assert "- rotate_cw:" in with_roll._tool_instruction


def test_habitat_never_offers_roll():
    env = _bare_env(HabitatGSIVPStructured, allow_rotate=True, action_only_mode=False)

    assert "- rotate_ccw:" not in env._tool_instruction
    assert "roll is unavailable" in env._tool_instruction
    assert "rotate_cw" not in env._keymap


@pytest.mark.parametrize("cls", [ScanNetIVPStructured, Ai2ThorIVPStructured])
def test_allow_rotate_false_rejects_roll_even_outside_action_only_mode(cls):
    env = _bare_env(cls, allow_rotate=False, action_only_mode=False)

    result = env._execute_action(ParsedAction("rotate_cw", None))

    assert result["success"] is False
    assert "allow_rotate=false" in result["result"]


def test_habitat_snap_knob_controls_actual_camera_quantization():
    snapped = HabitatGSViewManipulator(yaw_deg=17.0, pitch_deg=11.0, discrete=True, is_snap_every_step=True)
    unsnapped = HabitatGSViewManipulator(yaw_deg=17.0, pitch_deg=11.0, discrete=True, is_snap_every_step=False)

    assert (snapped.yaw, snapped.pitch) == (30.0, 0.0)
    assert (unsnapped.yaw, unsnapped.pitch) == (17.0, 11.0)
    unsnapped.turn_left()
    assert unsnapped.yaw == 47.0


@pytest.mark.parametrize("cls", [ScanNetIVPStructured, Ai2ThorIVPStructured, HabitatGSIVPStructured])
def test_proxy_reset_info_exports_scene_identity_as_rollout_metadata(cls):
    env = cls.__new__(cls)
    env.tol_trans_l2_m = None
    env.tol_rot_l2_deg = None
    env.camera_local_movement = True

    info = env._info_reset({"scene_id": "scene-test", "sample_id": "sample-test"}, 7)

    assert info["rollout_metadata"] == {"scene_id": "scene-test", "sample_id": "sample-test", "jsonl_idx": 7}
