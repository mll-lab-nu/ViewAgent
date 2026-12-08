"""The paper's IVP protocol in the default setting (``protocol: paper``).

Checks, without a render service (renders are faked and recorded):
the default action space's semantics and the +/-60 deg pitch clamp, rotation snapping and No-Snap,
the inclusive uniform 0.5 m / 30 deg threshold, the 4-action budget and atomic turns, the
reward 1[success] + 0.1 1[format], the 10-turn budget, answer(...) parsing, No-Submit
scoring, the intrinsics used for native 256-pixel renders, and the prompt text.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from view_agent.envs._common.corpus_schema import MOVEMENT_FLAG_KEY
from view_agent.envs._common.geometry import c2w_extrinsic_to_se3, c2w_se3_to_extrinsic, geodesic_angle_deg
from view_agent.envs._common.ivp_paper import PAPER_PROTOCOL, apply_protocol_preset
from view_agent.envs.scannet._common.manipulator import ViewManipulator
from view_agent.envs.scannet._common.pose_utils import default_intrinsics
from view_agent.envs.scannet.scannet_ivp.env import ScanNetIVP

# Initial camera: at (1, 2, 1.5), level (pitch 0), facing world +Y. ScanNet c2w Euler XYZ:
# rx = -90 + pitch, ry = 0 (no roll), rz = heading.
INIT = (1.0, 2.0, 1.5, -90.0, 0.0, 0.0)
NAMES = {"w": "move_forward", "s": "move_backward", "a": "move_left", "d": "move_right",
         "y": "move_up", "h": "move_down", "q": "turn_left", "e": "turn_right",
         "r": "look_up", "f": "look_down"}


def _c2w(pose6):
    return c2w_se3_to_extrinsic(np.asarray(pose6, dtype=np.float64), degrees=True)


def _replay(letters, init=INIT):
    """Target c2w reached from ``init`` by ``letters`` (the generator's own camera model)."""
    vm = ViewManipulator(step_translation=0.5, step_rotation_deg=30.0, world_up_axis="Z", is_discrete=True,
                         is_snap_every_step=True, image_y_down=True, pitch_limit_deg=60.0)
    vm.reset(_c2w(init))
    for letter in letters:
        vm.step(letter)
    return vm.get_pose("c2w")


def _write_rows(root: Path, rows, image_px: int = 512):
    """One IVP jsonl; every view stores an ``image_px`` square PNG with a ``image_px`` K."""
    K = (default_intrinsics()[:3, :3] * np.array([[image_px / 512.0], [image_px / 512.0], [1.0]])).tolist()
    lines = []
    for i, (init, target_c2w, gt) in enumerate(rows):
        details = {}
        for name, c2w, color in (("target_view", target_c2w, (200, 30, 30)), ("init_view", _c2w(init), (30, 200, 30)),
                                 ("top_down_view", _c2w((1.0, 2.0, 8.0, 180.0, 0.0, 0.0)), (30, 30, 200))):
            fn = f"r{i}_{name}.png"
            Image.new("RGB", (image_px, image_px), color).save(root / fn)
            details[name] = {"path": fn, "c2w_extrinsics": np.asarray(c2w).tolist(), "c2w_intrinsics": K}
        lines.append(json.dumps({"scene_id": "scene0000_00", "sample_id": f"s{i}", "image_detail": details,
                                 "gt_action_seq": list(gt),
                                 "meta": {"step_translation_m": 0.5, "step_rotation_deg": 30.0,
                                          MOVEMENT_FLAG_KEY: True}}))
    path = root / "ivp.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class _FakeRenderer:
    """Stands in for the render service; records (K, c2w, width, height) per call."""

    def __init__(self):
        self.calls = []

    def set_scene(self, scene_id):
        self.scene_id = scene_id

    async def render_image_from_cam_param(self, K, c2w, width=512, height=512):
        self.calls.append((np.asarray(K, dtype=np.float64).copy(), np.asarray(c2w).copy(), int(width), int(height)))
        return Image.new("RGB", (int(width), int(height)), (90, 90, 90))

    async def render_tasks(self, tasks):
        raise NotImplementedError

    async def close(self):
        return None


def _env(jsonl: Path, **overrides) -> ScanNetIVP:
    config = {"protocol": "paper", "jsonl_path": str(jsonl), "client_url": "http://127.0.0.1:1"}
    config.update(overrides)
    env = ScanNetIVP(config)
    env.renderer = _FakeRenderer()
    return env


def run(coro):
    return asyncio.run(coro)


def act(*names):
    return "<think>t</think><action>" + "|".join(names) + "</action>"


def answer(pose6):
    return act("answer(" + ", ".join(f"{x:.6f}" for x in pose6) + ")")


@pytest.fixture
def one_row(tmp_path):
    """Target = init + turn_right, forward, forward (gt length 3)."""
    return _write_rows(tmp_path, [(INIT, _replay("eww"), "eww")])


# ----------------------------------------------------------------------------- preset
def test_preset_fills_the_protocol_and_explicit_keys_win():
    cfg = apply_protocol_preset({"protocol": "paper", "is_snap_every_step": False})
    assert cfg["is_snap_every_step"] is False                       # No-Snap override kept
    for key in ("allow_rotate", "max_actions_per_turn", "success_inclusive", "tol_per_action_len",
                "render_size", "format_reward", "answer_reward"):
        assert key in cfg
    assert cfg["allow_rotate"] is False and cfg["max_actions_per_turn"] == 4 and cfg["max_turns"] == 10
    assert cfg["tol_trans_l2_m"] == 0.5 and cfg["tol_rot_l2_deg"] == 30.0 and cfg["tol_per_action_len"] is None
    assert cfg["answer_reward"] == 1.0 and cfg["format_reward"] == 0.1 and cfg["per_turn_format_reward"] == 0.0
    assert apply_protocol_preset({"a": 1}) == {"a": 1}
    with pytest.raises(ValueError, match="unknown protocol"):
        apply_protocol_preset({"protocol": "nope"})
    cfg["render_size"].append(1)                                    # the preset's lists are copies
    assert PAPER_PROTOCOL["render_size"] == [256, 256]


def test_camera_local_movement_selects_the_legacy_mode(one_row):
    assert _env(one_row).camera_local_movement is False                                  # the default action space
    assert _env(one_row, camera_local_movement=True).camera_local_movement is True
    assert _env(one_row, camera_local_movement=False).camera_local_movement is False


def test_env_reads_the_preset(one_row):
    env = _env(one_row)
    assert env.format == "action_legacy" and env.action_only_mode and not env.camera_local_movement
    assert env.max_actions_per_turn == 4 and env.over_max_actions == "error" and env.atomic_turns
    assert env.success_inclusive and env.tol_per_action_len is None
    assert (env.tol_trans_l2_m, env.tol_rot_l2_deg) == (0.5, 30.0)
    assert env.is_discrete and env.is_snap_every_step and env.clamp_pitch and env.pitch_limit_deg == 60.0
    assert tuple(env.render_size) == (256, 256) and tuple(env.image_size) == (256, 256)
    assert env.view_engine.pitch_limit == 60.0


# ----------------------------------------------------------------------------- prompts
def test_system_prompt_matches_the_paper_and_lists_only_the_ten_actions(one_row):
    env = _env(one_row)
    text = run(env.system_prompt())["obs_str"]
    assert "Predict the TARGET VIEW absolute camera pose (camera-to-world, c2w)" in text
    assert "[tx, ty, tz, rx, ry, rz]" in text
    assert "You must complete the task within 10 turns, including the final answer." in text
    assert "<think>...</think><action>action_1|action_2|action_3...</action>" in text
    assert "The final response MUST contain exactly one answer(...)." in text
    assert "at most 4 actions" in text
    listed = [line.split(" : ")[0][2:] for line in text.splitlines() if line.startswith("- ") and " : " in line]
    assert listed == ["move_forward", "move_backward", "move_right", "move_left", "move_up", "move_down",
                      "turn_left", "turn_right", "look_up", "look_down", "answer"]
    assert "rotate_c" not in text and "roll" not in text
    assert "move forward on the ground plane by 0.5 meters." in text and "yaw left by 30.0 degrees." in text
    assert "pitch up by 30.0 degrees (pitch is clamped to +/-60 degrees)." in text
    assert "rounded to the nearest integer multiples of the rotation step" in text      # snapping on


def test_no_snap_prompt_drops_the_rounding_note(one_row):
    text = run(_env(one_row, is_snap_every_step=False).system_prompt())["obs_str"]
    assert "rounded to the nearest" not in text


def test_user_prompt_has_scene_initial_pose_thresholds_and_three_views(one_row):
    env = _env(one_row)
    obs, info = run(env.reset(0))
    text = obs["obs_str"]
    assert text.startswith("You're in the scene scene0000_00.\nPlease study the target view <image>, the initial view "
                           "<image>, and the top-down view <image>.\nYou start from the initial view. Move toward the "
                           "target view using actions")
    assert "Initial view camera 6-DoF (c2w, Euler XYZ, DEGREES):\n[tx=1.0000, ty=2.0000, tz=1.5000, rx=-90.00°, " \
           "ry=0.00°, rz=0.00°]" in text
    assert "Success thresholds: position error <= 0.5m, rotation error <= 30.0°" in text
    assert text.endswith("Step 1/10")
    assert text.count("<image>") == 3 and [im.size for im in obs["multi_modal_input"]["<image>"]] == [(256, 256)] * 3
    assert info["pos_threshold_m"] == 0.5 and info["ang_threshold_deg"] == 30.0


# ----------------------------------------------------------------------------- action semantics
@pytest.mark.parametrize("name,delta", [
    ("move_forward", (0.0, 0.5, 0.0)), ("move_backward", (0.0, -0.5, 0.0)),
    ("move_right", (0.5, 0.0, 0.0)), ("move_left", (-0.5, 0.0, 0.0)),
    ("move_up", (0.0, 0.0, 0.5)), ("move_down", (0.0, 0.0, -0.5)),
])
def test_translations_stay_horizontal(one_row, name, delta):
    env = _env(one_row)
    run(env.reset(0))
    obs, reward, done, info = run(env.step(act(name)))
    assert not done and obs["obs_str"].startswith("format: ok\nCurrent camera 6-DoF (c2w, Euler XYZ, DEGREES):")
    np.testing.assert_allclose(env.current_pose6()[:3] - np.array(INIT[:3]), delta, atol=1e-9)
    np.testing.assert_allclose(env.current_pose6()[3:], INIT[3:], atol=1e-9)


@pytest.mark.parametrize("name,rz", [("turn_left", 30.0), ("turn_right", -30.0)])
def test_turns_are_yaw_about_world_z(one_row, name, rz):
    env = _env(one_row)
    run(env.reset(0))
    run(env.step(act(name)))
    np.testing.assert_allclose(env.current_pose6(), [*INIT[:3], -90.0, 0.0, rz], atol=1e-9)
    forward = env.view_engine.get_pose("c2w")[:3, 2]
    expected = {"turn_left": [-0.5, np.sqrt(3) / 2, 0.0], "turn_right": [0.5, np.sqrt(3) / 2, 0.0]}[name]
    np.testing.assert_allclose(forward, expected, atol=1e-9)     # turn_left = counter-clockwise seen from above


def test_pitch_changes_the_view_not_the_walking_direction_and_is_clamped(one_row):
    env = _env(one_row)
    run(env.reset(0))
    run(env.step(act("look_up", "move_forward")))
    pose = env.current_pose6()
    np.testing.assert_allclose(pose[:3], [1.0, 2.5, 1.5], atol=1e-9)      # forward stays horizontal
    assert pose[3] == pytest.approx(-60.0) and env.view_engine.pitch_deg() == pytest.approx(30.0)
    run(env.step(act("look_up", "look_up", "look_up")))                     # 30 -> 60, then clamped
    assert env.view_engine.pitch_deg() == pytest.approx(60.0)
    run(env.step(act("look_down", "look_down", "look_down", "look_down")))  # 60 -> -60
    run(env.step(act("look_down")))                                          # clamped
    assert env.view_engine.pitch_deg() == pytest.approx(-60.0)
    np.testing.assert_allclose(env.current_pose6(), [1.0, 2.5, 1.5, -150.0, 0.0, 0.0], atol=1e-6)


def test_pitch_clamp_lets_an_out_of_range_start_come_back_only():
    vm = ViewManipulator(is_discrete=True, is_snap_every_step=True, pitch_limit_deg=60.0)
    vm.reset(_c2w((0.0, 0.0, 1.5, -180.0, 0.0, 0.0)))            # looking straight down (old corpus rows)
    assert vm.pitch_deg() == pytest.approx(-90.0)
    vm.step("f")
    assert vm.pitch_deg() == pytest.approx(-90.0)                # further down: no-op
    vm.step("r")
    assert vm.pitch_deg() == pytest.approx(-60.0)                # back toward the range: allowed
    free = ViewManipulator(is_discrete=True, is_snap_every_step=True)
    free.reset(_c2w(INIT))
    for _ in range(3):
        free.step("r")
    assert free.pitch_deg() == pytest.approx(90.0)               # no limit unless asked for (generators)


def test_roll_actions_are_not_offered(one_row):
    env = _env(one_row)
    run(env.reset(0))
    obs, reward, done, info = run(env.step(act("rotate_cw")))
    assert obs["obs_str"].startswith("format: error") and "action must be one of" in info["error"]
    np.testing.assert_allclose(env.current_pose6(), INIT, atol=1e-9)


# ----------------------------------------------------------------------------- snapping / No-Snap
def test_snapping_rounds_euler_angles_and_no_snap_keeps_them(tmp_path):
    off_grid = (1.0, 2.0, 1.5, -90.0, 0.0, 37.0)
    jsonl = _write_rows(tmp_path, [(off_grid, _c2w(INIT), "e")])
    snap = _env(jsonl)
    run(snap.reset(0))
    assert snap.current_pose6()[5] == pytest.approx(30.0)        # reset snaps 37 -> 30
    run(snap.step(act("turn_left")))
    assert snap.current_pose6()[5] == pytest.approx(60.0)
    no_snap = _env(jsonl, is_snap_every_step=False)
    run(no_snap.reset(0))
    assert no_snap.current_pose6()[5] == pytest.approx(37.0)
    run(no_snap.step(act("turn_left")))
    assert no_snap.current_pose6()[5] == pytest.approx(67.0)


# ----------------------------------------------------------------------------- success threshold
@pytest.mark.parametrize("offset,rot,ok", [
    (0.5, 0.0, True), (0.0, 30.0, True), (0.5, 30.0, True),          # on the boundary: success
    (0.5005, 0.0, False), (0.0, 30.05, False), (0.3, 31.0, False),
])
def test_threshold_is_inclusive(one_row, offset, rot, ok):
    env = _env(one_row)
    run(env.reset(0))
    target = c2w_extrinsic_to_se3(_replay("eww"), degrees=True)
    guess = target.copy()
    guess[0] += offset
    guess[5] += rot                                             # pure yaw offset = geodesic angle
    assert geodesic_angle_deg(guess[3:], target[3:]) == pytest.approx(rot, abs=1e-6)
    obs, reward, done, info = run(env.step(answer(guess)))
    assert done and info["success"] is ok and info["success_submit"] is ok
    assert reward == pytest.approx(1.1 if ok else 0.1)


def test_strict_rule_still_available(one_row):
    env = _env(one_row, success_inclusive=False)
    run(env.reset(0))
    guess = c2w_extrinsic_to_se3(_replay("eww"), degrees=True)
    guess[0] += 0.5
    assert run(env.step(answer(guess)))[3]["success"] is False


def test_thresholds_are_uniform_even_for_one_action_targets(tmp_path):
    jsonl = _write_rows(tmp_path, [(INIT, _replay("w"), "w")])     # the old default gave 0.25 m / 15 deg here
    env = _env(jsonl)
    obs, info = run(env.reset(0))
    assert (info["pos_threshold_m"], info["ang_threshold_deg"]) == (0.5, 30.0)
    assert info["success_no_submit"] is True                     # the initial view is 0.5 m away: inside
    guess = np.array(INIT)
    obs, reward, done, info = run(env.step(answer(guess)))       # submitting the initial pose succeeds
    assert info["success"] and reward == pytest.approx(1.1)


# ----------------------------------------------------------------------------- success_slack (off by default)
def _offset_answer(env, offset, rot):
    run(env.reset(0))
    guess = c2w_extrinsic_to_se3(_replay("eww"), degrees=True)
    guess[0] += offset
    guess[5] += rot                                             # pure yaw offset = geodesic angle
    return run(env.step(answer(guess)))


def test_success_slack_is_off_by_default_and_not_in_the_preset(one_row):
    assert "success_slack" not in PAPER_PROTOCOL
    env = _env(one_row)
    assert env.success_slack == (0.0, 0.0)
    # a view one translation step from the target, answered with its printed pose rounded outward by 0.05 mm
    obs, reward, done, info = _offset_answer(env, 0.5 + 5e-5, 0.0)
    assert done and info["success"] is False and reward == pytest.approx(0.1) and "success_slack" not in info


@pytest.mark.parametrize("offset,rot,ok", [
    (0.5 + 5e-5, 0.0, True), (0.5009, 0.0, True), (0.5011, 0.0, False),
    (0.0, 30.009, True), (0.0, 30.011, False), (0.5009, 30.009, True), (0.5011, 30.0, False),
])
def test_success_slack_widens_both_thresholds(one_row, offset, rot, ok):
    obs, reward, done, info = _offset_answer(_env(one_row, success_slack=[0.001, 0.01]), offset, rot)
    assert done and info["success"] is ok and info["success_submit"] is ok
    assert reward == pytest.approx(1.1 if ok else 0.1)
    assert info["success_slack"] == [0.001, 0.01] and (info["pos_threshold_m"], info["ang_threshold_deg"]) == (0.5, 30.0)


def test_success_slack_counts_for_no_submit_and_keeps_the_prompt(tmp_path):
    tgt = np.array(INIT) + np.array([0.0, 0.5005, 0.0, 0.0, 0.0, 0.0])    # the initial view is 0.5005 m away
    jsonl = _write_rows(tmp_path, [(INIT, _c2w(tgt), "w")])
    plain, slack = _env(jsonl), _env(jsonl, success_slack=[0.001, 0.01])
    (obs0, info0), (obs1, info1) = run(plain.reset(0)), run(slack.reset(0))
    assert info0["success_no_submit"] is False and info1["success_no_submit"] is True
    assert obs0["obs_str"] == obs1["obs_str"]                      # the prompt still states 0.5 m / 30 deg
    assert run(plain.system_prompt())["obs_str"] == run(slack.system_prompt())["obs_str"]


@pytest.mark.parametrize("bad", [0.001, [0.001], [0.001, -0.01], [float("nan"), 0.01], "0.001,0.01"])
def test_success_slack_rejects_bad_values(one_row, bad):
    with pytest.raises(ValueError, match="success_slack"):
        _env(one_row, success_slack=bad)


# ----------------------------------------------------------------------------- action budget / atomic turns
def test_more_than_four_actions_is_a_format_error_and_nothing_runs(one_row):
    env = _env(one_row)
    run(env.reset(0))
    renders = len(env.renderer.calls)
    obs, reward, done, info = run(env.step(act(*["move_forward"] * 5)))
    assert not done and reward == 0.0 and "at most 4 actions" in info["error"] and info["format_correct"] is False
    assert obs["obs_str"].startswith("format: error") and obs["obs_str"].endswith("Step 2/10")
    assert obs["multi_modal_input"]["<image>"] == [] and len(env.renderer.calls) == renders
    np.testing.assert_allclose(env.current_pose6(), INIT, atol=1e-9)
    obs, reward, done, info = run(env.step(act(*["move_forward"] * 4)))   # exactly four: one observation
    assert not done and len(env.renderer.calls) == renders + 1 and info["format_correct"] is True
    np.testing.assert_allclose(env.current_pose6()[:3], [1.0, 4.0, 1.5], atol=1e-9)
    target = c2w_extrinsic_to_se3(_replay("eww"), degrees=True)
    obs, reward, done, info = run(env.step(answer(target)))
    assert info["success"] and reward == pytest.approx(1.0)       # success, but the format bonus is gone


def test_truncate_option_runs_the_first_four(one_row):
    env = _env(one_row, over_max_actions="truncate")
    run(env.reset(0))
    obs, reward, done, info = run(env.step(act(*["move_forward"] * 6)))
    assert "error" not in info and not env.is_format_correct
    np.testing.assert_allclose(env.current_pose6()[:3], [1.0, 4.0, 1.5], atol=1e-9)


@pytest.mark.parametrize("reply,error", [
    (act("move_forward", "rotate_ccw"), "action must be one of"),
    (act("move_forward", "turn_left(45)"), "takes no argument"),
    (act("move_forward", "answer(1,2,3,4,5,6)", "answer(1,2,3,4,5,6)"), "at most one answer"),
    (act("move_forward", "answer(1,2,3)"), "answer requires 6 plain numbers"),
    (act("move_forward", "answer(1,2,3,4,5,nan)"), "answer requires 6 plain numbers"),
    ("<action>|</action>", "no action given"),
])
def test_a_bad_action_anywhere_rejects_the_whole_turn(one_row, reply, error):
    env = _env(one_row)
    run(env.reset(0))
    obs, reward, done, info = run(env.step(reply))
    assert not done and error in info["error"] and not env.is_format_correct
    np.testing.assert_allclose(env.current_pose6(), INIT, atol=1e-9)   # move_forward never ran
    assert len(env.renderer.calls) == 0


def test_moves_then_answer_in_one_turn(one_row):
    env = _env(one_row)
    run(env.reset(0))
    target = c2w_extrinsic_to_se3(_replay("eww"), degrees=True)
    obs, reward, done, info = run(env.step(act("turn_right", "move_forward", "answer(" + ",".join(map(str, target)) + ")")))
    assert done and info["success"] and reward == pytest.approx(1.1)


# ----------------------------------------------------------------------------- reward and turn budget
def test_reward_is_success_plus_format_bonus(one_row):
    target = c2w_extrinsic_to_se3(_replay("eww"), degrees=True)
    wrong = target + np.array([3.0, 0, 0, 0, 0, 0])
    cases = [([], target, 1.1), (["<action>move_forward"], target, 1.0), ([], wrong, 0.1),
             (["no tags at all"], wrong, 0.0)]
    for pre, pose, expected in cases:
        env = _env(one_row)
        run(env.reset(0))
        for reply in pre:
            assert run(env.step(reply))[1] == 0.0
        obs, reward, done, info = run(env.step(answer(pose)))
        assert done and reward == pytest.approx(expected), (pre, expected)


def test_ten_turn_budget_includes_the_answer(one_row):
    env = _env(one_row)
    run(env.reset(0))
    for turn in range(1, 10):
        obs, reward, done, info = run(env.step(act("turn_left")))
        assert not done and obs["obs_str"].endswith(f"Step {turn + 1}/10")
    target = c2w_extrinsic_to_se3(_replay("eww"), degrees=True)
    obs, reward, done, info = run(env.step(answer(target)))        # turn 10 may still answer
    assert done and info["success"]

    env = _env(one_row)
    run(env.reset(0))
    for _ in range(9):
        assert not run(env.step(act("turn_left")))[2]
    obs, reward, done, info = run(env.step(act("turn_left")))       # a 10th action turn ends it unscored
    assert done and reward == 0.0 and info["truncated"] and not info["success"]


# ----------------------------------------------------------------------------- answer parsing
@pytest.mark.parametrize("text,ok", [
    ("answer(1.0, 2.0, 1.5, -90, 0, 0)", True),
    ("ANSWER(1.0,2.0,1.5,-90,0,0)", True),
    ("submit(1.0,2.0,1.5,-90,0,0)", True),                       # older spelling still parses
    ("answer(tx=1.0, ty=2.0, tz=1.5, rx=-90, ry=0, rz=0)", False),
    ("answer(1.0, 2.0, 1.5, -90°, 0°, 0°)", False),
    ("answer([1.0, 2.0, 1.5, -90, 0, 0])", False),
    ("answer(1.0, 2.0, 1.5, -90, 0)", False),
])
def test_answer_parsing(tmp_path, text, ok):
    jsonl = _write_rows(tmp_path, [(INIT, _c2w(INIT), "w")])
    env = _env(jsonl)
    run(env.reset(0))
    obs, reward, done, info = run(env.step(act(text)))
    assert done is ok
    if ok:
        assert info["success"] and info["pos_err_m"] == pytest.approx(0.0, abs=1e-9)
    else:
        assert obs["obs_str"].startswith("format: error")


def test_think_is_optional_and_the_first_action_block_is_read(one_row):
    env = _env(one_row)
    run(env.reset(0))
    obs, reward, done, info = run(env.step("<action>move_forward</action>"))
    assert "error" not in info
    obs, reward, done, info = run(env.step("<think>x</think>\n<action>move_forward</action><action>turn_left</action>"))
    assert "error" not in info
    np.testing.assert_allclose(env.current_pose6(), [1.0, 3.0, 1.5, -90.0, 0.0, 0.0], atol=1e-9)


# ----------------------------------------------------------------------------- No-Submit
def test_no_submit_counts_end_of_turn_views_only(tmp_path):
    jsonl = _write_rows(tmp_path, [(INIT, _replay("ww"), "ww")])   # target: 1 m straight ahead
    env = _env(jsonl)
    obs, info = run(env.reset(0))
    assert info["success_no_submit"] is False                     # 1 m away at the start
    # passes through the target pose after its first two actions, but ends the turn 60 deg off
    obs, reward, done, info = run(env.step(act("move_forward", "move_forward", "turn_left", "turn_left")))
    assert info["success_no_submit"] is False
    obs, reward, done, info = run(env.step(act("turn_right", "turn_right")))   # now at the target, observed
    assert info["success_no_submit"] is True and info["success"] is False
    wrong = np.array(INIT) + np.array([5.0, 0, 0, 0, 0, 0])
    obs, reward, done, info = run(env.step(answer(wrong)))
    assert done and info["success"] is False and info["success_submit"] is False and info["success_no_submit"] is True
    assert reward == pytest.approx(0.1)


def test_no_submit_criterion_scores_observed_poses(tmp_path):
    jsonl = _write_rows(tmp_path, [(INIT, _replay("ww"), "ww")])
    env = _env(jsonl, success_criterion="no_submit")
    run(env.reset(0))
    obs, reward, done, info = run(env.step(act("move_forward", "move_forward")))
    assert info["success"] is True                                 # reported every turn, so a truncated
    for _ in range(8):                                             # episode carries it in its last info
        obs, reward, done, info = run(env.step(act("turn_left")))
    obs, reward, done, info = run(env.step(act("turn_left")))
    assert done and info["truncated"] and info["success"] is True
    env = _env(jsonl, success_criterion="no_submit")
    run(env.reset(0))
    run(env.step(act("move_forward", "move_forward")))
    obs, reward, done, info = run(env.step(answer(np.array(INIT) + np.array([5.0, 0, 0, 0, 0, 0]))))
    assert info["success"] is True and info["success_submit"] is False and reward == pytest.approx(1.1)


# ----------------------------------------------------------------------------- intrinsics / native 256 renders
@pytest.mark.parametrize("image_px", [512, 256])
def test_renders_are_native_256_with_the_row_k_rescaled(tmp_path, image_px):
    jsonl = _write_rows(tmp_path, [(INIT, _replay("eww"), "eww")], image_px=image_px)
    env = _env(jsonl)
    run(env.reset(0))
    run(env.step(act("move_forward")))
    K, c2w, w, h = env.renderer.calls[-1]
    assert (w, h) == (256, 256)
    np.testing.assert_allclose(K[:3, :3], default_intrinsics()[:3, :3] * np.array([[0.5], [0.5], [1.0]]), atol=1e-9)
    np.testing.assert_allclose(c2w, env.view_engine.get_pose("c2w"))


def test_explicit_intrinsics_size_and_fixed_calibration(tmp_path):
    jsonl = _write_rows(tmp_path, [(INIT, _replay("eww"), "eww")], image_px=256)
    env = _env(jsonl, intrinsics_size=[512, 512])                  # K declared for 512 although stored at 256
    run(env.reset(0))
    np.testing.assert_allclose(env.camera_intrinsics[0, 0], default_intrinsics()[0, 0] * 0.25)
    env = _env(jsonl, fix_intrinsics=True)                          # ScanNet calibration (512) -> 256
    run(env.reset(0))
    np.testing.assert_allclose(env.camera_intrinsics[:3, :3],
                               default_intrinsics()[:3, :3] * np.array([[0.5], [0.5], [1.0]]))


# ----------------------------------------------------------------------------- replaying the ground truth
def test_replaying_gt_in_chunks_of_four_and_answering_the_current_pose_succeeds(tmp_path):
    seqs = ["eww", "qqffwd", "rrwwahy", "eeeeewwddssy", "w"]
    rows = [(INIT, _replay(s), s) for s in seqs]
    jsonl = _write_rows(tmp_path, rows)
    for i, seq in enumerate(seqs):
        env = _env(jsonl)
        run(env.reset(i))
        names = [NAMES[c] for c in seq]
        for k in range(0, len(names), 4):
            obs, reward, done, info = run(env.step(act(*names[k:k + 4])))
            assert not done and "error" not in info
        obs, reward, done, info = run(env.step(answer(env.current_pose6())))
        assert done and info["success"] and info["pos_err_m"] < 1e-5 and info["ang_err_deg"] < 1e-4
        assert reward == pytest.approx(1.1) and info["success_no_submit"]


# ----------------------------------------------------------------------------- through VAGEN's runner
class _ScriptedClient:
    """The client surface ConcatHarness / ScoringSeam use, replaying fixed replies."""

    def __init__(self, replies):
        self.replies, self.messages, self.rewards = list(replies), [], []

    async def create(self, messages, **_kw):
        from types import SimpleNamespace
        self.messages = list(messages)
        text = self.replies.pop(0) if self.replies else act("turn_left")
        return SimpleNamespace(text=text, usage=SimpleNamespace(response_tokens=8), is_empty=False,
                               call_id=len(self.rewards), token_ids=None, tokenizer=None)

    def reward_call(self, call_id, reward):
        self.rewards.append(float(reward))

    def size(self, messages):
        return 0


def _vagen_episode(jsonl, replies, seed=0):
    from vagen.envs._common.adapter import GymEnvAdapter
    from vagen.envs._common.rewards.factory import build_env
    from vagen.harness.concat import ConcatHarness
    from vagen.rollout.runner import run_episode

    config = {"protocol": "paper", "jsonl_path": str(jsonl), "client_url": "http://127.0.0.1:1"}
    env = build_env(ScanNetIVP, config, max_turns=10)
    env.env.renderer = _FakeRenderer()
    client = _ScriptedClient(replies)
    result = run_episode(GymEnvAdapter(env, "ScanNetIVP", config), ConcatHarness(), client, seed=seed, max_turns=10)
    return asyncio.run(result), client


def test_episode_through_vagen_concat_harness(one_row):
    target = c2w_extrinsic_to_se3(_replay("eww"), degrees=True)
    result, client = _vagen_episode(one_row, [act("turn_right", "move_forward", "move_forward"), answer(target)])
    assert result.terminated and not result.truncated and result.turns == 2
    assert result.info["success"] and result.rewards == [0.0, pytest.approx(1.1)]
    roles = [m["role"] for m in client.messages]
    assert roles == ["system", "user", "assistant", "user"]          # one growing conversation


def test_unanswered_episode_is_truncated_after_ten_turns(one_row):
    result, client = _vagen_episode(one_row, [])
    assert result.truncated and not result.terminated and result.turns == 10
    assert sum(result.rewards) == 0.0 and not result.info["success"]
