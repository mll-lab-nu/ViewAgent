from __future__ import annotations

import numpy as np

from view_agent.envs.ai2thor._common.pose_utils import unity_pose_to_c2w
from view_agent.envs.ai2thor._common.manipulator import ViewManipulator as Ai2ThorManipulator
from view_agent.envs.habitat_gs._common.manipulator import HabitatGSViewManipulator
from view_agent.envs.scannet._common.manipulator import ViewManipulator as ScanNetManipulator


def test_manipulators_default_to_the_default_action_space():
    assert ScanNetManipulator().camera_local_movement is False
    assert Ai2ThorManipulator().camera_local_movement is False
    assert HabitatGSViewManipulator().camera_local_movement is False


def _scannet_level_pose() -> np.ndarray:
    """OpenCV camera: +X right, +Y down, +Z forward; world +Z is up."""
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]
    )
    return c2w


def test_scannet_default_forward_ignores_pitch_and_vertical_is_world_z():
    default = ScanNetManipulator(
        step_translation=0.5,
        step_rotation_deg=30.0,
        world_up_axis="Z",
    )
    legacy = ScanNetManipulator(
        step_translation=0.5,
        step_rotation_deg=30.0,
        world_up_axis="Z",
        camera_local_movement=True,
    )
    for vm in (default, legacy):
        vm.reset(_scannet_level_pose())
        vm.step("r")

    default.step("w")
    legacy.step("w")
    assert np.isclose(default.get_pose()[2, 3], 0.0)
    assert not np.isclose(legacy.get_pose()[2, 3], 0.0)
    assert np.isclose(np.linalg.norm(default.get_pose()[:3, 3]), 0.5)

    before = default.get_pose()[:3, 3].copy()
    default.step("y")
    np.testing.assert_allclose(default.get_pose()[:3, 3] - before, [0.0, 0.0, 0.5])

    # A body yaw rotates about world-up, so it preserves the existing pitch.
    forward_up_before = float(default.get_pose()[:3, 2] @ np.array([0.0, 0.0, 1.0]))
    default.step("q")
    forward_up_after = float(default.get_pose()[:3, 2] @ np.array([0.0, 0.0, 1.0]))
    assert np.isclose(forward_up_after, forward_up_before)


def test_ai2thor_runtime_api_matches_generator_and_default_forward_is_horizontal():
    init_pose = {
        "position": {"x": 1.0, "y": 1.2, "z": -2.0},
        "rotation": {"x": -30.0, "y": 60.0, "z": 0.0},
    }
    generator_vm = Ai2ThorManipulator(
        init_pose=init_pose,
        step_translation=0.5,
        step_rotation_deg=30.0,
        is_discrete=True,
        camera_local_movement=True,
    )
    runtime_vm = Ai2ThorManipulator(
        step_translation=0.5,
        step_rotation_deg=30.0,
        is_discrete=True,
        camera_local_movement=True,
    )
    runtime_vm.reset(unity_pose_to_c2w(init_pose))
    for action in ("w", "e", "f", "d"):
        generator_vm.step(action)
        runtime_vm.step(action)
    np.testing.assert_allclose(runtime_vm.get_pose(), generator_vm.get_pose(), atol=1e-10)

    default = Ai2ThorManipulator(
        init_pose=init_pose,
        step_translation=0.5,
        step_rotation_deg=30.0,
    )
    y_before = default.pos[1]
    default.step("w")
    assert np.isclose(default.pos[1], y_before)
    default.step("y")
    assert np.isclose(default.pos[1], y_before + 0.5)


def test_habitat_vertical_knob_and_horizontal_body_motion():
    default = HabitatGSViewManipulator(
        position=(0.0, 1.5, 0.0),
        pitch_deg=30.0,
        step_translation=0.5,
    )
    legacy = HabitatGSViewManipulator(
        position=(0.0, 1.5, 0.0),
        pitch_deg=30.0,
        step_translation=0.5,
        camera_local_movement=True,
    )
    for vm in (default, legacy):
        y_before = vm.pos[1]
        vm.step("w")
        assert np.isclose(vm.pos[1], y_before)

    before = default.pos.copy()
    default.step("y")
    np.testing.assert_allclose(default.pos - before, [0.0, 0.5, 0.0])

    before = legacy.pos.copy()
    legacy.step("y")
    assert not np.allclose(legacy.pos - before, [0.0, 0.5, 0.0])
