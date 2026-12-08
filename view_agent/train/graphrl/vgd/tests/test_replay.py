"""Replay validity (Table 19) with the env's camera model (ViewManipulator, default action space)."""
import asyncio
import json
import random

import numpy as np
import pytest
from PIL import Image

from view_agent.train.graphrl.vgd.graph import GraphConfig, ViewGraph
from view_agent.train.graphrl.vgd.replay import (
    edge_validity, format_table, path_validity, sample_check_paths, validity_report,
)


def test_env_uses_the_default_action_space(world):
    eng = world.replayer.engine
    assert eng.camera_local_movement is False
    assert "rotate_cw" not in world.replayer.env._action_only_allowed


def test_replayer_reproduces_env_steps(world):
    """The replay model reproduces what the env itself does turn by turn (the paper's
    'reproduces all recorded rollout transitions' check), via the env's public step()."""
    from view_agent.train.graphrl.vgd.conversation import EnvFactory

    class Blank:
        def set_scene(self, s): pass
        async def render_image_from_cam_param(self, K, c2w, w, h): return Image.new("RGB", (w, h))
        async def close(self): pass

    rng = random.Random(7)
    for idx in range(len(world.rows)):
        env = EnvFactory().make(world.jsonl)
        env.renderer = Blank()
        groups = world.random_groups(6, rng)
        asyncio.run(env.reset(idx))
        start = [float(x) for x in env.current_pose6()]
        poses = []
        for grp in groups:
            obs, _, done, info = asyncio.run(env.step(f"<think>t</think><action>{'|'.join(grp)}</action>"))
            assert "error" not in info, info
            poses.append([float(x) for x in env.current_pose6()])
        replayed = world.replayer.run(start, groups)
        assert np.allclose(np.array(poses), np.array(replayed), atol=1e-9)


def test_validity_exact_without_merging_drift(world):
    g = ViewGraph(None, GraphConfig(copy_images=False))
    rng = random.Random(2)
    for i in range(20):
        g.add_episode(world.episode(i % len(world.rows), world.random_groups(rng.randint(3, 8), rng)))
    rep = edge_validity(g, world.replayer)
    # without cross-lattice merges the only inexactness is a merge between DIFFERENT poses
    # of one lattice (< 0.25 m apart): rare; the edges must still be within threshold
    assert rep["within_pct"] == 100.0
    assert rep["exact_pct"] >= 90.0
    paths = sample_check_paths(g, per_scene=10)
    assert all(3 <= p.length <= 5 for p in paths)
    prep = path_validity(g, world.replayer, paths)
    assert prep["n"] == len(paths)


def test_merge_drift_is_detected(world):
    g = ViewGraph(None, GraphConfig(copy_images=False))
    groups = [("move_forward",), ("move_forward",), ("turn_left",)]
    g.add_episode(world.episode(0, groups))
    base = edge_validity(g, world.replayer)
    assert base["exact_pct"] == 100.0
    off = list(world.init_pose(0)); off[1] += 0.12
    g.add_episode(world.episode(0, [("move_forward",), ("move_left",)], start_pose=off))
    rep = edge_validity(g, world.replayer)
    # the offset episode's move_left edge leaves a merged node from the stored (unshifted)
    # pose: the replay lands 0.12 m from the stored target -> not exact, within threshold
    assert rep["exact_pct"] < 100.0
    assert rep["within_pct"] == 100.0
    assert rep["mean_pos_err_m"] > 0


def test_report_table(world):
    g = ViewGraph(None, GraphConfig(copy_images=False))
    for i in range(6):
        g.add_episode(world.episode(i % 3, world.random_groups(5)))
    rep = validity_report(g, world.replayer, per_scene=5)
    txt = format_table({"Iter. 0": rep})
    assert "Paths: exact pose" in txt and "Edges: within success threshold" in txt
    json.dumps(rep)
