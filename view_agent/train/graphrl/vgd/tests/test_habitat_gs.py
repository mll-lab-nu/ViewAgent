"""VGD on Habitat-GS: per-scene translation steps through the real HabitatGSIVP camera.

Rows are built with the corpus generator's own helpers (``paper_corpus.make_vm`` / ``replay`` /
``rows_for_sample``), so they have the production schema (Y-up Habitat world, per-scene
``meta.step_translation_m``); two scenes with different steps (0.5 m and 4 m). No render service,
no GPU: the env gets a blank renderer, the graph gets deterministic noise frames.
"""
import asyncio
import json
import random
import uuid
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from view_agent.envs._common.frame_cache import frame_key
from view_agent.envs.habitat_gs._common.data_processing.paper_corpus import (
    OPTION_LETTERS, Config, make_vm, replay, rows_for_sample,
)
from view_agent.envs.habitat_gs._common.manipulator import ACTION_LETTERS, ACTION_NAMES
from view_agent.train.graphrl.vgd.geometry import pos_dist, rot_dist, scene_steps_from_jsonls
from view_agent.train.graphrl.vgd.graph import GraphConfig, ViewGraph
from view_agent.train.graphrl.vgd.replay import edge_validity, make_replayer
from view_agent.train.graphrl.vgd.sft_data import unified_label, view_diff_system_prompt
from view_agent.train.graphrl.vgd.tests.synth import NAV10, noise_image

HABITAT_GS_CLASS = "view_agent.envs.habitat_gs.habitat_gs_ivp.env.HabitatGSIVP"
HABITAT_GS_CFG = {"protocol": "paper", "tol_scale_with_step": True}
STEPS = {"interior_0001_000001": 0.5, "scene99": 4.0}


class Blank:
    def set_scene(self, s):
        pass

    async def render_image_from_cam_param(self, K, c2w, w, h):
        return Image.new("RGB", (w, h))

    async def close(self):
        pass


def _shard(root: Path, scene: str, step: float, n: int) -> dict:
    cfg = Config(out_root=str(root))
    rng = random.Random(scene)
    K = [[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]]
    samples = []
    for i in range(n):
        init = make_vm(cfg, step, (rng.uniform(-5, 5), 1.5, rng.uniform(-5, 5)), 30.0 * rng.randrange(12), 0.0)
        sdir = f"{scene}/sample_{i:03d}"
        noise_image(f"{sdir}/init").save(_mk(root / sdir / "init.png"))
        opts, seqs = [], []
        while len(seqs) < 4:
            s = [rng.choice(ACTION_LETTERS) for _ in range(rng.randint(3, 10))]
            if s not in seqs:
                seqs.append(s)
        for slot, s in enumerate(seqs):
            vm = replay(cfg, step, init, s)
            rel = f"{sdir}/option_{slot:03d}.png"
            noise_image(rel).save(_mk(root / rel))
            opts.append({"letter": OPTION_LETTERS[slot], "path": rel, "seq": s, "c2w": vm.get_c2w().tolist(),
                         "state": vm.get_state(), "image_stats": {}, "is_gt": slot == 0})
        samples.append({"sample_idx": i, "sample_id": f"{scene}_sample_{i}", "gt_letter": "A", "gt_seq": seqs[0],
                        "init": {"path": f"{sdir}/init.png", "c2w": init.get_c2w().tolist(), "state": init.get_state()},
                        "options": opts})
    noise_image(f"{scene}/td").save(_mk(root / scene / "top_down.png"))
    return {"scene_id": scene, "step_translation_m": step, "config": asdict(cfg), "K": K, "size": [256, 256],
            "top_down": {"path": f"{scene}/top_down.png", "c2w": np.eye(4).tolist(), "K": K}, "samples": samples}


def _mk(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


@pytest.fixture(scope="module")
def habitat_gs_world(tmp_path_factory):
    root = tmp_path_factory.mktemp("habitat_gs_world")
    rows = []
    for scene, step in STEPS.items():
        shard = _shard(root, scene, step, 3)
        rows += [rows_for_sample(shard, s)["ivp"] for s in shard["samples"]]
    jsonl = root / "interactive_view_planning_train.jsonl"
    jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows))
    rep = make_replayer(HABITAT_GS_CLASS, dict(HABITAT_GS_CFG), work_dir=root / "_replay").bind(STEPS)
    return {"root": root, "jsonl": jsonl, "rows": rows, "replayer": rep}


def _env(jsonl):
    from view_agent.train.graphrl.vgd.conversation import EnvFactory

    env = EnvFactory(HABITAT_GS_CLASS, dict(HABITAT_GS_CFG)).make(jsonl)
    env.renderer = Blank()
    return env


def test_scene_steps_and_tolerance(habitat_gs_world):
    assert scene_steps_from_jsonls([str(habitat_gs_world["jsonl"])]) == STEPS
    rep = habitat_gs_world["replayer"]
    assert rep.tol_steps == 1.0          # the env's rule: success within one step
    assert rep.pos_thr("scene99") == pytest.approx(4.0) and rep.pos_thr("interior_0001_000001") == pytest.approx(0.5)


def test_replayer_matches_env_per_scene(habitat_gs_world):
    """The replay model reproduces the env turn by turn in both scenes (each at its own step), and
    the ground-truth actions replayed through the env end at the stored target (success, reward 1.1)."""
    rng = random.Random(3)
    rep = habitat_gs_world["replayer"]
    for idx, row in enumerate(habitat_gs_world["rows"]):
        env = _env(habitat_gs_world["jsonl"])
        asyncio.run(env.reset(idx))
        assert env.view_engine.step_t == pytest.approx(STEPS[row["scene_id"]])
        start = [float(x) for x in env.current_pose6()]
        groups = [tuple(rng.choice(NAV10) for _ in range(rng.randint(1, 4))) for _ in range(5)]
        poses = []
        for grp in groups:
            obs, _, done, info = asyncio.run(env.step(f"<think>t</think><action>{'|'.join(grp)}</action>"))
            assert "error" not in info, info
            poses.append([float(x) for x in env.current_pose6()])
        # compared as poses (Euler angles at +-180 may come out with either sign)
        for a, b in zip(poses, rep.run(start, groups, scene=row["scene_id"])):
            assert pos_dist(a, b) < 1e-9 and rot_dist(a, b) < 1e-4, (a, b)   # arccos noise ~1e-6 deg

        env = _env(habitat_gs_world["jsonl"])
        asyncio.run(env.reset(idx))
        names = row["meta"]["gt_action_seq_names"]
        for i in range(0, len(names), 4):
            asyncio.run(env.step(f"<think>t</think><action>{'|'.join(names[i:i + 4])}</action>"))
        pose = ",".join(f"{x:.6f}" for x in env.current_pose6())
        obs, rew, done, info = asyncio.run(env.step(f"<action>answer({pose})</action>"))
        assert info.get("success") is True and rew == pytest.approx(1.1)


def _episode(habitat_gs_world, idx, groups):
    rep, row = habitat_gs_world["replayer"], habitat_gs_world["rows"][idx]
    scene = row["scene_id"]
    env = _env(habitat_gs_world["jsonl"])
    asyncio.run(env.reset(idx))
    start = [float(x) for x in env.current_pose6()]
    poses = rep.run(start, groups, scene=scene)
    frames = habitat_gs_world["root"] / "frames"

    def frame(pose):
        p = frames / scene / f"{frame_key(pose)}.png"
        if not p.is_file():
            noise_image(f"{scene}/{frame_key(pose)}").save(_mk(p))
        return str(p)

    turns, prev = [], start
    for t, (grp, q) in enumerate(zip(groups, poses), start=1):
        turns.append({"t": t, "response": f"<action>{'|'.join(grp)}</action>", "ok": True, "actions": list(grp),
                      "error": None, "pose_before": prev, "pose_after": q, "image": frame(q),
                      "obs": "format: ok\n<image>", "submit": None, "done": False})
        prev = q
    base = habitat_gs_world["jsonl"].parent
    return {"v": 1, "episode_uid": uuid.uuid4().hex, "tag": "iter0", "policy": "rl", "scene_id": scene,
            "sample_id": row["sample_id"], "jsonl_idx": idx, "jsonl_path": str(habitat_gs_world["jsonl"]),
            "max_turns": 10,
            "init": {"pose": start, "image": frame(start)},
            "target": {"pose": None, "image": str(base / row["image_detail"]["target_view"]["path"])},
            "topdown": {"pose": None, "image": str(base / row["image_detail"]["top_down_view"]["path"])},
            "system_prompt": "SYS", "reset_obs": "", "turns": turns, "submitted": False, "success": False,
            "pos_err_m": None, "ang_err_deg": None, "reward": 0.0, "finish": "open"}


def test_graph_merges_per_scene_and_edges_replay(habitat_gs_world):
    g = ViewGraph(None, GraphConfig(copy_images=False, merge_pos_steps=0.5, scene_step_t=dict(STEPS)))
    assert g.cfg.merge_pos("scene99") == pytest.approx(2.0)
    assert g.cfg.merge_pos("interior_0001_000001") == pytest.approx(0.25)
    rng = random.Random(5)
    for i in range(24):
        idx = i % len(habitat_gs_world["rows"])
        g.add_episode(_episode(habitat_gs_world, idx, [tuple(rng.choice(NAV10) for _ in range(rng.randint(1, 4)))
                                          for _ in range(rng.randint(3, 8))]))
    assert set(g.scenes()) == set(STEPS)
    rep = edge_validity(g, habitat_gs_world["replayer"])
    assert rep["within_pct"] == 100.0
    # a pose 0.3 m from a node: inside 0.5 x 4 m in scene99, outside 0.5 x 0.5 m in the interior
    for scene, expect in (("scene99", True), ("interior_0001_000001", False)):
        nid = g.scene_nodes()[scene][0]
        pose = list(g.nodes[nid].pose)
        moved = [pose[0] + 0.3] + pose[1:]
        assert (g.find_merge(scene, moved) is not None) == expect, scene


def test_view_diff_labels_in_scene_steps():
    a = [0.0, 0.0, 1.5, 0.0, 0.0, 0.0]
    b = [8.0, 0.0, 1.5, 0.0, 0.0, 0.0]          # 8 m = 2 steps of 4 m, 16 of 0.5 m
    assert unified_label(a, b, 4.0)[2] == pytest.approx(2.0)
    assert unified_label(a, b, 0.5)[2] == pytest.approx(16.0)
    for mcq in (False, True):
        p = view_diff_system_prompt("unified", mcq, step_t=4.31)
        assert "4.31" in p and "0.5 m" not in p
    assert "0.5" in view_diff_system_prompt("unified", False)
