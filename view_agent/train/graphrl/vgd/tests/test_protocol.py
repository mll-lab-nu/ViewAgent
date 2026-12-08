"""The VGD pipeline under ``protocol: paper`` (ivp_paper.PAPER_PROTOCOL).

1. The preset is what the SFT conversations are built with: action budget line, pitch clamp,
   10 actions (no roll), inclusive 0.5 m / 30 deg thresholds, <= 4 actions per move turn.
2. The replayer (the env's ``view_engine`` driven directly) reaches exactly the poses the env's
   own ``step`` reaches -- including the pitch clamp and snapping.
3. A reply over the action budget runs nothing and leaves no transition in the record.
4. ``EnvRenderer`` renders with the K the env itself would use (row K re-expressed for
   ``render_size``), for a native-256 row and for a 512-pixel row.
5. On the real ScanNet corpus (skipped when absent): the reset message of an SFT synthetic row
   equals the env's reset message of the dataset row it was made from, images included.
"""
import asyncio
import json
import os
import random
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from view_agent.train.graphrl.vgd.conversation import (
    DEFAULT_ENV_CONFIG, EnvFactory, EnvRenderer, PlanSpec, SceneIndex, effective_env_config, synthetic_row,
)
from view_agent.train.graphrl.vgd.geometry import pos_dist, rot_dist
from view_agent.train.graphrl.vgd.replay import make_replayer

# the ScanNet corpus: $SCANNET_CORPUS, default <repo>/data/scannet (the real-corpus test skips when absent)
SCANNET_TRAIN = (Path(os.environ.get("SCANNET_CORPUS") or Path(__file__).resolve().parents[5] / "data" / "scannet")
                 / "interactive_view_planning_train.jsonl")
NAV_ACTIONS = ("move_forward", "move_backward", "move_left", "move_right", "move_up", "move_down",
                  "turn_left", "turn_right", "look_up", "look_down")


def _blank(*_a, **_k):
    return Image.new("RGB", (256, 256), (40, 80, 120))


def _resp(actions):
    return f"<think>t</think><action>{'|'.join(actions)}</action>"


def test_default_env_config_is_the_paper_preset():
    eff = effective_env_config(DEFAULT_ENV_CONFIG)
    assert DEFAULT_ENV_CONFIG == {"protocol": "paper"}
    assert eff["max_actions_per_turn"] == 4 and eff["atomic_turns"] and eff["over_max_actions"] == "error"
    assert eff["clamp_pitch"] and eff["pitch_limit_deg"] == 60.0 and eff["is_snap_every_step"]
    assert eff["success_inclusive"] and (eff["tol_trans_l2_m"], eff["tol_rot_l2_deg"]) == (0.5, 30.0)
    assert eff["render_size"] == [256, 256] and eff["image_size"] == [256, 256] and not eff["fix_intrinsics"]


def test_sft_prompts_carry_the_protocol(world, tmp_path):
    from view_agent.train.graphrl.vgd.conversation import ConversationBuilder
    from view_agent.train.graphrl.vgd.graph import GraphConfig, ViewGraph
    from view_agent.train.graphrl.vgd.sft_data import PlanningConfig, plan_specs_for_scene

    g = ViewGraph(None, GraphConfig(copy_images=False))
    rng = random.Random(11)
    for i in range(30):
        g.add_episode(world.episode(i % len(world.rows), world.random_groups(rng.randint(4, 8), rng)))
    scene = g.scenes()[0]
    specs = [s for s, _path in plan_specs_for_scene(g, scene, sorted(g.scene_nodes()[scene]), world.replayer,
                                                    PlanningConfig(per_scene=4, oversample=3), random.Random(1))]
    convs = [c for c in ConversationBuilder(EnvFactory(), SceneIndex([str(world.jsonl)]), tmp_path).build(specs)
             if c is not None]
    assert convs
    for conv in convs:
        system, reset = conv.messages[0]["content"], conv.messages[1]["content"]
        assert "Each turn may contain at most 4 actions (answer(...) included)" in system
        assert "pitch is clamped to +/-60 degrees" in system
        assert "You must complete the task within 10 turns" in system
        assert "rotate_ccw" not in system and "rotate_cw" not in system
        assert all(f"- {a} :" in system for a in NAV_ACTIONS)
        assert "Success thresholds: position error <= 0.5m, rotation error <= 30.0°" in reset
        assert reset.endswith("Step 1/10")
        moves = [m["content"] for m in conv.messages[2:-1:2]]
        for m in moves:
            acts = m.split("<action>")[1].split("</action>")[0].split("|")
            assert 1 <= len(acts) <= 4 and all(a in NAV_ACTIONS for a in acts)
        assert "answer(" in conv.messages[-1]["content"]


def test_replayer_matches_env_step(world):
    """Pitch clamp and snapping live in the manipulator: driving it directly == env.step."""
    rng = random.Random(3)
    replayer = make_replayer()
    for trial in range(12):
        idx = trial % len(world.rows)
        env = EnvFactory().make(world.jsonl, fallback=_blank)
        asyncio.run(env.reset(idx))
        start = [float(x) for x in env.current_pose6()]
        groups = world.random_groups(9, rng)
        if trial % 3 == 0:   # hammer the pitch clamp: 4 x 30 deg past +/-60
            groups = [("look_down",) * 4, ("look_down", "turn_left"), ("look_up",) * 4, ("look_up",) * 4] + groups[:4]
        expected = replayer.run(start, groups)
        for grp, want in zip(groups, expected):
            _obs, _r, done, info = asyncio.run(env.step(_resp(grp)))
            assert not info.get("error"), info
            got = env.current_pose6()
            assert pos_dist(got, want) < 1e-9 and rot_dist(got, want) < 1e-4   # arccos noise ~1e-6 deg
            assert abs(env.view_engine.pitch_deg()) <= 60.0 + 1e-6
            if done:
                break


def test_over_budget_turn_records_nothing(world, tmp_path):
    from view_agent.train.graphrl.vgd.conversation import FrameServer
    from view_agent.train.graphrl.vgd.record_env import RecordingScanNetIVP
    from view_agent.train.graphrl.vgd.trajectories import iter_records, observations

    cfg = {**DEFAULT_ENV_CONFIG, "jsonl_path": str(world.jsonl), "client_url": "http://unused.invalid",
           "vgd_record": {"dir": str(tmp_path / "traj"), "tag": "t"}}
    env = RecordingScanNetIVP(cfg)
    env.renderer = FrameServer(env, fallback=_blank)
    asyncio.run(env.reset(0))
    p0 = list(env.current_pose6())
    _obs, _r, done, info = asyncio.run(env.step(_resp(["move_forward"] * 4 + ["turn_left"])))
    assert "at most 4 actions" in info.get("error", "") and not done
    assert np.allclose(env.current_pose6(), p0)
    asyncio.run(env.step(_resp([f"answer({', '.join(str(x) for x in p0)})"])))
    rec = list(iter_records(tmp_path / "traj"))[0]
    assert rec["turns"][0]["actions"] == [] and rec["turns"][0]["ok"] is False
    assert rec["turns"][0]["format_correct"] is False and rec["submitted"]
    assert observations(rec)[1] == []


def test_recording_env_infos_equal_plain_env(world, tmp_path):
    """The recording env changes nothing the trainer sees: same obs, rewards, infos."""
    from view_agent.envs.scannet.scannet_ivp.env import ScanNetIVP
    from view_agent.train.graphrl.vgd.conversation import FrameServer
    from view_agent.train.graphrl.vgd.record_env import RecordingScanNetIVP

    base = {**DEFAULT_ENV_CONFIG, "jsonl_path": str(world.jsonl), "client_url": "http://unused.invalid"}
    plain, rec = ScanNetIVP(dict(base)), RecordingScanNetIVP({**base, "vgd_record": {"dir": str(tmp_path / "t")}})
    for env in (plain, rec):
        env.renderer = FrameServer(env, fallback=_blank)
    replies = [_resp(["turn_left", "move_forward"]), _resp(["move_forward"] * 5), _resp(["look_up", "look_up", "look_up"])]
    o1, i1 = asyncio.run(plain.reset(1))
    o2, i2 = asyncio.run(rec.reset(1))
    assert o1["obs_str"] == o2["obs_str"] and i1 == i2 and "success_no_submit" in i2
    pose = None
    for r in replies:
        s1, s2 = asyncio.run(plain.step(r)), asyncio.run(rec.step(r))
        assert s1[0]["obs_str"] == s2[0]["obs_str"] and s1[1:] == s2[1:]
        assert "success_no_submit" in s2[3] and "format_correct" in s2[3]
        pose = plain.current_pose6()
    ans = _resp([f"answer({', '.join(f'{x:.4f}' for x in pose)})"])
    s1, s2 = asyncio.run(plain.step(ans)), asyncio.run(rec.step(ans))
    assert s1[1:] == s2[1:] and s2[2] is True


def _k_row(tmp: Path, size: int, K):
    d = tmp / f"k{size}"
    d.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (size, size), (10, 20, 30)).save(d / "init.png")
    c2w = [[1, 0, 0, 1.0], [0, 0, 1, 2.0], [0, -1, 0, 1.4], [0, 0, 0, 1]]
    row = {"scene_id": "sceneK", "sample_id": "k", "image_detail": {
        "init_view": {"path": "init.png", "c2w_extrinsics": c2w, "c2w_intrinsics": K},
        "target_view": {"path": "init.png", "c2w_extrinsics": c2w, "c2w_intrinsics": K},
        "top_down_view": {"path": "init.png", "c2w_extrinsics": c2w, "c2w_intrinsics": K}},
        "meta": {"step_translation_m": 0.5, "step_rotation_deg": 30.0}}
    (d / "rows.jsonl").write_text(json.dumps(row) + "\n")
    return d / "rows.jsonl"


@pytest.mark.parametrize("size,K", [
    (256, [[231.0365, 0.0, 127.663], [0.0, 308.656, 129.5675], [0.0, 0.0, 1.0]]),   # rows of the ScanNet corpus
    (512, [[462.073, 0.0, 255.326], [0.0, 617.312, 259.135], [0.0, 0.0, 1.0]]),     # a 512-pixel corpus
])
def test_env_renderer_uses_the_env_K(tmp_path, size, K):
    jsonl = _k_row(tmp_path, size, K)
    env = EnvFactory().make(jsonl, fallback=_blank)
    asyncio.run(env.reset(0))
    renderer = EnvRenderer(env_config=dict(DEFAULT_ENV_CONFIG), work_dir=tmp_path / "r",
                           client_url="http://unused.invalid", scenes=SceneIndex([str(jsonl)]))
    got = renderer.render_K("sceneK")
    assert np.allclose(got, env.camera_intrinsics)
    assert np.isclose(got[0, 0], 231.0365, atol=1e-3) and np.isclose(got[1, 1], 308.656, atol=1e-3)


@pytest.mark.skipif(not SCANNET_TRAIN.is_file(), reason="ScanNet corpus not available")
def test_scannet_synthetic_reset_equals_dataset_reset(tmp_path):
    rows = [json.loads(l) for l in SCANNET_TRAIN.open() if l.strip()][:400:13]
    sub = tmp_path / "rows.jsonl"
    with open(sub, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    # the dataset rows keep their relative image paths: resolve them against the corpus
    factory = EnvFactory(env_config={**DEFAULT_ENV_CONFIG, "dataset_root": str(SCANNET_TRAIN.parent)})
    real = factory.make(sub)
    scenes = SceneIndex([str(SCANNET_TRAIN)])
    specs = []
    for r in rows:
        det = r["image_detail"]
        abspath = lambda p: str((SCANNET_TRAIN.parent / p).resolve())  # noqa: E731
        specs.append(PlanSpec(scene=r["scene_id"], init_pose=list(real._pose6_of(np.array(det["init_view"]["c2w_extrinsics"]))),
                              init_image=abspath(det["init_view"]["path"]), turns=[], views=[],
                              target_pose=list(real._pose6_of(np.array(det["target_view"]["c2w_extrinsics"]))),
                              target_image=abspath(det["target_view"]["path"]), sample_id=r["sample_id"]))
    syn_path = tmp_path / "syn.jsonl"
    with open(syn_path, "w") as fh:
        for s in specs:
            fh.write(json.dumps(synthetic_row(s, scenes, real)) + "\n")
    syn = EnvFactory().make(syn_path)
    assert asyncio.run(real.system_prompt()) == asyncio.run(syn.system_prompt())
    for i in range(len(rows)):
        o1, _ = asyncio.run(real.reset(i))
        k1 = np.array(real.camera_intrinsics)
        o2, _ = asyncio.run(syn.reset(i))
        assert o1["obs_str"] == o2["obs_str"]
        assert np.allclose(k1, syn.camera_intrinsics)
        im1, im2 = o1["multi_modal_input"]["<image>"], o2["multi_modal_input"]["<image>"]
        assert len(im1) == len(im2) == 3
        for a, b in zip(im1, im2):
            assert np.array_equal(np.asarray(a.convert("RGB")), np.asarray(b.convert("RGB")))
