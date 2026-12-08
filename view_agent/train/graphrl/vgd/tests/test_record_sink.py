"""Node-independent recording: episodes reach the driver through the Ray sink,
write failures are counted and surfaced, every node is probed, and a round that lost
episodes fails the graph stage."""
import asyncio
import json
import os
import stat
from pathlib import Path

import pytest
from PIL import Image

from view_agent.train.graphrl.vgd.conversation import DEFAULT_ENV_CONFIG, FrameServer
from view_agent.train.graphrl.vgd.trajectories import iter_records

ray = pytest.importorskip("ray")


def _blank(*_a, **_k):
    return Image.new("RGB", (256, 256), (30, 60, 90))


def _episode(env, idx=0):
    async def run():
        await env.reset(idx)
        await env.system_prompt()
        await env.step("<think>t</think><action>turn_left|move_forward</action>")
        await env.step("<think>t</think><action>move_up</action>")
        p = env.current_pose6()
        await env.step(f"<think>t</think><action>answer({', '.join(f'{x:.4f}' for x in p)})</action>")
        await env.close()
    asyncio.run(run())


def _env(world, rec):
    from view_agent.train.graphrl.vgd.record_env import RecordingScanNetIVP

    env = RecordingScanNetIVP({**DEFAULT_ENV_CONFIG, "jsonl_path": str(world.jsonl), "client_url": "http://unused.invalid",
                               "vgd_record": rec})
    env.renderer = FrameServer(env, fallback=_blank)
    return env


@pytest.fixture(scope="module")
def local_ray():
    ray.init(num_cpus=4, include_dashboard=False, logging_level="ERROR", log_to_driver=False,
             runtime_env={"env_vars": {"PYTHONPATH": os.environ.get("PYTHONPATH", "")}})
    yield ray
    ray.shutdown()


@ray.remote(num_cpus=1)
def _episode_in_worker(world_jsonl: str, rec: dict) -> dict:
    """An env in a Ray worker (as in a VAGEN rollout on any node) whose OWN disk writes fail:
    the record can only arrive through the sink actor (another process)."""
    import view_agent.train.graphrl.vgd.record_env as re_mod
    from view_agent.train.graphrl.vgd.conversation import DEFAULT_ENV_CONFIG as CFG, FrameServer as FS

    def no_local_write(*a, **k):
        raise OSError("this worker has no access to the experiment directory")

    re_mod.append_record = no_local_write
    re_mod.save_frame_png = no_local_write
    env = re_mod.RecordingScanNetIVP({**CFG, "jsonl_path": world_jsonl, "client_url": "http://unused.invalid",
                                      "vgd_record": rec})
    env.renderer = FS(env, fallback=lambda *a, **k: Image.new("RGB", (256, 256), (30, 60, 90)))
    _episode(env)
    return {"failures": env.vgd_record_failures, "written": env.vgd_records_written, "pid": os.getpid()}


def test_worker_records_arrive_through_the_sink(local_ray, world, tmp_path):
    from view_agent.train.graphrl.vgd.record_sink import read_stats

    rec = {"dir": str(tmp_path / "traj"), "tag": "rl_iter0", "policy": "rl"}
    out = ray.get([_episode_in_worker.remote(str(world.jsonl), rec) for _ in range(3)])
    assert all(o["failures"] == 0 and o["written"] == 1 for o in out)
    recs = list(iter_records(tmp_path / "traj" / "rl_iter0"))
    assert len(recs) == 3
    for r in recs:                                   # every referenced frame was written by the sink
        imgs = [r["init"]["image"]] + [t["image"] for t in r["turns"] if t.get("image")]
        assert len(imgs) == 3 and all(Path(p).is_file() for p in imgs)
    st = read_stats(tmp_path / "traj")
    assert st["records"] == 3 and st["errors"] == 0 and st["frames_written"] >= 3


def test_probe_every_node(local_ray, tmp_path):
    from view_agent.train.graphrl.vgd.record_sink import ensure_sink_and_probe

    info = ensure_sink_and_probe(tmp_path / "traj", tmp_path / "traj" / "frames", expect_nodes=1)
    assert info["nodes"] == 1 and all(Path(p).is_file() for p in info["probes"])
    with pytest.raises(RuntimeError, match="alive Ray nodes"):
        ensure_sink_and_probe(tmp_path / "traj", None, expect_nodes=2)


def test_sink_write_failure_is_counted_not_swallowed(local_ray, world, tmp_path):
    from view_agent.train.graphrl.vgd.record_sink import get_sink, read_stats

    rec = {"dir": str(tmp_path / "traj"), "tag": "rl_iter0", "sink": "ray"}
    ray.get(get_sink(tmp_path / "traj", tmp_path / "traj" / "frames").get_stats.remote())   # sink up, stats written
    (tmp_path / "traj" / "rl_iter0").mkdir(parents=True)
    os.chmod(tmp_path / "traj" / "rl_iter0", stat.S_IRUSR | stat.S_IXUSR)                    # record dir unwritable
    try:
        env = _env(world, rec)
        _episode(env)
        assert env.vgd_record_failures == 1 and env.vgd_records_written == 0
        st = read_stats(tmp_path / "traj")
        assert st["errors"] >= 1 and st["last_errors"]
        strict = _env(world, {**rec, "strict": True})
        with pytest.raises(Exception):
            _episode(strict)
    finally:
        os.chmod(tmp_path / "traj" / "rl_iter0", stat.S_IRWXU)


def test_direct_write_failure_is_counted(world, tmp_path):
    rec = {"dir": str(tmp_path / "traj"), "tag": "t", "sink": "direct"}
    (tmp_path / "traj").mkdir()
    os.chmod(tmp_path / "traj", stat.S_IRUSR | stat.S_IXUSR)
    try:
        env = _env(world, rec)
        _episode(env)
        assert env.vgd_record_failures >= 1 and env.vgd_records_written == 0     # frames and the record
        with pytest.raises(OSError):
            _episode(_env(world, {**rec, "strict": True}))
    finally:
        os.chmod(tmp_path / "traj", stat.S_IRWXU)


def test_round_with_lost_episodes_fails_the_graph_stage(world, tmp_path, monkeypatch):
    from view_agent.train.graphrl.vgd.controller import Pipeline, finalize_config, load_config
    from view_agent.train.graphrl.vgd.trajectories import append_record

    configs = Path(__file__).resolve().parents[1] / "configs"
    monkeypatch.setenv("VGD_EXP_ROOT", str(tmp_path / "exps"))
    monkeypatch.setenv("VGD_TRAIN_JSONL", str(world.jsonl))
    monkeypatch.setenv("VGD_DEV_JSONL", str(world.jsonl))
    monkeypatch.setenv("VGD_DEV_SUBSET_FILE", "")
    p = Pipeline(finalize_config(load_config(configs / "scannet_main_method.yaml", ["rl.steps=2", "rl.train_batch=8"])))
    assert p.expected_episodes(0) == 16
    d = p.exp / "trajectories" / "rl_iter0"
    for i in range(15):                                    # 15 of 16: 93.75% < 95%
        append_record(d / f"node{i % 2}.jsonl", world.episode(i % len(world.rows), [("turn_left",)]))
    with pytest.raises(RuntimeError, match="only 15 of 16 episodes"):
        p.check_round_episodes(0)
    append_record(d / "node1.jsonl", world.episode(0, [("turn_left",)]))
    assert p.check_round_episodes(0)["episodes"] == 16
