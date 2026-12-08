"""Incremental ingestion into the persistent graph (the background process during RL)."""
import json
from pathlib import Path

from view_agent.train.graphrl.vgd.graph import GraphConfig, ViewGraph
from view_agent.train.graphrl.vgd.graph_update import load_state, snapshot, update_once, watch
from view_agent.train.graphrl.vgd.trajectories import append_record


def test_incremental_ingest_and_partial_lines(world, tmp_path):
    traj = tmp_path / "trajectories" / "rl_iter0"
    f = traj / "host_1.jsonl"
    recs = [world.episode(i % 3, world.random_groups(4)) for i in range(6)]
    for r in recs[:3]:
        append_record(f, r)
    with open(f, "a") as fh:                         # a write in progress (no newline yet)
        fh.write(json.dumps(recs[3])[:50])
    root = tmp_path / "graph"
    e1 = update_once(root, [traj], GraphConfig(), tag="iter0")
    assert e1["episodes_added"] == 3
    off = load_state(root)[str(f.resolve())]
    with open(f, "a") as fh:                         # the writer finishes the line
        fh.write(json.dumps(recs[3])[50:] + "\n")
    append_record(f, recs[4])
    append_record(traj / "host_2.jsonl", recs[5])
    e2 = update_once(root, [traj], GraphConfig(), tag="iter0")
    assert e2["episodes_added"] == 3 and e2["episodes"] == 6
    assert load_state(root)[str(f.resolve())] > off
    e3 = update_once(root, [traj], GraphConfig(), tag="iter0")
    assert e3["episodes_added"] == 0
    g = ViewGraph.load(root)
    assert len(g.episodes) == 6 and len(g.history) == 2


def test_snapshot_is_standalone(world, tmp_path):
    traj = tmp_path / "t"
    for i in range(4):
        append_record(traj / "a.jsonl", world.episode(i % 3, world.random_groups(5)))
    root = tmp_path / "graph"
    update_once(root, [traj], GraphConfig())
    out = snapshot(root, "iter0", validity=True)
    assert out["validity"]["edges"]["within_pct"] == 100.0
    snap = ViewGraph.load(root / "snapshots" / "iter0")
    assert snap.num_nodes == out["stats"]["nodes"]
    assert all(snap.image_path(n).is_file() for n in snap.nodes)
    # the live graph keeps growing; the snapshot does not
    append_record(traj / "a.jsonl", world.episode(0, world.random_groups(6)))
    update_once(root, [traj], GraphConfig())
    assert ViewGraph.load(root / "snapshots" / "iter0").num_nodes == snap.num_nodes


def test_watch_stops_after_final_pass(world, tmp_path):
    traj = tmp_path / "t"
    append_record(traj / "a.jsonl", world.episode(0, world.random_groups(3)))
    stop = tmp_path / "RL_FINISHED"
    stop.touch()
    watch(tmp_path / "graph", [traj], interval=0.01, stop_file=stop, config=GraphConfig())
    assert len(ViewGraph.load(tmp_path / "graph").episodes) == 1


def test_no_merge_config_is_sticky(world, tmp_path):
    traj = tmp_path / "t"
    rec = world.episode(0, [("move_forward",), ("move_forward",)])
    append_record(traj / "a.jsonl", rec)
    root = tmp_path / "chain"
    update_once(root, [traj], GraphConfig(merge=False))
    append_record(traj / "a.jsonl", {**rec, "episode_uid": "again"})
    update_once(root, [traj], GraphConfig())        # a stored graph keeps its own merge rule
    g = ViewGraph.load(root)
    assert g.cfg.merge is False and g.num_nodes == 6
