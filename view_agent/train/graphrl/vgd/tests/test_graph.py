"""View graph construction: merge rule, edge redirection + dedup, filters, persistence."""
import copy
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from view_agent.train.graphrl.vgd.graph import GraphConfig, ViewGraph
from view_agent.train.graphrl.vgd.images import FilterConfig, passes_filter
from view_agent.train.graphrl.vgd.trajectories import Observation, observations
from view_agent.train.graphrl.vgd.tests.synth import noise_image


def _rot(pose, axis, deg):
    """``pose`` rotated by ``deg`` about the world ``axis`` (camera centre fixed)."""
    Rm = R.from_rotvec(np.asarray(axis, float) * np.radians(deg)).as_matrix() @ R.from_euler("xyz", pose[3:], degrees=True).as_matrix()
    return list(pose[:3]) + list(R.from_matrix(Rm).as_euler("xyz", degrees=True))


def _obs(world, scene, pose, kind="ok"):
    return Observation(list(pose), world.frame(scene, pose, kind), 0)


def test_filter_thresholds():
    cfg = FilterConfig()
    a = np.full((100, 100, 3), 255, np.uint8)
    rs = np.random.RandomState(0)
    a[:30] = rs.randint(0, 200, size=(30, 100, 3))          # 70% void -> not "> 0.7" -> keep
    assert passes_filter(a, cfg)
    a[29] = 255                                              # 71% void -> reject
    assert not passes_filter(a, cfg)
    flat = np.full((64, 64, 3), 128, np.uint8)
    flat[0, :8] = 140                                        # std << 10 -> reject
    assert not passes_filter(flat, cfg)
    assert passes_filter(np.asarray(noise_image("x")), cfg)
    assert not passes_filter(np.asarray(noise_image("x", kind="void")), cfg)
    assert not passes_filter(np.asarray(noise_image("x", kind="flat")), cfg)


def test_merge_rule_boundaries(world):
    g = ViewGraph(None, GraphConfig(copy_images=False))
    s = "scene0001_00"
    p = world.init_pose(0)
    a = g.resolve(s, _obs(world, s, p), {})
    near = list(p); near[0] += 0.2
    assert g.resolve(s, _obs(world, s, near), {}) == a                     # 0.2 m < 0.25 -> merge
    edge = list(p); edge[1] += 0.25
    b = g.resolve(s, _obs(world, s, edge), {})
    assert b != a                                                           # exactly 0.25 m: strict -> new node
    far = list(p); far[2] -= 0.26
    assert g.resolve(s, _obs(world, s, far), {}) not in (a, None)
    assert g.resolve(s, _obs(world, s, _rot(p, (0, 0, 1), 10.0)), {}) == a  # 10 deg < 15 -> merge
    c = g.resolve(s, _obs(world, s, _rot(p, (0, 0, 1), 15.5)), {})
    assert c != a                                                           # 15.5 deg -> new node
    both = _rot(near, (0, 0, 1), 20.0)                                      # 0.2 m / 20 deg from a,
    assert g.resolve(s, _obs(world, s, both), {}) == c                      # 0.2 m / 4.5 deg from c
    assert g.resolve("scene0002_00", _obs(world, "scene0002_00", p), {}) != a  # other scene never merges
    assert g.counters["obs_merged"] == 3


def test_nearest_candidate_wins(world):
    g = ViewGraph(None, GraphConfig(copy_images=False))
    s = "scene0001_00"
    p = world.init_pose(1)
    a = g.resolve(s, _obs(world, s, p), {})
    q = list(p); q[0] += 0.3
    b = g.resolve(s, _obs(world, s, q), {})
    assert a != b
    mid = list(p); mid[0] += 0.2                                            # 0.2 from a, 0.1 from b
    assert g.resolve(s, _obs(world, s, mid), {}) == b


def test_edge_redirect_and_dedup(world):
    g = ViewGraph(None, GraphConfig(copy_images=False))
    groups = [("turn_left", "move_forward"), ("move_right",)]
    e1 = world.episode(0, groups)
    g.add_episode(e1)
    assert g.num_nodes == 3 and g.num_edges == 2
    g.add_episode(world.episode(0, groups))                                 # identical revisit
    assert g.num_nodes == 3 and g.num_edges == 2
    assert all(meta["n"] == 2 for meta in g.edges.values())
    # an episode starting 0.1 m off: every observation merges into e1's nodes, its first
    # edge is redirected onto (init, n1, actions) and deduplicated; a new action out of the
    # merged node becomes a new edge OF THE EXISTING NODE
    off = list(world.init_pose(0)); off[0] += 0.1
    e3 = world.episode(0, [("turn_left", "move_forward"), ("look_down",)], start_pose=off)
    g.add_episode(e3)
    assert g.num_nodes == 4                                                  # only the look_down view is new
    init_node = next(n for n in g.nodes.values() if n.src.get("ep") == e1["episode_uid"] and n.src.get("t") == 0)
    n1 = next(n for n in g.nodes.values() if n.src.get("ep") == e1["episode_uid"] and n.src.get("t") == 1)
    assert g.edges[(init_node.id, n1.id, ("turn_left", "move_forward"))]["n"] == 3
    outs = {k[2] for k in g.out_edges(n1.id)}
    assert outs == {("move_right",), ("look_down",)}
    assert g.counters["edges_dedup"] == 3


def test_self_loop_dropped(world):
    g = ViewGraph(None, GraphConfig(copy_images=False))
    g.add_episode(world.episode(1, [("turn_left", "turn_right"), ("move_forward",)]))
    assert g.counters["self_loops"] == 1
    assert g.num_nodes == 2 and g.num_edges == 1


def test_filtered_frames_cut_transitions(world):
    g = ViewGraph(None, GraphConfig(copy_images=False))
    rec = world.episode(2, [("move_up",), ("move_up",), ("move_up",)], bad_turns={2: "void"})
    g.add_episode(rec)
    # views: init, t1, [t2 void], t3 -> nodes init, t1, t3; only init->t1 survives
    assert g.num_nodes == 3
    assert g.num_edges == 1
    assert g.counters["obs_filtered"] == 1
    assert g.counters["transitions_dropped_filtered"] == 2
    rec2 = world.episode(2, [("move_down",)], bad_turns={1: "flat"})
    g.add_episode(rec2)
    assert g.counters["obs_filtered"] == 2


def test_broken_chain_after_unrendered_move(world):
    rec = world.episode(0, [("move_left",), ("move_left",), ("move_left",)])
    rec["turns"][1]["image"] = None                                          # moved, nothing rendered
    obs, trans = observations(rec)
    assert [o.turn for o in obs] == [0, 1, 3]
    assert [(t.src.turn, t.dst.turn) for t in trans] == [(0, 1)]
    rec["turns"][1]["actions"] = []                                          # pure format error: chain intact
    rec["turns"][1]["image"] = None
    rec["turns"][2]["pose_before"] = rec["turns"][0]["pose_after"]
    obs, trans = observations(rec)
    assert [(t.src.turn, t.dst.turn) for t in trans] == [(0, 1), (1, 3)]


def test_persistence_and_accumulation(world, tmp_path):
    root = tmp_path / "graph"
    g = ViewGraph(root, GraphConfig())
    eps = [world.episode(i % 3, world.random_groups(4)) for i in range(6)]
    for e in eps[:4]:
        g.add_episode(e)
    g.save()
    st = g.stats()
    h = ViewGraph.load(root)
    assert h.num_nodes == g.num_nodes and h.num_edges == g.num_edges
    assert set(h.edges) == set(g.edges)
    assert all((root / n.image).is_file() for n in h.nodes.values())     # images copied into the graph
    assert not h.add_episode(eps[0])                                     # already ingested -> no-op
    assert h.num_nodes == st["nodes"]
    h.add_episode(eps[4])
    h.add_episode(copy.deepcopy(eps[1]) | {"episode_uid": "replay-of-1"})  # same views: all merge
    assert h.counters["obs_merged"] >= len(eps[1]["turns"]) + 1
    h.save()
    k = ViewGraph.load(root)
    assert k.num_nodes == h.num_nodes and k.num_edges == h.num_edges and len(k.episodes) == 6
    # the merge index is rebuilt on load: an exact revisit resolves to the stored node
    n0 = next(iter(k.nodes.values()))
    assert k.find_merge(n0.scene, n0.pose) == n0.id


def test_no_merge_gives_disjoint_chains(world):
    g = ViewGraph(None, GraphConfig(merge=False, copy_images=False))
    groups = [("turn_left",), ("move_forward",), ("move_forward",)]
    g.add_episode(world.episode(0, groups))
    g.add_episode(world.episode(0, groups))
    assert g.num_nodes == 8 and g.num_edges == 6
    assert max(len(g.out_edges(n)) for n in g.nodes) == 1


def test_stats(world):
    g = ViewGraph(None, GraphConfig(copy_images=False))
    g.add_episode(world.episode(0, [("move_forward", "turn_left"), ("look_up",)]))
    st = g.stats()
    assert st["scenes"] == 1 and st["edges"] == 2
    assert st["avg_actions_per_edge"] == pytest.approx(1.5)
    assert sum(st["action_share_pct"].values()) == pytest.approx(100.0, abs=0.05)


def test_node_images_stay_with_their_pose_after_an_interrupted_run(world, tmp_path):
    """Images written, graph.json never saved (killed), rerun ingests in another
    order -> every node's image must still be the frame of ITS pose."""
    import random as _random

    root = tmp_path / "graph"
    rng = _random.Random(7)
    eps = [world.episode(i % len(world.rows), world.random_groups(4, rng)) for i in range(8)]
    killed = ViewGraph(root, GraphConfig())
    killed.add_episodes(eps[:4])                 # node images exported ...
    assert not (root / "graph.json").exists()    # ... but the save never happened
    rerun = ViewGraph(root, GraphConfig())
    rerun.add_episodes(eps[4:] + eps[:4])        # other order: other node counters
    rerun.save()
    assert rerun.num_nodes > 4
    for n in rerun.nodes.values():
        assert (root / n.image).read_bytes() == Path(world.frame(n.scene, n.pose)).read_bytes(), n.id
