"""Path sampling: lengths, uniqueness, per-scene counts, balance over lengths, chain variant."""
import random
from collections import Counter

import pytest

from view_agent.train.graphrl.vgd.graph import GraphConfig, ViewGraph
from view_agent.train.graphrl.vgd.sampling import (
    balanced_quotas, sample_balanced, sample_paths, select_balanced,
)


@pytest.fixture(scope="module")
def big_graph(world):
    g = ViewGraph(None, GraphConfig(copy_images=False))
    rng = random.Random(1)
    for i in range(60):
        g.add_episode(world.episode(i % len(world.rows), world.random_groups(rng.randint(4, 9), rng)))
    return g


def _check_path(g, scene, p):
    nodes = p.nodes
    assert len(set(nodes)) == len(nodes), "paths are simple"
    assert g.nodes[nodes[0]].scene == scene
    for e in p.edges:
        assert e in g.edges
    for a, b in zip(p.edges, p.edges[1:]):
        assert a[1] == b[0]


def test_lengths_and_uniqueness(big_graph):
    g = big_graph
    rng = random.Random(0)
    for scene, ids in g.scene_nodes().items():
        paths = sample_paths(g, scene, sorted(ids), 50, rng, min_len=3, max_len=5)
        assert paths, scene
        assert len({p.key() for p in paths}) == len(paths)
        for p in paths:
            assert 3 <= p.length <= 5
            _check_path(g, scene, p)
        exact = sample_paths(g, scene, sorted(ids), 20, rng, exact_len=4)
        assert all(p.length == 4 for p in exact)


def test_balanced_quotas():
    assert balanced_quotas(15, [2, 3, 4, 5]) == {2: 4, 3: 4, 4: 4, 5: 3}
    assert sum(balanced_quotas(20, [3, 4, 5]).values()) == 20


def test_balanced_selection_counts(big_graph):
    g = big_graph
    rng = random.Random(0)
    for scene, ids in g.scene_nodes().items():
        pools = sample_balanced(g, scene, sorted(ids), 15, rng, 2, 5, oversample=5)
        if min(len(v) for v in pools.values()) < 4:
            continue
        chosen = select_balanced(pools, 15, rng)
        assert len(chosen) == 15
        assert Counter(p.length for p in chosen) == Counter({2: 4, 3: 4, 4: 4, 5: 3})


def test_balanced_shortfall_refills(world):
    # chains of exactly 3 edges: lengths 4 and 5 do not exist, the quota moves to 2 and 3
    g = ViewGraph(None, GraphConfig(merge=False, copy_images=False))
    rng = random.Random(3)
    for i in range(12):
        g.add_episode(world.episode(0, world.random_groups(3, rng)))
    scene = world.rows[0]["scene_id"]
    ids = sorted(g.scene_nodes()[scene])
    pools = sample_balanced(g, scene, ids, 15, rng, 2, 5, oversample=5)
    assert not pools[4] and not pools[5]
    chosen = select_balanced(pools, 15, rng)
    assert len(chosen) == 15
    assert set(p.length for p in chosen) <= {2, 3}


def test_chain_variant_stays_within_one_trajectory(world):
    g = ViewGraph(None, GraphConfig(merge=False, copy_images=False))
    rng = random.Random(5)
    for i in range(10):
        g.add_episode(world.episode(i % 3, world.random_groups(6, rng)))
    rng = random.Random(0)
    for scene, ids in g.scene_nodes().items():
        for p in sample_paths(g, scene, sorted(ids), 30, rng, min_len=3, max_len=5):
            eps = {g.nodes[n].src["ep"] for n in p.nodes}
            assert len(eps) == 1
            turns = [g.nodes[n].src["t"] for n in p.nodes]
            assert turns == sorted(turns)
