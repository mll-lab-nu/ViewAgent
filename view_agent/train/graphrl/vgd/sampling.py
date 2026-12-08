"""Path sampling from the view graph (App. C.6, Table 21).

A path ``P = (v0, a1, v1, ..., aK, vK)`` is a random walk over directed edges that never
revisits a node, started at a uniformly drawn node of one scene (the paper
implementation's ``_sample_paths_for_scene``):

- the walk length is drawn uniformly from ``[min_len, max_len]`` (or fixed with
  ``exact_len``); at each step one out-edge to an unvisited node is drawn uniformly;
  a walk that gets stuck early is kept if it reached ``min_len`` (with ``exact_len``: only
  if it reached exactly that length);
- paths are unique by their edge sequence; at most ``n * attempts_factor`` walks are tried.

``sample_balanced`` gives equal quotas per path length (the view-difference tasks:
"balanced sampling ensures equal representation across path lengths"); shortfalls of one
length are filled from the others.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from view_agent.train.graphrl.vgd.graph import EdgeKey, ViewGraph


@dataclass
class GraphPath:
    scene: str
    edges: List[EdgeKey] = field(default_factory=list)

    @property
    def nodes(self) -> List[str]:
        if not self.edges:
            return []
        return [self.edges[0][0]] + [e[1] for e in self.edges]

    @property
    def actions(self) -> List[Tuple[str, ...]]:
        return [e[2] for e in self.edges]

    @property
    def length(self) -> int:
        return len(self.edges)

    @property
    def n_actions(self) -> int:
        return sum(len(e[2]) for e in self.edges)

    def key(self) -> Tuple[EdgeKey, ...]:
        return tuple(self.edges)


def random_walk(graph: ViewGraph, start: str, target_len: int, rng: random.Random) -> List[EdgeKey]:
    visited: Set[str] = {start}
    cur = start
    edges: List[EdgeKey] = []
    for _ in range(target_len):
        pool = [e for e in graph.out_edges(cur) if e[1] not in visited]
        if not pool:
            break
        e = rng.choice(pool)
        edges.append(e)
        visited.add(e[1])
        cur = e[1]
    return edges


def sample_paths(graph: ViewGraph, scene: str, node_ids: Sequence[str], n: int, rng: random.Random,
                 min_len: int = 1, max_len: int = 1, exact_len: Optional[int] = None,
                 attempts_factor: int = 30, seen: Optional[Set[Tuple[EdgeKey, ...]]] = None) -> List[GraphPath]:
    """Up to ``n`` unique random-walk paths starting in ``scene``."""
    if n <= 0 or not node_ids:
        return []
    seen = set() if seen is None else seen
    starts = [nid for nid in node_ids if graph.out_edges(nid)]
    if not starts:
        return []
    out: List[GraphPath] = []
    attempts = 0
    while len(out) < n and attempts < n * attempts_factor:
        attempts += 1
        start = rng.choice(starts)
        L = exact_len if exact_len is not None else rng.randint(min_len, max_len)
        edges = random_walk(graph, start, L, rng)
        if exact_len is not None:
            if len(edges) != exact_len:
                continue
        elif len(edges) < min_len:
            continue
        key = tuple(edges)
        if key in seen:
            continue
        seen.add(key)
        out.append(GraphPath(scene, edges))
    return out


def balanced_quotas(n: int, lengths: Sequence[int]) -> Dict[int, int]:
    base, extra = divmod(n, len(lengths))
    return {L: base + (1 if i < extra else 0) for i, L in enumerate(lengths)}


def sample_balanced(graph: ViewGraph, scene: str, node_ids: Sequence[str], n: int, rng: random.Random,
                    min_len: int, max_len: int, oversample: int = 1, attempts_factor: int = 30) -> Dict[int, List[GraphPath]]:
    """Candidate pools per exact length, ``oversample * quota`` each (the caller selects)."""
    lengths = list(range(min_len, max_len + 1))
    quotas = balanced_quotas(n, lengths)
    seen: Set[Tuple[EdgeKey, ...]] = set()
    pools: Dict[int, List[GraphPath]] = {}
    for L in lengths:
        want = max(1, quotas[L]) * max(1, oversample) if quotas[L] else 0
        pools[L] = sample_paths(graph, scene, node_ids, want, rng, exact_len=L,
                                attempts_factor=attempts_factor, seen=seen)
    return pools


def select_balanced(pools: Dict[int, List], n: int, rng: random.Random) -> List:
    """Equal per-length quotas from ``pools``; shortfalls refilled from the other lengths."""
    lengths = sorted(pools)
    quotas = balanced_quotas(n, lengths)
    chosen: List = []
    rest: List = []
    for L in lengths:
        pool = list(pools[L])
        rng.shuffle(pool)
        chosen.extend(pool[: quotas[L]])
        rest.extend(pool[quotas[L]:])
    if len(chosen) < n and rest:
        rng.shuffle(rest)
        chosen.extend(rest[: n - len(chosen)])
    return chosen[:n]


__all__ = ["GraphPath", "balanced_quotas", "random_walk", "sample_balanced", "sample_paths", "select_balanced"]
