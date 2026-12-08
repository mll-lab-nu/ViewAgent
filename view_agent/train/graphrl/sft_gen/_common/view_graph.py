"""The view graph of one prompt: every pose its rollouts stood at, joined by atomic actions.

All episodes of a prompt start from the same initial pose, so they share one lattice and
their poses coincide exactly (``pose_key``); different prompts do not (their initial
positions are not on a common lattice), which is why the graph is per prompt.

Nodes are poses; an edge is ONE action letter. A turn that batched several actions is
replayed through the manipulator and split into a chain, so intermediate poses become
nodes too (unrendered ones carry no frame and cannot be hindsight targets, but they can
lie on a path).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from view_agent.envs._common.manipulator import KEYMAP
from view_agent.train.graphrl.sft_gen._common.nav import PoseKey, apply_actions, make_manipulator, pose_key, to_c2w, _c2w_to_se3
from view_agent.train.graphrl.sft_gen._common.pool import Episode, Turn


@dataclass
class Node:
    key: PoseKey
    pose: List[float]
    frames: List[Tuple[str, int, str]] = field(default_factory=list)   # (episode_id, turn, image path)
    visits: int = 0                                                    # atomic visits, all episodes

    @property
    def rendered(self) -> bool:
        return bool(self.frames)


@dataclass
class Step:
    """One atomic move of one episode: node -> node by one action."""
    episode_id: str
    turn: int
    sub: int                 # index inside the turn's action batch
    src: PoseKey
    dst: PoseKey
    action: str              # action name


class ViewGraph:
    def __init__(self, jsonl_idx: int, init_pose: Sequence[float], target_pose: Sequence[float]):
        self.jsonl_idx = jsonl_idx
        self.init_key = pose_key(init_pose)
        self.target_key = pose_key(target_pose)
        self.nodes: Dict[PoseKey, Node] = {}
        self.edges: Dict[Tuple[PoseKey, PoseKey], str] = {}      # one action per ordered pair
        self.out: Dict[PoseKey, Dict[PoseKey, str]] = {}
        self.paths: Dict[str, List[Step]] = {}                    # episode_id -> atomic steps
        self._node(init_pose)

    # ------------------------------------------------------------------ building
    def _node(self, pose: Sequence[float]) -> Node:
        k = pose_key(pose)
        n = self.nodes.get(k)
        if n is None:
            n = Node(key=k, pose=[float(x) for x in pose])
            self.nodes[k] = n
            self.out[k] = {}
        return n

    def _edge(self, src: PoseKey, dst: PoseKey, action: str) -> None:
        if src == dst:
            return
        self.edges.setdefault((src, dst), action)
        self.out[src].setdefault(dst, action)

    def add_episode(self, ep: Episode) -> None:
        """Replay the episode's navigation turns into nodes and atomic edges."""
        steps: List[Step] = []
        init = self._node(ep.init_pose)
        init.visits += 1
        vm = make_manipulator()
        for t in ep.turns:
            if not t.ok or not t.actions:
                continue
            src_node = self._node(t.pose_before)
            src_node.frames.append((ep.episode_id, t.turn, t.image_current))
            vm.reset(to_c2w(t.pose_before))
            cur = pose_key(t.pose_before)
            for i, a in enumerate(t.actions):
                letter = KEYMAP.get(a)
                if letter is None:
                    break
                vm.step(letter)
                nxt_pose = [float(x) for x in _c2w_to_se3(vm.get_pose(mode="c2w"))]
                nxt = self._node(nxt_pose)
                nxt.visits += 1
                self._edge(cur, nxt.key, a)
                steps.append(Step(ep.episode_id, t.turn, i, cur, nxt.key, a))
                cur = nxt.key
            if t.pose_after is not None and pose_key(t.pose_after) != cur:
                # The environment landed elsewhere (a rejected sub-action, a rollback):
                # trust the environment and stitch a direct edge so the path stays real.
                real = self._node(t.pose_after)
                real.visits += 1
                self._edge(cur, real.key, "|".join(t.actions))
                steps.append(Step(ep.episode_id, t.turn, len(t.actions), cur, real.key, "|".join(t.actions)))
        # the pose the episode submitted from (or ended at) was seen too
        if ep.turns:
            last = ep.turns[-1]
            if last.ok:
                self._node(last.pose_before).frames.append((ep.episode_id, last.turn, last.image_current))
        self.paths[ep.episode_id] = steps

    # ------------------------------------------------------------------ queries
    def bfs(self, start: Optional[PoseKey] = None) -> Tuple[Dict[PoseKey, int], Dict[PoseKey, Optional[PoseKey]]]:
        """Unit-cost shortest paths over atomic edges from ``start`` (default: init)."""
        start = start or self.init_key
        dist: Dict[PoseKey, int] = {start: 0}
        parent: Dict[PoseKey, Optional[PoseKey]] = {start: None}
        q = deque([start])
        while q:
            u = q.popleft()
            for v in self.out.get(u, {}):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    parent[v] = u
                    q.append(v)
        return dist, parent

    def shortest_path(self, dst: PoseKey, src: Optional[PoseKey] = None) -> Optional[List[Tuple[PoseKey, str, PoseKey]]]:
        dist, parent = self.bfs(src)
        if dst not in dist:
            return None
        path: List[Tuple[PoseKey, str, PoseKey]] = []
        cur = dst
        while parent[cur] is not None:
            p = parent[cur]
            path.append((p, self.edges[(p, cur)], cur))
            cur = p
        path.reverse()
        return path

    def episode_prefix_lengths(self, episode_id: str) -> Dict[PoseKey, int]:
        """First atomic index at which the episode reached each node."""
        first: Dict[PoseKey, int] = {self.init_key: 0}
        for i, s in enumerate(self.paths.get(episode_id, []), start=1):
            first.setdefault(s.dst, i)
        return first

    def _own_edges(self, steps: Sequence[Step]) -> Dict[PoseKey, set]:
        out: Dict[PoseKey, set] = {}
        for s in steps:
            out.setdefault(s.src, set()).add(s.dst)
        return out

    def _bfs_over(self, adj: Dict[PoseKey, set]) -> Dict[PoseKey, int]:
        dist = {self.init_key: 0}
        q = deque([self.init_key])
        while q:
            u = q.popleft()
            for v in adj.get(u, ()):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        return dist

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict:
        n_ep = len(self.paths)
        dist, _ = self.bfs()
        visitors: Dict[PoseKey, set] = {}
        for eid, steps in self.paths.items():
            visitors.setdefault(self.init_key, set()).add(eid)
            for s in steps:
                visitors.setdefault(s.dst, set()).add(eid)
        junctions = [k for k, v in visitors.items() if len(v) >= 2 and k != self.init_key]
        # A shortcut: the union graph reaches a node in fewer atomic steps than the episode
        # took. Two kinds are told apart: one the episode's OWN edges already give (it
        # looped or backtracked) and one that needs a sibling's edges (cross-trajectory),
        # which is the only kind a single-trajectory relabel cannot produce.
        shortcut_eps, cross_eps, best_saving, best_cross, saving_sum, n_pairs = set(), set(), 0, 0, 0, 0
        for eid, steps in self.paths.items():
            first = self.episode_prefix_lengths(eid)
            own_dist = self._bfs_over(self._own_edges(steps))
            for k, own in first.items():
                if k == self.init_key:
                    continue
                n_pairs += 1
                d = dist.get(k)
                if d is not None and d < own:
                    shortcut_eps.add(eid)
                    best_saving = max(best_saving, own - d)
                    saving_sum += own - d
                    if d < own_dist.get(k, own):
                        cross_eps.add(eid)
                        best_cross = max(best_cross, own_dist.get(k, own) - d)
        rendered = sum(1 for n in self.nodes.values() if n.rendered)
        return {
            "jsonl_idx": self.jsonl_idx, "episodes": n_ep, "nodes": len(self.nodes), "rendered_nodes": rendered,
            "edges": len(self.edges), "junction_nodes": len(junctions),
            "episodes_with_shortcut": len(shortcut_eps), "max_saving": best_saving,
            "episodes_with_cross_shortcut": len(cross_eps), "max_cross_saving": best_cross,
            "mean_saving_per_visit": (saving_sum / n_pairs) if n_pairs else 0.0,
            "target_reached": self.target_key in dist,
            "target_graph_dist": dist.get(self.target_key),
        }


def build_graph(episodes: Sequence[Episode]) -> ViewGraph:
    """The union graph of these episodes: one prompt's rollouts, or every rollout of a
    scene (prompts of one scene sit on different lattices, so their nodes rarely coincide,
    but a view any of them rendered is a valid goal for the others). ``jsonl_idx`` /
    ``init_key`` are those of the first episode and only meaningful for the prompt case."""
    assert episodes, "no episodes"
    idx = episodes[0].jsonl_idx
    assert len({e.scene_id for e in episodes}) == 1, "episodes of different scenes"
    g = ViewGraph(idx, episodes[0].init_pose, episodes[0].target_pose)
    for ep in episodes:
        g.add_episode(ep)
    return g


__all__ = ["Node", "Step", "ViewGraph", "build_graph"]
