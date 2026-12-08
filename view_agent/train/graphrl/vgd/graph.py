"""The persistent view graph (App. C.5).

Node = one viewpoint of a scene: its 6-DoF pose and the view rendered there (the image of
the observation that created the node). Directed edge = the camera-action sequence of one
turn that took the agent from one observed view to the next (1-4 actions).

Construction, per observation of an episode, in episode order:
  1. image filter first ("before adding a node"): void fraction > 0.7 or pixel std < 10
     discards the observation, and with it every transition into or out of it;
  2. merge: if an existing node of the same scene is closer than 0.25 m in position AND
     15 degrees in rotation (both strict), the observation becomes that node (the nearest
     such node by unified distance); the existing node keeps its pose and image. Resolving
     every observation before its transitions are added is exactly "all edges incident to
     the new node are redirected to the existing node";
  3. edges are deduplicated by (source, target, action sequence); a transition whose two
     ends merged into the same node (a self-loop) carries no path information and is
     dropped (counted in ``counters``).

``merge=False`` gives the no-graph / trajectory-level relabel variant: every observation
is its own node, so the graph is a set of disjoint per-episode chains (filters still cut
the chains), and the same samplers draw segments within single trajectories.

Persistence: ``graph.json`` (+ ``images/<scene>/<pose key>.png``) under ``root``; ``episodes``
records every ingested episode uid, so re-ingesting a trajectory file is a no-op and the
graph accumulates across iterations.
"""
from __future__ import annotations

import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from view_agent.envs._common.frame_cache import frame_key

from view_agent.train.graphrl.vgd.geometry import STEP_R, STEP_T, angle_between, rotation_matrix
from view_agent.train.graphrl.vgd.images import FilterCache, FilterConfig, export_observation_image
from view_agent.train.graphrl.vgd.trajectories import Observation, observations

EdgeKey = Tuple[str, str, Tuple[str, ...]]
GRAPH_FILE = "graph.json"


@dataclass
class Node:
    id: str
    scene: str
    pose: List[float]
    image: Optional[str]          # relative to the graph root when copied, else absolute
    src: Dict[str, object] = field(default_factory=dict)   # first observation: episode, turn, tag
    visits: int = 1


@dataclass
class GraphConfig:
    merge: bool = True
    merge_pos_m: float = 0.25
    merge_rot_deg: float = 15.0
    copy_images: bool = True
    image_size: Optional[Tuple[int, int]] = (256, 256)
    filter: FilterConfig = field(default_factory=FilterConfig)
    #: Merge distance in translation steps of the node's scene (Habitat-GS, where the step is
    #: per scene): position threshold = merge_pos_steps x step(scene). None = ``merge_pos_m``.
    #: 0.5 reproduces the paper's 0.25 m at ScanNet's 0.5 m step.
    merge_pos_steps: Optional[float] = None
    #: scene -> translation step (m); scenes not listed use STEP_T. Also the unit of the unified
    #: distance that picks the nearest merge candidate.
    scene_step_t: Dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "GraphConfig":
        d = dict(d or {})
        f = FilterConfig.from_dict(d.pop("filter", None))
        size = d.pop("image_size", (256, 256))
        kw = {k: d[k] for k in ("merge", "merge_pos_m", "merge_rot_deg", "copy_images", "merge_pos_steps") if k in d}
        steps = {str(k): float(v) for k, v in (d.get("scene_step_t") or {}).items()}
        return cls(filter=f, image_size=tuple(size) if size else None, scene_step_t=steps, **kw)

    def to_dict(self) -> dict:
        out = asdict(self)
        out["image_size"] = list(self.image_size) if self.image_size else None
        return out

    def step_t(self, scene: str) -> float:
        return float(self.scene_step_t.get(scene, STEP_T))

    def merge_pos(self, scene: str) -> float:
        if self.merge_pos_steps is not None:
            return float(self.merge_pos_steps) * self.step_t(scene)
        return float(self.merge_pos_m)


class ViewGraph:
    def __init__(self, root: Optional[Path] = None, config: Optional[GraphConfig] = None):
        self.root = Path(root) if root is not None else None
        self.cfg = config or GraphConfig()
        self.nodes: Dict[str, Node] = {}
        self.edges: Dict[EdgeKey, Dict[str, object]] = {}
        self.out: Dict[str, List[EdgeKey]] = defaultdict(list)
        self.episodes: Dict[str, str] = {}
        self.counters: Counter = Counter()
        self.history: List[dict] = []
        self._R: Dict[str, np.ndarray] = {}
        self._grid: Dict[str, Dict[Tuple[int, int, int], List[str]]] = defaultdict(lambda: defaultdict(list))
        self._scene_count: Counter = Counter()
        self._filter = FilterCache(self.cfg.filter)

    # ------------------------------------------------------------------ queries
    def scenes(self) -> List[str]:
        return sorted({n.scene for n in self.nodes.values()})

    def scene_nodes(self) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = defaultdict(list)
        for nid, n in self.nodes.items():
            out[n.scene].append(nid)
        return dict(out)

    def out_edges(self, nid: str) -> List[EdgeKey]:
        return self.out.get(nid, [])

    def image_path(self, nid: str) -> Optional[Path]:
        img = self.nodes[nid].image
        if img is None:
            return None
        p = Path(img)
        if not p.is_absolute() and self.root is not None:
            p = self.root / p
        return p

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_edges(self) -> int:
        return len(self.edges)

    # ------------------------------------------------------------------ merge index
    def _cell(self, scene: str, pose: Sequence[float]) -> Tuple[int, int, int]:
        c = max(self.cfg.merge_pos(scene), 1e-6)
        return (int(math.floor(pose[0] / c)), int(math.floor(pose[1] / c)), int(math.floor(pose[2] / c)))

    def _index(self, nid: str) -> None:
        n = self.nodes[nid]
        self._R[nid] = rotation_matrix(n.pose)
        self._grid[n.scene][self._cell(n.scene, n.pose)].append(nid)

    def find_merge(self, scene: str, pose: Sequence[float]) -> Optional[str]:
        """The nearest node of ``scene`` within (merge position, merge_rot_deg), strictly; the
        merge position is ``merge_pos_m`` or ``merge_pos_steps`` x the scene's step."""
        grid = self._grid.get(scene)
        if not grid:
            return None
        merge_pos = self.cfg.merge_pos(scene)
        step_t = self.cfg.step_t(scene)
        cx, cy, cz = self._cell(scene, pose)
        p = np.asarray(pose[:3], dtype=np.float64)
        Rq = rotation_matrix(pose)
        best, best_d = None, float("inf")
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for nid in grid.get((cx + dx, cy + dy, cz + dz), ()):
                        dp = float(np.linalg.norm(p - np.asarray(self.nodes[nid].pose[:3])))
                        if dp >= merge_pos:
                            continue
                        dr = angle_between(Rq, self._R[nid])
                        if dr >= self.cfg.merge_rot_deg:
                            continue
                        d = math.hypot(dp / step_t, dr / STEP_R)
                        if d < best_d:
                            best, best_d = nid, d
        return best

    # ------------------------------------------------------------------ construction
    def _new_node(self, scene: str, o: Observation, src: Dict[str, object]) -> str:
        k = self._scene_count[scene]
        self._scene_count[scene] += 1
        nid = f"{scene}:{k}"
        image: Optional[str] = o.image
        if self.cfg.copy_images and self.root is not None and o.image:
            # Named by the pose, not by the node counter: the content of images/<scene>/<pose key>.png
            # is fixed by the pose, so a file left by an interrupted run (images written, graph.json
            # not) can never be attached to a different node on the rerun. Written atomically.
            rel = Path("images") / scene / f"{frame_key(o.pose)}.png"
            export_observation_image(o.image, self.root / rel, self.cfg.image_size)
            image = str(rel)
        self.nodes[nid] = Node(nid, scene, [float(x) for x in o.pose], image, src)
        self._index(nid)
        return nid

    def resolve(self, scene: str, o: Observation, src: Dict[str, object]) -> Optional[str]:
        """Node id for an observation (filter -> merge -> new node); None = discarded."""
        self.counters["observations"] += 1
        if not o.image or not Path(o.image).is_file():
            self.counters["obs_missing_image"] += 1
            return None
        if not self._filter(o.image):
            self.counters["obs_filtered"] += 1
            return None
        if self.cfg.merge:
            hit = self.find_merge(scene, o.pose)
            if hit is not None:
                self.nodes[hit].visits += 1
                self.counters["obs_merged"] += 1
                return hit
        self.counters["obs_new_node"] += 1
        return self._new_node(scene, o, src)

    def add_edge(self, s: str, d: str, actions: Tuple[str, ...], meta: Dict[str, object]) -> bool:
        if s == d:
            self.counters["self_loops"] += 1
            return False
        key: EdgeKey = (s, d, tuple(actions))
        e = self.edges.get(key)
        if e is not None:
            e["n"] = int(e.get("n", 1)) + 1
            self.counters["edges_dedup"] += 1
            return False
        self.edges[key] = {"n": 1, **meta}
        self.out[s].append(key)
        self.counters["edges_new"] += 1
        return True

    def add_episode(self, record: dict, base: Optional[Path] = None) -> bool:
        """Ingest one episode record; False if it was ingested before."""
        uid = str(record.get("episode_uid"))
        if uid in self.episodes:
            self.counters["episodes_skipped_seen"] += 1
            return False
        scene = str(record.get("scene_id"))
        tag = str(record.get("tag", ""))
        obs, trans = observations(record, base)
        ids: Dict[int, Optional[str]] = {}
        for o in obs:
            ids[o.turn] = self.resolve(scene, o, {"ep": uid, "t": o.turn, "tag": tag})
        for tr in trans:
            self.counters["transitions"] += 1
            s, d = ids.get(tr.src.turn), ids.get(tr.dst.turn)
            if s is None or d is None:
                self.counters["transitions_dropped_filtered"] += 1
                continue
            self.add_edge(s, d, tr.actions, {"tag": tag, "ep": uid, "t": tr.dst.turn})
        self.episodes[uid] = tag
        self.counters["episodes"] += 1
        return True

    def add_episodes(self, records: Iterable[dict], base: Optional[Path] = None) -> int:
        return sum(int(self.add_episode(r, base)) for r in records)

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict:
        per_scene = Counter(n.scene for n in self.nodes.values())
        n_actions = [len(k[2]) for k in self.edges]
        comp: Counter = Counter(a for k in self.edges for a in k[2])
        tot = max(1, sum(comp.values()))
        return {
            "scenes": len(per_scene),
            "nodes": self.num_nodes,
            "edges": self.num_edges,
            "episodes": len(self.episodes),
            "avg_nodes_per_scene": (self.num_nodes / len(per_scene)) if per_scene else 0.0,
            "avg_actions_per_edge": (sum(n_actions) / len(n_actions)) if n_actions else 0.0,
            "action_share_pct": {a: round(100.0 * c / tot, 2) for a, c in sorted(comp.items())},
            "counters": dict(self.counters),
            "filter": {"checked": self._filter.n_checked, "rejected": self._filter.n_rejected},
        }

    # ------------------------------------------------------------------ persistence
    def to_json(self) -> dict:
        return {
            "version": 1,
            "config": self.cfg.to_dict(),
            "nodes": [asdict(n) for n in self.nodes.values()],
            "edges": [{"src": k[0], "dst": k[1], "actions": list(k[2]), **v} for k, v in self.edges.items()],
            "episodes": self.episodes,
            "counters": dict(self.counters),
            "scene_count": dict(self._scene_count),
            "history": self.history,
        }

    def save(self, root: Optional[Path] = None) -> Path:
        root = Path(root or self.root)
        root.mkdir(parents=True, exist_ok=True)
        path = root / GRAPH_FILE
        tmp = path.with_name(path.name + f".tmp{os.getpid()}")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.to_json(), fh, separators=(",", ":"))
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, root: Path, config: Optional[GraphConfig] = None) -> "ViewGraph":
        """Load ``root/graph.json`` (an empty graph if absent).

        The stored config wins over ``config`` for the merge rule (a graph built with one
        rule must not be extended with another); ``config`` only seeds a new graph.
        """
        root = Path(root)
        path = root / GRAPH_FILE
        if not path.is_file():
            return cls(root, config)
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        stored = GraphConfig.from_dict(data.get("config"))
        if config is not None and config.scene_step_t:
            # Steps of scenes the stored graph has not seen yet come from ``config``; a scene
            # whose step changed would silently change the merge rule, so that is an error.
            for sid, st in config.scene_step_t.items():
                if sid in stored.scene_step_t and abs(stored.scene_step_t[sid] - st) > 1e-9:
                    raise ValueError(f"scene {sid}: stored step {stored.scene_step_t[sid]} != {st}")
                stored.scene_step_t.setdefault(sid, float(st))
        g = cls(root, stored)
        for nd in data.get("nodes", []):
            n = Node(**nd)
            g.nodes[n.id] = n
            g._index(n.id)
        for e in data.get("edges", []):
            key: EdgeKey = (e.pop("src"), e.pop("dst"), tuple(e.pop("actions")))
            g.edges[key] = e
            g.out[key[0]].append(key)
        g.episodes = dict(data.get("episodes", {}))
        g.counters = Counter(data.get("counters", {}))
        g._scene_count = Counter(data.get("scene_count", {}))
        g.history = list(data.get("history", []))
        return g

    def copy_without_images(self) -> "ViewGraph":
        """A structural copy (shares node objects' data) for in-memory variants."""
        g = ViewGraph(self.root, self.cfg)
        g.nodes = dict(self.nodes)
        g.edges = dict(self.edges)
        for k in g.edges:
            g.out[k[0]].append(k)
        for nid in g.nodes:
            g._index(nid)
        return g


__all__ = ["EdgeKey", "GraphConfig", "Node", "ViewGraph"]
