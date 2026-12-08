"""Replay validity of graph edges and sampled paths (App. C.5, Table 19).

Merging nearby viewpoints can make a path's recorded pose sequence differ from the poses
its actions actually reach. The check executes the recorded actions with the environment's
own deterministic camera model -- the ``view_engine`` of an env instance built from the
training config (ScanNet ``ViewManipulator`` in the default action space, snapping,
pitch clamp: whatever the env does) -- and compares the reached pose with the stored one:

- exact: position error < 1 mm and rotation error < 0.5 deg;
- within threshold: position error <= 0.5 m and rotation error <= 30 deg (inclusive).

Edges are replayed from their stored source pose; paths (3-5 edges, random walks) from
their start node's pose, comparing the endpoint with the stored end-node pose.

    python -m view_agent.train.graphrl.vgd.replay --graph <exp>/graph [--paths-per-scene 20] [--out report.json]
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple  # noqa: F401

import numpy as np

from view_agent.train.graphrl.vgd.geometry import exact_match, pos_dist, rot_dist, within_success
from view_agent.train.graphrl.vgd.graph import ViewGraph
from view_agent.train.graphrl.vgd.sampling import GraphPath, sample_paths


class Replayer:
    """Executes action groups with an env's camera model.

    ``scene_step_t`` (scene -> translation step, m) makes the replay use each scene's own step
    (Habitat-GS); scenes not listed keep the env's configured step. ``tol_steps`` scales the
    within-threshold check with the step (Habitat-GS scores success within one step); None keeps
    the fixed 0.5 m.
    """

    def __init__(self, env, scene_step_t: Optional[Dict[str, float]] = None, tol_steps: Optional[float] = None):
        self.env = env
        self.engine = env.view_engine
        self.keymap = dict(env._keymap)
        self.scene_step_t: Dict[str, float] = dict(scene_step_t or {})
        self.tol_steps = tol_steps
        self._base_step_t = float(getattr(env, "step_translation", 0.5))
        self._cur_step_t: Optional[float] = None

    def bind(self, scene_step_t: Optional[Dict[str, float]], tol_steps: Optional[float] = None) -> "Replayer":
        """Adopt a graph's scene steps (keeps any already set)."""
        for k, v in (scene_step_t or {}).items():
            self.scene_step_t.setdefault(k, float(v))
        if tol_steps is not None:
            self.tol_steps = tol_steps
        return self

    def step_t(self, scene: Optional[str]) -> float:
        return float(self.scene_step_t.get(scene, self._base_step_t)) if scene is not None else self._base_step_t

    def pos_thr(self, scene: Optional[str]) -> float:
        return self.tol_steps * self.step_t(scene) if self.tol_steps is not None else 0.5

    def _use_scene(self, scene: Optional[str]) -> None:
        st = self.step_t(scene)
        if self._cur_step_t is None or abs(st - self._cur_step_t) > 1e-12:
            self.engine.configure_steps(step_translation=st)
            self._cur_step_t = st

    def run(self, start_pose: Sequence[float], groups: Sequence[Sequence[str]], scene: Optional[str] = None) -> List[List[float]]:
        """Pose after each action group, starting from ``start_pose`` (env reset semantics)."""
        self._use_scene(scene)
        self.engine.reset(self.env._c2w_of(np.asarray(start_pose, dtype=np.float64)))
        out: List[List[float]] = []
        for grp in groups:
            for a in grp:
                self.engine.step(self.keymap[a])
            out.append([float(x) for x in self.env._pose6_of(self.engine.get_pose(mode="c2w"))])
        return out

    def end_pose(self, start_pose, groups, scene: Optional[str] = None) -> List[float]:
        return self.run(start_pose, groups, scene)[-1]


def make_replayer(env_class: Optional[str] = None, env_config: Optional[dict] = None, work_dir: Optional[Path] = None) -> Replayer:
    from view_agent.train.graphrl.vgd.conversation import DEFAULT_ENV_CLASS, EnvFactory

    import tempfile

    wd = Path(work_dir or tempfile.mkdtemp(prefix="vgd_replay_"))
    wd.mkdir(parents=True, exist_ok=True)
    dummy = wd / "_dummy.jsonl"
    if not dummy.is_file():
        dummy.write_text(json.dumps({"scene_id": "dummy", "image_detail": {}}) + "\n")
    env = EnvFactory(env_class or DEFAULT_ENV_CLASS, env_config).make(dummy)
    # The env's tolerance rule: Habitat-GS scores success within one translation step.
    tol_steps = 1.0 if getattr(env, "tol_scale_with_step", False) else None
    return Replayer(env, tol_steps=tol_steps)


@dataclass
class Agreement:
    n: int = 0
    exact: int = 0
    within: int = 0
    pos_err_sum: float = 0.0
    rot_err_sum: float = 0.0

    def add(self, reached, stored, pos_thr: float = 0.5) -> Tuple[bool, bool]:
        e, w = exact_match(reached, stored), within_success(reached, stored, pos_thr=pos_thr)
        self.n += 1
        self.exact += int(e)
        self.within += int(w)
        self.pos_err_sum += pos_dist(reached, stored)
        self.rot_err_sum += rot_dist(reached, stored)
        return e, w

    def report(self) -> dict:
        n = max(1, self.n)
        return {"n": self.n, "exact_pct": round(100.0 * self.exact / n, 2), "within_pct": round(100.0 * self.within / n, 2),
                "mean_pos_err_m": round(self.pos_err_sum / n, 4), "mean_rot_err_deg": round(self.rot_err_sum / n, 3)}


def path_exactness(graph: ViewGraph, replayer: Replayer, path: GraphPath) -> Tuple[List[List[float]], List[bool]]:
    """Poses reached after each edge when replaying the whole path from its start node,
    and whether each matches the stored pose of the corresponding node exactly."""
    nodes = path.nodes
    replayer.bind(graph.cfg.scene_step_t)
    reached = replayer.run(graph.nodes[nodes[0]].pose, path.actions, scene=path.scene)
    flags = [exact_match(q, graph.nodes[v].pose) for q, v in zip(reached, nodes[1:])]
    return reached, flags


def edge_validity(graph: ViewGraph, replayer: Replayer) -> dict:
    ag = Agreement()
    replayer.bind(graph.cfg.scene_step_t)
    for (s, d, actions) in graph.edges:
        scene = graph.nodes[s].scene
        q = replayer.end_pose(graph.nodes[s].pose, [actions], scene=scene)
        ag.add(q, graph.nodes[d].pose, pos_thr=replayer.pos_thr(scene))
    return ag.report()


def path_validity(graph: ViewGraph, replayer: Replayer, paths: Sequence[GraphPath]) -> dict:
    ag = Agreement()
    replayer.bind(graph.cfg.scene_step_t)
    for p in paths:
        q = replayer.end_pose(graph.nodes[p.nodes[0]].pose, p.actions, scene=p.scene)
        ag.add(q, graph.nodes[p.nodes[-1]].pose, pos_thr=replayer.pos_thr(p.scene))
    return ag.report()


def sample_check_paths(graph: ViewGraph, per_scene: int = 20, min_len: int = 3, max_len: int = 5,
                       seed: int = 0) -> List[GraphPath]:
    rng = random.Random(seed)
    out: List[GraphPath] = []
    for scene, ids in sorted(graph.scene_nodes().items()):
        out += sample_paths(graph, scene, sorted(ids), per_scene, rng, min_len=min_len, max_len=max_len)
    return out


def validity_report(graph: ViewGraph, replayer: Replayer, per_scene: int = 20, seed: int = 0) -> dict:
    paths = sample_check_paths(graph, per_scene, seed=seed)
    return {"edges": edge_validity(graph, replayer), "paths": path_validity(graph, replayer, paths),
            "graph": {k: v for k, v in graph.stats().items() if k != "action_share_pct"}}


def format_table(reports: Dict[str, dict]) -> str:
    """Table 19 layout, one column per round."""
    cols = list(reports)
    rows = [("Edges: exact pose", "edges", "exact_pct"), ("Edges: within success threshold", "edges", "within_pct"),
            ("Sampled paths", "paths", "n"), ("Paths: exact pose", "paths", "exact_pct"),
            ("Paths: within success threshold", "paths", "within_pct")]
    lines = ["| Check | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for label, sec, key in rows:
        lines.append(f"| {label} | " + " | ".join(str(reports[c][sec][key]) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True, help="graph root (contains graph.json)")
    ap.add_argument("--paths-per-scene", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--env-class", default=None)
    ap.add_argument("--env-config", default=None, help="json file with the training env config")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = json.loads(Path(args.env_config).read_text()) if args.env_config else None
    g = ViewGraph.load(Path(args.graph))
    rep = validity_report(g, make_replayer(args.env_class, cfg), args.paths_per_scene, args.seed)
    print(json.dumps(rep, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
