"""Ingest episode records into the persistent view graph; ``--watch`` runs alongside RL.

    # one pass (after an RL stage), then a per-round snapshot + replay-validity report
    python -m view_agent.train.graphrl.vgd.graph_update --graph <exp>/graph \
        --traj <exp>/trajectories/rl_iter0 --snapshot iter0 --validity

    # background process during RL (App. C.5: "a background process runs concurrently with
    # RL training and incrementally merges completed trajectories"); stops when the stop
    # file appears (after one last pass)
    python -m view_agent.train.graphrl.vgd.graph_update --graph <exp>/graph \
        --traj <exp>/trajectories/rl_iter0 --watch --interval 120 --stop-file <exp>/iter_000/rl/DONE

Episodes are identified by ``episode_uid``; re-reading a file never adds an episode twice,
so passes are idempotent and the graph accumulates across rounds. Only one writer at a
time (``flock`` on ``<graph>/.lock``). ``--success-only`` / ``--policy`` restrict which
records are ingested; ``--path-map OLD=NEW`` rewrites image path prefixes (records written
on another host).
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import shutil
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from view_agent.train.graphrl.vgd.graph import GRAPH_FILE, GraphConfig, ViewGraph
from view_agent.train.graphrl.vgd.trajectories import read_records, record_base_dir, trajectory_files

STATE_FILE = "ingest_state.json"


@contextlib.contextmanager
def graph_lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    fh = open(root / ".lock", "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fh, fcntl.LOCK_UN)
        fh.close()


def _map_paths(rec: dict, path_map: Sequence[Tuple[str, str]]) -> dict:
    if not path_map:
        return rec

    def m(p):
        if not isinstance(p, str):
            return p
        for old, new in path_map:
            if p.startswith(old):
                return new + p[len(old):]
        return p

    for k in ("init", "target", "topdown"):
        if isinstance(rec.get(k), dict):
            rec[k]["image"] = m(rec[k].get("image"))
    for t in rec.get("turns") or []:
        t["image"] = m(t.get("image"))
    return rec


def ingest(graph: ViewGraph, traj_dirs: Iterable[Path], state: Dict[str, int], success_only: bool = False,
           policy: Optional[str] = None, path_map: Sequence[Tuple[str, str]] = ()) -> dict:
    added = seen = skipped = 0
    for d in traj_dirs:
        for f in trajectory_files(Path(d)):
            key = str(f.resolve())
            off = int(state.get(key, 0))
            if f.stat().st_size < off:          # file was replaced: start over (uids dedup)
                off = 0
            recs, new_off = read_records(f, off)
            base = record_base_dir(f)
            for rec in recs:
                seen += 1
                if (success_only and not rec.get("success")) or (policy and rec.get("policy") != policy):
                    skipped += 1
                    continue
                added += int(graph.add_episode(_map_paths(rec, path_map), base))
            state[key] = new_off
    return {"records_seen": seen, "episodes_added": added, "records_skipped": skipped}


def load_state(root: Path) -> Dict[str, int]:
    p = root / STATE_FILE
    return json.loads(p.read_text()) if p.is_file() else {}


def save_state(root: Path, state: Dict[str, int]) -> None:
    p = root / STATE_FILE
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(state))
    os.replace(tmp, p)


def update_once(root: Path, traj_dirs: Sequence[Path], config: Optional[GraphConfig] = None, tag: str = "",
                success_only: bool = False, policy: Optional[str] = None, path_map=()) -> dict:
    with graph_lock(root):
        g = ViewGraph.load(root, config)
        state = load_state(root)
        t0 = time.time()
        res = ingest(g, traj_dirs, state, success_only, policy, path_map)
        st = g.stats()
        entry = {"time": time.time(), "tag": tag, "seconds": round(time.time() - t0, 2), **res,
                 **{k: st[k] for k in ("scenes", "nodes", "edges", "episodes", "avg_nodes_per_scene", "avg_actions_per_edge")}}
        if res["episodes_added"] or not (root / GRAPH_FILE).is_file():
            g.history.append(entry)
            g.save()
        save_state(root, state)
    return entry


def snapshot(root: Path, name: str, validity: bool = False, env_class: Optional[str] = None,
             env_config: Optional[dict] = None, paths_per_scene: int = 20) -> dict:
    """Freeze the graph as of the end of a round: ``snapshots/<name>/graph.json`` (images
    are shared with the live graph) + ``stats.json`` (+ ``validity.json``)."""
    with graph_lock(root):
        snap = root / "snapshots" / name
        snap.mkdir(parents=True, exist_ok=True)
        if (root / GRAPH_FILE).is_file():
            shutil.copyfile(root / GRAPH_FILE, snap / GRAPH_FILE)
        # node images are relative to the graph root and append-only: share them
        if not (snap / "images").exists() and (root / "images").is_dir():
            (snap / "images").symlink_to(Path("..") / ".." / "images")
        g = ViewGraph.load(root)
        out = {"name": name, "stats": g.stats()}
        if validity and g.num_edges:
            from view_agent.train.graphrl.vgd.replay import make_replayer, validity_report

            rep = validity_report(g, make_replayer(env_class, env_config, work_dir=snap / "_replay"), paths_per_scene)
            out["validity"] = {"edges": rep["edges"], "paths": rep["paths"]}
            (snap / "validity.json").write_text(json.dumps(out["validity"], indent=1))
        (snap / "stats.json").write_text(json.dumps(out["stats"], indent=1))
    return out


def watch(root: Path, traj_dirs: Sequence[Path], interval: float, stop_file: Optional[Path], **kw) -> None:
    from view_agent.train.graphrl.vgd.ckpt_keeper import stop_requested

    started = time.time()
    while True:
        stop = stop_requested(stop_file, started)     # a leftover stop file of a failed attempt is ignored
        try:
            e = update_once(root, traj_dirs, **kw)
            print(f"[graph_update] {time.strftime('%H:%M:%S')} +{e['episodes_added']} episodes -> "
                  f"{e['nodes']} nodes / {e['edges']} edges over {e['scenes']} scenes", flush=True)
        except Exception as exc:  # noqa: BLE001 -- the daemon keeps going; the final pass is synchronous
            print(f"[graph_update] pass failed: {exc!r}", flush=True)
        if stop:
            return
        deadline = time.time() + interval
        while time.time() < deadline and not stop_requested(stop_file, started):
            time.sleep(1.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True)
    ap.add_argument("--traj", action="append", default=[], help="trajectory dir (repeatable)")
    ap.add_argument("--config", default=None, help="json/yaml graph config (merge rule, filters) for a NEW graph")
    ap.add_argument("--no-merge", action="store_true", help="trajectory-level relabel variant (chains)")
    ap.add_argument("--success-only", action="store_true")
    ap.add_argument("--policy", default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--path-map", action="append", default=[], help="OLD=NEW image path prefix rewrite")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--interval", type=float, default=120.0)
    ap.add_argument("--stop-file", default=None)
    ap.add_argument("--snapshot", default=None, help="after the pass, snapshot as this name (e.g. iter0)")
    ap.add_argument("--validity", action="store_true", help="with --snapshot: replay validity report")
    ap.add_argument("--env-config", default=None, help="json with the training env config (for --validity)")
    args = ap.parse_args()

    root = Path(args.graph)
    cfg_d = {}
    if args.config:
        import yaml

        cfg_d = yaml.safe_load(Path(args.config).read_text()) or {}
    if args.no_merge:
        cfg_d["merge"] = False
    gcfg = GraphConfig.from_dict(cfg_d)
    pm = [tuple(x.split("=", 1)) for x in args.path_map]
    kw = dict(config=gcfg, tag=args.tag, success_only=args.success_only, policy=args.policy, path_map=pm)
    dirs = [Path(t) for t in args.traj]
    if args.watch:
        watch(root, dirs, args.interval, Path(args.stop_file) if args.stop_file else None, **kw)
    else:
        print(json.dumps(update_once(root, dirs, **kw)))
    if args.snapshot:
        env_cfg = json.loads(Path(args.env_config).read_text()) if args.env_config else None
        out = snapshot(root, args.snapshot, args.validity, env_config=env_cfg)
        print(json.dumps({k: v for k, v in out.items() if k != "stats"} | {"nodes": out["stats"]["nodes"],
                                                                          "edges": out["stats"]["edges"]}, indent=1))


if __name__ == "__main__":
    main()
