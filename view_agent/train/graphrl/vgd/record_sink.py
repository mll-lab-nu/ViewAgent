"""Node-independent episode recording: a Ray actor that writes on the driver node.

verl spreads the agent-loop workers (and with them the training environments) round-robin
over every Ray node, while the graph daemon, the graph stage and the SFT data builder read
the experiment directory on the driver node. With node-local experiment directories (the
layout of a multi-node cluster launcher) a record written by an environment on node 1 would never
reach them. So environments do not write files themselves: they send each finished episode
-- the JSON record plus the PNG bytes of the frames it references -- to ONE ``RecordSink``
actor, pinned to the driver node, which writes them there.

- name ``vgd_sink_<hash of the record dir>`` in namespace ``vgd``, detached, ``num_cpus=0``,
  one call at a time (the single writer of every record file);
- created by the controller on its own node before a multi-node RL stage, together with a
  probe from every node (``ensure_sink_and_probe``: each node's write must show up on the
  driver's disk, else the stage does not start); in a single-node run (no ``RAY_ADDRESS``)
  the first environment creates it on the head node (the only node);
- every write failure is raised to the caller and counted in ``<record dir>/_sink/stats.json``
  (records, frames written / already present, errors with the last messages).
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from view_agent.train.graphrl.vgd.trajectories import append_record

NAMESPACE = "vgd"


def sink_name(record_dir: os.PathLike) -> str:
    return "vgd_sink_" + hashlib.sha1(str(Path(record_dir).resolve()).encode()).hexdigest()[:12]


def stats_path(record_dir: os.PathLike) -> Path:
    return Path(record_dir) / "_sink" / "stats.json"


class RecordSink:
    """Writes episode records and frames under its roots (record dir, frames dir)."""

    def __init__(self, record_dir: str, frames_dir: Optional[str] = None):
        self.root = Path(record_dir).resolve()
        self.roots = [self.root] + ([Path(frames_dir).resolve()] if frames_dir else [])
        self.stats: Dict[str, Any] = {"host": socket.gethostname(), "pid": os.getpid(), "started": time.time(),
                                      "records": 0, "frames_written": 0, "frames_present": 0, "probes": 0,
                                      "errors": 0, "last_errors": []}
        self._dump()

    # ------------------------------------------------------------------ helpers
    def _inside(self, path: os.PathLike) -> Path:
        p = Path(path)
        p = (self.root / p) if not p.is_absolute() else p
        p = p.resolve()
        if not any(p == r or r in p.parents for r in self.roots):
            raise ValueError(f"refusing to write {p}: outside {[str(r) for r in self.roots]}")
        return p

    def _dump(self) -> None:
        sp = stats_path(self.root)
        sp.parent.mkdir(parents=True, exist_ok=True)
        tmp = sp.with_name(sp.name + f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(self.stats, indent=1))
        os.replace(tmp, sp)

    def _fail(self, exc: BaseException) -> None:
        self.stats["errors"] += 1
        self.stats["last_errors"] = (self.stats["last_errors"] + [repr(exc)[:300]])[-5:]
        try:
            self._dump()
        except Exception:  # noqa: BLE001 -- the original error is the one to report
            pass

    @staticmethod
    def _write_atomic(p: Path, data: bytes) -> None:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + f".tmp{os.getpid()}_{uuid.uuid4().hex[:6]}")
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, p)

    # ------------------------------------------------------------------ API
    def put(self, rel_jsonl: str, record: dict, frames: Sequence[Tuple[str, bytes]] = ()) -> Dict[str, int]:
        """Write ``frames`` (path, PNG bytes; a pose-keyed file that exists is kept) and append
        ``record`` to ``<record dir>/<rel_jsonl>``. Raises on any failure (counted)."""
        try:
            for path, data in frames:
                p = self._inside(path)
                if p.is_file():
                    self.stats["frames_present"] += 1
                    continue
                self._write_atomic(p, data)
                self.stats["frames_written"] += 1
            append_record(self._inside(rel_jsonl), record)
            self.stats["records"] += 1
        except Exception as exc:
            self._fail(exc)
            raise
        self._dump()                     # a few hundred bytes per episode: always current on disk
        return {"records": int(self.stats["records"])}

    def probe(self, token: str, node: Dict[str, Any], png: bytes = b"") -> str:
        """Write a probe file for ``token`` (from the node described by ``node``); returns its path."""
        try:
            p = self._inside(Path("_sink") / "probes" / f"{token}.json")
            self._write_atomic(p, json.dumps({**node, "sink_host": socket.gethostname(), "png_bytes": len(png),
                                              "time": time.time()}).encode())
            self.stats["probes"] += 1
            self._dump()
            return str(p)
        except Exception as exc:
            self._fail(exc)
            raise

    def get_stats(self) -> Dict[str, Any]:
        self._dump()
        return dict(self.stats)


# ============================================================================ Ray helpers
def _remote_cls():
    import ray

    return ray.remote(RecordSink)


def get_sink(record_dir: os.PathLike, frames_dir: Optional[os.PathLike] = None, node_id: Optional[str] = None,
             create: bool = True):
    """The sink actor of ``record_dir`` (inside a Ray worker or driver). Created if missing:
    on ``node_id`` (hard affinity) when given, else on the head node."""
    import ray

    name = sink_name(record_dir)
    try:
        return ray.get_actor(name, namespace=NAMESPACE)
    except ValueError:
        if not create:
            raise
    opts: Dict[str, Any] = dict(name=name, namespace=NAMESPACE, lifetime="detached", get_if_exists=True,
                                num_cpus=0, max_concurrency=1, max_restarts=3, max_task_retries=0)
    if node_id:
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        opts["scheduling_strategy"] = NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)
    else:
        opts["resources"] = {"node:__internal_head__": 0.001}
    return _remote_cls().options(**opts).remote(str(record_dir), str(frames_dir) if frames_dir else None)


def _probe_png() -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


def ensure_sink_and_probe(record_dir: os.PathLike, frames_dir: Optional[os.PathLike] = None,
                          expect_nodes: int = 1, timeout: float = 300.0,
                          runtime_env: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Driver side, before a multi-node RL stage: create the sink on THIS node and check that
    a probe written from every alive node reaches this node's disk. Raises otherwise."""
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    own = not ray.is_initialized()
    if own:
        ray.init(address=os.environ.get("RAY_ADDRESS", "auto"), namespace=NAMESPACE, logging_level="WARNING",
                 log_to_driver=False, runtime_env=runtime_env)
    try:
        here = ray.get_runtime_context().get_node_id()
        sink = get_sink(record_dir, frames_dir, node_id=here)
        stats = ray.get(sink.get_stats.remote(), timeout=timeout)
        alive = [n for n in ray.nodes() if n.get("Alive")]
        if len(alive) < expect_nodes:
            raise RuntimeError(f"record sink probe: {len(alive)} alive Ray nodes < {expect_nodes} expected")
        name = sink_name(record_dir)

        @ray.remote(num_cpus=0, max_retries=0)
        def _probe(token: str) -> str:
            import socket as _s

            import ray as _r

            s = _r.get_actor(name, namespace=NAMESPACE)
            return _r.get(s.probe.remote(token, {"node_id": _r.get_runtime_context().get_node_id(),
                                                 "host": _s.gethostname(), "pid": os.getpid()}, _probe_png()))

        run = uuid.uuid4().hex[:8]
        refs = {n["NodeID"]: _probe.options(scheduling_strategy=NodeAffinitySchedulingStrategy(n["NodeID"], soft=False))
                .remote(f"{run}_{n['NodeID'][:12]}") for n in alive}
        paths = dict(zip(refs, ray.get(list(refs.values()), timeout=timeout)))
        missing = {nid[:12]: p for nid, p in paths.items() if not Path(p).is_file()}
        if missing:
            raise RuntimeError(f"record sink probe: writes from nodes {sorted(missing)} are not visible on the driver "
                               f"({socket.gethostname()}): {missing}")
        return {"sink": name, "sink_host": stats.get("host"), "nodes": len(alive), "probes": sorted(paths.values())}
    finally:
        if own:
            ray.shutdown()


def read_stats(record_dir: os.PathLike) -> Optional[Dict[str, Any]]:
    p = stats_path(record_dir)
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


__all__ = ["NAMESPACE", "RecordSink", "ensure_sink_and_probe", "get_sink", "read_stats", "sink_name", "stats_path"]
