"""The iterative driver of Algorithm 1: K x (RL -> graph -> SFT data -> SFT) -> final RL.

    python -m view_agent.train.graphrl.vgd.controller --config view_agent/train/graphrl/vgd/configs/scannet_main_method.yaml \
        [key.path=value ...] [--dry-run]

Per round k (``schedule.iterations``; 3 in the paper):
  1. ``iter_k/rl``      PPO, 60 steps (Table 17) from the current model; the training envs are
                        ``RecordingScanNetIVP`` writing episodes to ``trajectories/rl_iterk``
                        and a background ``graph_update --watch`` merges them into the
                        persistent graph while RL runs (graph variants); the random-graph
                        variant runs ``random_collect`` alongside instead;
  2. graph              final synchronous merge + ``graph/snapshots/iterk`` (stats + replay
                        validity, Table 19/20);
  3. ``iter_k/sft_data`` task reformulation for the variant (``sft_build``);
  4. ``iter_k/sft``     LLaMA-Factory SFT from the round's RL model, 3 epochs, best by eval
                        loss on the 20% split (Table 18); the next round's RL starts from it.
Then ``final_rl``: PPO without distillation, validation on the fixed 100-pair dev subset every
``test_freq`` steps; the best step by dev-subset success rate is kept by ``ckpt_keeper``.

Variant ``ground_truth`` (the SFT -> RL baseline, ``configs/scannet_ground_truth_sft_rl.yaml``): one round without
RL -- ``iter_000/rl/DONE.json`` records ``"skipped"`` and names the start model, no graph -- whose SFT data are
ground-truth demonstrations of the training pairs (``ground_truth_demos``), then ``final_rl`` as above.

Every stage writes ``DONE.json`` with its outputs; rerunning the same command resumes after
the last finished stage (an interrupted RL stage resumes from its latest verl checkpoint).

Storage contract (nnodes > 1; the layout of a multi-node launcher with node-local experiment dirs):
  - the controller runs on the driver node (node 0, the Ray head, ``RAY_ADDRESS`` exported);
    the experiment directory may be node-local (same absolute path on every host) or shared;
  - episode records and frames never touch a worker node's disk: environments on any node
    send them to the ``RecordSink`` actor pinned to the driver node (``record_sink``); before
    each recording RL stage every node must deliver a probe that shows up on the driver's
    disk, and the graph stage fails if a round has < ``distill.min_record_fraction`` (0.95)
    of its ``steps x batch x n`` episodes;
  - driver files a multi-node stage reads on every node -- the env yamls and the start model
    before RL, the SFT dataset and start model before SFT -- are replicated with
    ``cluster.sync_cmd`` (``{paths}``), by default D's ``python $MN_HELPER sync``; without
    either the stage refuses to run unless ``cluster.shared_storage: true`` is declared;
  - outputs the controller reads are written by global rank 0 on the driver node: verl's HF
    weights (actor rank 0, as D's checkpoint mirror assumes) and LLaMA-Factory checkpoints
    (``launch_sft`` puts rank 0 on the driver node, via D's ``exec`` when available).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
RL_SH = HERE / "launch" / "rl.sh"
GRAPH_VARIANTS = ("graph", "traj_relabel", "random_graph", "success_only")
GRAPH_DIRS = {"traj_relabel": "graph_chain", "success_only": "graph_success"}   # others: "graph"


# ============================================================================ config
_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _resolve_env(x):
    if isinstance(x, dict):
        return {k: _resolve_env(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_resolve_env(v) for v in x]
    if isinstance(x, str) and "${" in x:
        whole = _ENV_RE.fullmatch(x)
        val = _ENV_RE.sub(lambda m: os.environ.get(m.group(1), m.group(2) if m.group(2) is not None else ""), x)
        if whole:   # a whole-value reference keeps yaml typing (numbers, booleans, null)
            try:
                return yaml.safe_load(val) if val != "" else None
            except yaml.YAMLError:
                return val
        return val
    return x


def seeded_subset(n: int, k: int, seed: int = 0) -> List[int]:
    """First ``k`` of ``random.Random(seed).shuffle(range(n))``, sorted."""
    order = list(range(n))
    random.Random(seed).shuffle(order)
    return sorted(order[:k])


def dev_subset_from_file(path: Path, dev_jsonl: str) -> List[int]:
    """Rows of ``dev_jsonl`` whose sample_id is listed in the subset file (all must exist)."""
    ids = list(json.loads(Path(path).read_text())["sample_ids"])
    index: Dict[str, int] = {}
    with open(dev_jsonl, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if line.strip():
                index[str(json.loads(line).get("sample_id"))] = i
    missing = [x for x in ids if x not in index]
    if missing:
        raise ValueError(f"{len(missing)} dev-subset sample_ids of {path} are not in {dev_jsonl} (e.g. {missing[:3]}); "
                         "set data.dev_subset_file: null to draw a seeded subset of this dev file instead")
    return sorted(index[x] for x in ids)


def agent_workers(rows: int, most: int = 8) -> int:
    """verl's agent loop splits a rollout batch into equal chunks, one per worker (8 by
    default): the largest worker count <= ``most`` that divides ``rows``."""
    return max(w for w in range(1, most + 1) if rows % w == 0)


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: Path, overrides: Sequence[str] = ()) -> Dict[str, Any]:
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    parent = raw.pop("inherit", None)
    cfg = deep_merge(load_config(path.parent / parent) if parent else {}, raw)
    for ov in overrides:
        key, _, val = ov.partition("=")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def finalize_config(cfg: Dict[str, Any], dry_run: bool = False) -> Dict[str, Any]:
    """Resolve the config; ``dry_run`` (controller --dry-run) accepts env yamls that do not exist yet."""
    cfg = _resolve_env(cfg)
    exp = cfg.setdefault("experiment", {})
    if not exp.get("dir"):
        exp["dir"] = str(Path(exp.get("root") or "exps/vgd") / exp["name"])
    exp["dir"] = str(Path(exp["dir"]).resolve())
    data = cfg["data"]
    for k in ("train_jsonl", "dev_jsonl", "client_url_file", "dataset_root"):
        if data.get(k):
            data[k] = str(Path(data[k]).resolve())
    env = cfg.get("env") or {}
    for k in ("train_yaml", "val_yaml"):          # prebuilt env yamls (downstream tasks, view_agent/train/downstream)
        if env.get(k):
            env[k] = str(Path(env[k]).resolve())
            if not Path(env[k]).is_file() and not dry_run:
                raise ValueError(f"env.{k}: no such file {env[k]}")
    if env.get("train_yaml") and int((cfg.get("schedule") or {}).get("iterations", 3)) != 0:
        raise ValueError("env.train_yaml replaces the RL environments of the final RL only: use schedule.iterations: 0 "
                         "(the rounds record IVP episodes for the graph)")
    if cfg.get("distill", {}).get("record_rl") is None:
        cfg["distill"]["record_rl"] = cfg.get("variant") in ("graph", "traj_relabel", "success_only")
    sched = cfg.get("schedule") or {}
    if cfg.get("variant") == "ground_truth" and (int(sched.get("iterations", 3)) != 1 or sched.get("reuse_iteration0_from")):
        raise ValueError("variant ground_truth has exactly one round (SFT on ground-truth demonstrations from the start "
                         "model, no RL, nothing reused): schedule.iterations: 1, no schedule.reuse_iteration0_from")
    if sched.get("reuse_iteration0_from") and int(sched.get("iterations", 3)) != 1:
        raise ValueError(
            "schedule.reuse_iteration0_from shares ONE round (the source's iteration-0 RL model and graph snapshot); "
            f"with iterations={sched.get('iterations')} the later rounds would accumulate onto a graph without it. "
            "Use iterations: 1 (the sup_* ablations).")
    if sched.get("final_rl", True):
        fr = deep_merge(cfg.get("rl") or {}, cfg.get("final_rl") or {})
        if fr.get("save_best", True) and int(fr.get("test_freq", 20)) % int(fr.get("save_freq", 20)) != 0:
            raise ValueError(f"final_rl.test_freq ({fr.get('test_freq')}) must be a multiple of save_freq "
                             f"({fr.get('save_freq')}): the best-step selection needs the weights of every validated step")
        if fr.get("plateau_patience_steps") and not fr.get("save_best", True):
            raise ValueError("final_rl.plateau_patience_steps needs final_rl.save_best: the ckpt_keeper applies the rule")
    return cfg


# ============================================================================ helpers
def log(exp: Path, msg: str) -> None:
    line = f"[vgd {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    exp.mkdir(parents=True, exist_ok=True)
    with open(exp / "pipeline.log", "a") as fh:
        fh.write(line + "\n")


def done_file(stage: Path) -> Path:
    return stage / "DONE.json"


def read_done(stage: Path) -> Optional[dict]:
    f = done_file(stage)
    return json.loads(f.read_text()) if f.is_file() else None


def write_done(stage: Path, info: dict) -> dict:
    stage.mkdir(parents=True, exist_ok=True)
    info = {**info, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    done_file(stage).write_text(json.dumps(info, indent=1))
    return info


def count_rows(jsonl: str) -> int:
    with open(jsonl, encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def check_output_head(model_dir: Path) -> None:
    """Refuse a start model whose config ties the output head to the input embeddings although its checkpoint
    stores a separate ``lm_head``. transformers resolves an unset top-level ``tie_word_embeddings`` of some
    multimodal configs to True (InternVL3-hf: its text config is untied and the checkpoint has its own head);
    verl's HF export then drops the trained ``lm_head`` as a tied alias, and every later stage loads a model whose
    output head is the input embedding matrix. Set ``"tie_word_embeddings": false`` at the top level of its
    config.json (what the checkpoint holds). No-op for a directory without config.json."""
    model_dir = Path(model_dir)
    if not (model_dir / "config.json").is_file():
        return
    from transformers import AutoConfig

    if not getattr(AutoConfig.from_pretrained(str(model_dir)), "tie_word_embeddings", False):
        return
    idx = model_dir / "model.safetensors.index.json"
    if idx.is_file():
        keys = set(json.loads(idx.read_text())["weight_map"])
    else:
        from safetensors import safe_open

        keys = set()
        for f in model_dir.glob("*.safetensors"):
            with safe_open(str(f), "pt") as fh:
                keys.update(fh.keys())
    if any(k == "lm_head.weight" or k.endswith(".lm_head.weight") for k in keys):
        raise ValueError(f"{model_dir}: config.json ties the output head to the input embeddings (tie_word_embeddings "
                         "resolves to true) but the checkpoint stores a separate lm_head; the RL stages' HF export "
                         "would drop it. Add \"tie_word_embeddings\": false at the top level of config.json.")


def latest_hf(ckpt_dir: Path) -> Optional[Path]:
    best = None
    for d in ckpt_dir.glob("global_step_*"):
        hf = d / "actor" / "huggingface"
        if (hf / "config.json").is_file():
            n = int(d.name.split("_")[-1])
            if best is None or n > best[0]:
                best = (n, hf)
    return best[1] if best else None


# ============================================================================ pipeline
class Pipeline:
    def __init__(self, cfg: Dict[str, Any], dry_run: bool = False):
        self.cfg = cfg
        self.exp = Path(cfg["experiment"]["dir"])
        self.dry = dry_run
        self.variant = cfg.get("variant", "graph")
        self.K = int(cfg["schedule"].get("iterations", 3))
        self.py = sys.executable

    # ------------------------------------------------------------------ files
    def write_configs(self) -> None:
        cdir = self.exp / "configs"
        cdir.mkdir(parents=True, exist_ok=True)
        (self.exp / "config.yaml").write_text(yaml.safe_dump(self.cfg, sort_keys=False))
        (cdir / "env_config.json").write_text(json.dumps(self.env_config(), indent=1))
        self.val_yaml()

    def env_config(self, record: Optional[dict] = None, jsonl: Optional[str] = None) -> dict:
        from view_agent.train.graphrl.vgd.conversation import env_config_from

        return env_config_from(self.cfg, record, jsonl)

    def _spec(self, name: str, data_source: str, seeds: List[int], cfg: dict) -> dict:
        from view_agent.train.graphrl.vgd.conversation import effective_env_config

        return {"envs": [{
            "name": name, "n_envs": len(seeds), "data_source": data_source, "seed_list": seeds,
            # the runner's turn budget = the env's (10 turns including the answer)
            "max_turns": int(effective_env_config(cfg).get("max_turns", 10)),
            "response_length_per_turn": int(self.cfg["env"].get("response_length_per_turn", 800)),
            "config": cfg,
        }]}

    def dev_indices(self) -> List[int]:
        """Row indices of the fixed IVP dev subset (App. C.7). ``data.dev_subset_file`` (default
        ``configs/scannet_dev100.json``, relative to this package) lists the sample_ids, mapped to
        rows of ``data.dev_jsonl``; without it: a seeded shuffle of the rows, the first
        ``data.dev_subset``, sorted."""
        d = self.cfg["data"]
        if d.get("dev_subset_file"):
            f = Path(d["dev_subset_file"])
            return dev_subset_from_file(f if f.is_absolute() else HERE / f, d["dev_jsonl"])
        n = count_rows(d["dev_jsonl"])
        return seeded_subset(n, min(int(d.get("dev_subset", 100)), n), int(d.get("dev_subset_seed", 0)))

    def val_yaml(self) -> Path:
        """The dev-subset validation env yaml, rewritten from the current config on every call
        (an edited env config must reach the restarted stage); the subset itself is drawn
        once per dev jsonl and kept in ``dev_subset_indices.json``. ``env.val_yaml`` (a prebuilt yaml, e.g. a
        downstream task's held-out slice) replaces it as given."""
        if (self.cfg.get("env") or {}).get("val_yaml"):
            return Path(self.cfg["env"]["val_yaml"])
        cdir = self.exp / "configs"
        cdir.mkdir(parents=True, exist_ok=True)
        p, idx_file = cdir / "val_dev100.yaml", cdir / "dev_subset_indices.json"
        dev = str(self.cfg["data"]["dev_jsonl"])
        saved = json.loads(idx_file.read_text()) if idx_file.is_file() else None
        if isinstance(saved, dict) and saved.get("dev_jsonl") == dev:
            idx = [int(i) for i in saved["indices"]]
        elif self.dry and not Path(dev).is_file():      # a dry run before the corpus exists: no seeds
            log(self.exp, f"  dry-run: {dev} does not exist, the dev subset is left empty")
            idx = []
        else:
            idx = self.dev_indices()
            idx_file.write_text(json.dumps({"dev_jsonl": dev, "seed": int(self.cfg["data"].get("dev_subset_seed", 0)),
                                            "indices": idx}))
        spec = self._spec(self.cfg["env"]["registry_name"], "scannet_ivp_dev", idx, self.env_config(jsonl=dev))
        p.write_text(yaml.safe_dump(spec, sort_keys=False, width=200, default_flow_style=None))
        return p

    def train_yaml(self, tag: str, record: bool) -> Path:
        if (self.cfg.get("env") or {}).get("train_yaml"):      # a prebuilt yaml (downstream tasks): as given
            if record:
                raise ValueError("env.train_yaml cannot record episodes (the rounds need the recording IVP env)")
            return Path(self.cfg["env"]["train_yaml"])
        p = self.exp / "configs" / f"train_{tag}.yaml"
        if self.dry and not Path(self.cfg["data"]["train_jsonl"]).is_file():   # a dry run before the corpus exists
            log(self.exp, f"  dry-run: {self.cfg['data']['train_jsonl']} does not exist, the train seeds are left empty")
            n = 0
        else:
            n = count_rows(self.cfg["data"]["train_jsonl"])
        rec = {"dir": str(self.exp / "trajectories"), "tag": f"rl_{tag}", "policy": "rl"} if record else None
        name = self.cfg["env"]["record_registry_name"] if record else self.cfg["env"]["registry_name"]
        spec = self._spec(name, "scannet_ivp_train", list(range(n)), self.env_config(record=rec))
        p.write_text(yaml.safe_dump(spec, sort_keys=False, width=200, default_flow_style=None))
        return p

    def wandb_project(self) -> Optional[str]:
        """W&B project of the stages: $VGD_WANDB_PROJECT (a cluster launcher may export it), else
        ``logging.project``; None = unset (rl.sh's PROJECT falls back to "vgd")."""
        return os.environ.get("VGD_WANDB_PROJECT") or (self.cfg.get("logging") or {}).get("project") or None

    def run_name(self, stage: Path) -> str:
        """Logger run name of a stage: ``logging.run_prefix``-<stage path> (e.g. ``<prefix>-iter_000-rl``) when the
        config sets one, else <experiment>_<parent>_<stage>."""
        prefix = (self.cfg.get("logging") or {}).get("run_prefix")
        if prefix:
            return f"{prefix}-" + "-".join(stage.relative_to(self.exp).parts)
        return f"{self.cfg['experiment']['name']}_{stage.parent.name}_{stage.name}"

    def graph_root(self, k: int) -> Path:
        name = GRAPH_DIRS.get(self.variant, "graph")
        if not self.cfg["distill"].get("accumulate", True):
            name += f"_iter{k}"
        return self.exp / name

    def graph_traj_dirs(self, k: int) -> List[Path]:
        """Episodes the round-k graph is built from (re-listing earlier rounds is a no-op:
        the persistent graph skips episode uids it has ingested)."""
        kind = "random" if self.variant == "random_graph" else "rl"
        rounds = range(k + 1) if self.cfg["distill"].get("accumulate", True) else [k]
        return [self.exp / "trajectories" / f"{kind}_iter{i}" for i in rounds]

    # ------------------------------------------------------------------ multi-node storage contract
    def multi_node(self) -> bool:
        return int(self.cfg["cluster"].get("nnodes", 1)) > 1

    def sync(self, paths: Sequence[Path], why: str) -> None:
        """Replicate driver-node files that a multi-node stage reads on EVERY node to the same
        path there (node-local experiment dirs of a multi-node launcher). ``cluster.sync_cmd``
        (``{paths}`` = the quoted paths), else ``python $MN_HELPER sync`` (``MN_HELPER`` exported by
        that launcher); a no-op on one node or with ``cluster.shared_storage: true``."""
        cl = self.cfg["cluster"]
        if not self.multi_node() or cl.get("shared_storage"):
            return
        paths = [Path(p) for p in paths if p and Path(p).exists()]
        if not paths:
            return
        tmpl = cl.get("sync_cmd")
        if not tmpl and os.environ.get("MN_HELPER"):
            tmpl = f"{shlex.quote(sys.executable)} {shlex.quote(os.environ['MN_HELPER'])} sync {{paths}}"
        if not tmpl:
            raise RuntimeError("2+ nodes without shared storage: set cluster.sync_cmd (or run under a launcher that "
                               "exports MN_HELPER), or declare cluster.shared_storage: true")
        cmd = tmpl.format(paths=" ".join(shlex.quote(str(p)) for p in paths))
        log(self.exp, f"sync for {why}: {cmd}")
        if self.dry:
            return
        if subprocess.run(cmd, shell=True).returncode != 0:
            raise RuntimeError(f"sync failed ({why}): {cmd}")

    def ensure_record_sink(self) -> None:
        """Multi-node: create the episode sink on this (driver) node and probe it from every node."""
        if not self.multi_node() or self.dry:
            return
        from view_agent.train.graphrl.vgd.record_sink import ensure_sink_and_probe

        traj = self.exp / "trajectories"
        info = ensure_sink_and_probe(traj, traj / "frames", expect_nodes=int(self.cfg["cluster"]["nnodes"]),
                                     runtime_env={"env_vars": {"PYTHONPATH": f"{REPO}:{REPO / 'VAGEN'}:" +
                                                               os.environ.get("PYTHONPATH", "")}})
        log(self.exp, f"record sink {info['sink']} on {info['sink_host']}: probes from {info['nodes']} node(s) visible")

    def expected_episodes(self, k: int) -> int:
        """Episodes round k must deliver: the RL stage's steps x batch x n, or the collector's budget."""
        if self.variant == "random_graph":
            return int((self.cfg["distill"].get("random_collect") or {}).get("episodes_per_iter", 7680))
        rl = self.cfg["rl"]
        n = int(rl.get("n") or (4 if rl.get("algo") == "grpo" else 1))
        return int(rl["steps"]) * int(rl.get("train_batch", 128)) * n

    def check_round_episodes(self, k: int) -> Dict[str, Any]:
        """Hard check that the round's episodes reached the driver (>= distill.min_record_fraction)."""
        from view_agent.train.graphrl.vgd.record_sink import read_stats
        from view_agent.train.graphrl.vgd.trajectories import read_records, trajectory_files

        kind = "random" if self.variant == "random_graph" else "rl"
        d = self.exp / "trajectories" / f"{kind}_iter{k}"
        got = len({r["episode_uid"] for f in trajectory_files(d) for r in read_records(f)[0]})   # a retried put may repeat a line
        want = self.expected_episodes(k)
        frac = float(self.cfg["distill"].get("min_record_fraction", 0.95))
        sink = read_stats(self.exp / "trajectories")
        info = {"episodes": got, "expected": want, "min_fraction": frac,
                "sink": {k2: sink.get(k2) for k2 in ("records", "errors", "last_errors", "host")} if sink else None}
        log(self.exp, f"iter {k}: {got} / {want} expected episodes recorded in {d.name}"
                      + (f" (sink: {info['sink']['records']} records, {info['sink']['errors']} errors)" if sink else ""))
        if got < frac * want:
            raise RuntimeError(f"iter {k}: only {got} of {want} episodes reached {d} (< {frac:.0%}); records are lost "
                               f"-- see the [vgd-record] errors in the RL log and {self.exp / 'trajectories' / '_sink'}")
        return info

    # ------------------------------------------------------------------ stages
    def stage_rl(self, stage: Path, model: str, rl: dict, train: Path, save_best: bool,
                 side: Sequence[List[str]] = (), stop_file: Optional[Path] = None) -> str:
        info = read_done(stage)
        if info:
            log(self.exp, f"{stage.name}: done before -> {info['model']}")
            return info["model"]
        cl = self.cfg["cluster"]
        env = dict(os.environ)
        env.update({
            "MODEL": str(model), "OUT": str(stage), "TRAIN": str(train), "VAL": str(self.val_yaml()),
            "STEPS": str(rl["steps"]), "ALGO": str(rl.get("algo", "ppo")),
            "NNODES": str(cl["nnodes"]), "GPUS_PER_NODE": str(cl["gpus_per_node"]),
            "BATCH": str(rl.get("train_batch", 128)), "MINI": str(rl.get("mini_batch", 128)),
            "MICRO": str(rl.get("micro_batch_per_gpu", 2)),
            "ACTOR_LR": str(rl.get("actor_lr", 1e-6)), "CRITIC_LR": str(rl.get("critic_lr", 1e-5)),
            "MAX_PROMPT": str(rl.get("max_prompt_length", 4000)), "MAX_RESPONSE": str(rl.get("max_response_length", 10000)),
            "SAVE_FREQ": str(rl.get("save_freq", 20)), "TEST_FREQ": str(rl.get("test_freq", 20)),
            # best-step selection is ckpt_keeper's (VAGEN's best_actor is pruned by verl's retention)
            "VAL_BEFORE": str(bool(rl.get("val_before_train", True))), "SAVE_BEST": "False",
            "GPU_UTIL": str(rl.get("gpu_memory_utilization", 0.6)), "BATCHED_TOKENS": str(rl.get("max_num_batched_tokens", 32768)),
            "PROJECT": self.wandb_project() or "vgd", "NAME": self.run_name(stage),
            "VAGEN_PY": str(cl.get("vagen_python") or "python3"),
        })
        if rl.get("n"):
            env["N"] = str(rl["n"])
        env["AGENT_WORKERS"] = str(agent_workers(int(rl.get("train_batch", 128)) * int(rl.get("n") or (4 if rl.get("algo") == "grpo" else 1))))
        if rl.get("filter_top_p") is not None:
            env["FILTER_TOP_P"] = str(rl["filter_top_p"])
        cmd = ["bash", str(RL_SH)] + [str(x) for x in (rl.get("extra") or [])]
        log(self.exp, f"{stage.relative_to(self.exp)}: RL {rl.get('algo', 'ppo')} {rl['steps']} steps from {model}")
        if self.dry:
            log(self.exp, "  dry-run: " + " ".join(cmd))
            return str(stage / "verl_checkpoints" / f"global_step_{rl['steps']}" / "actor" / "huggingface")
        stage.mkdir(parents=True, exist_ok=True)
        metric = str(rl.get("select_metric", "success"))
        if save_best:
            stop_file = stop_file or stage / "RL_FINISHED"
            side = list(side) + [self.keeper_cmd(stage, model, rl, stop_file)]
        if stop_file is not None and stop_file.exists():
            stop_file.unlink()           # a previous (failed) attempt's: the watchers would stop at once
        early = stage / "EARLY_STOP.json"
        if early.exists():
            early.unlink()               # a previous attempt's request: the keeper re-decides from its state
        if "vgd_record" in Path(train).read_text():
            self.ensure_record_sink()
        # the start model (an SFT output on the driver) and the env yamls are read on every node
        self.sync([self.exp / "configs", Path(model) if str(model).startswith(str(self.exp)) else None],
                  f"{stage.name} inputs")
        procs = [subprocess.Popen(c, stdout=open(stage / f"side_{i}.log", "a"), stderr=subprocess.STDOUT,
                                  env=dict(os.environ, PYTHONPATH=f"{REPO}:{REPO / 'VAGEN'}:" + os.environ.get("PYTHONPATH", "")))
                 for i, c in enumerate(side)]
        try:
            code = subprocess.run(cmd, env=env).returncode
        finally:
            if stop_file is not None:
                stop_file.parent.mkdir(parents=True, exist_ok=True)
                stop_file.touch()
        for p in procs:
            try:
                p.wait(timeout=3600)
            except subprocess.TimeoutExpired:
                p.kill()
        if code != 0:
            raise RuntimeError(f"RL stage {stage} failed ({code}); see {stage}/run.log")
        ck = stage / "verl_checkpoints"
        best = None
        if save_best:
            from view_agent.train.graphrl.vgd.ckpt_keeper import Keeper

            best = Keeper(stage, str(model), metric).poll()      # final pass (the side keeper did one too)
        hf = Path(best["model"]) if best and best.get("model") else latest_hf(ck)
        if hf is None:
            raise RuntimeError(f"no HF weights under {ck}")
        if best:
            log(self.exp, f"{stage.name}: best dev-subset step {best['step']} ({metric}: success {best['success']:.3f}, "
                          f"reward {best['reward']:.3f}, n={best['n']}) -> {hf}")
        stopped = json.loads(early.read_text()) if early.is_file() else None
        if stopped:
            log(self.exp, f"{stage.name}: early stop after step {stopped.get('stop_after_step')} (dev {stopped.get('metric')} "
                          f"best {stopped.get('best_value')} at step {stopped.get('best_step')}, patience "
                          f"{stopped.get('patience_steps')} steps)")
        return write_done(stage, {"model": str(hf), "best": best, "steps": rl["steps"], "algo": rl.get("algo", "ppo"),
                                  "early_stop": stopped})["model"]

    def keeper_cmd(self, stage: Path, model: str, rl: dict, stop_file: Path) -> List[str]:
        """The ckpt_keeper side process of a best-step RL stage (the final RL): best dev-subset step,
        and with ``plateau_patience_steps`` the plateau early stop (``<stage>/EARLY_STOP.json``)."""
        cmd = [self.py, "-m", "view_agent.train.graphrl.vgd.ckpt_keeper", "--stage", str(stage), "--input-model", str(model),
               "--metric", str(rl.get("select_metric", "success")), "--watch", "--stop-file", str(stop_file)]
        if rl.get("plateau_patience_steps"):
            cmd += ["--plateau-patience-steps", str(int(rl["plateau_patience_steps"]))]
        return cmd

    def graph_cfg_dict(self) -> dict:
        """The graph config of this experiment: ``distill.graph`` + the variant's merge switch +
        the per-scene translation steps of the data (Habitat-GS rows carry
        ``meta.step_translation_m``; ScanNet / AI2-THOR rows do not, and nothing changes)."""
        from view_agent.train.graphrl.vgd.geometry import scene_steps_from_jsonls

        gcfg = dict(self.cfg["distill"].get("graph") or {})
        gcfg["merge"] = self.variant != "traj_relabel"
        data = self.cfg.get("data") or {}
        paths = [data.get("train_jsonl"), data.get("dev_jsonl")] + list(data.get("extra_scene_jsonls") or [])
        steps = scene_steps_from_jsonls([p for p in paths if p and Path(p).is_file()])
        if steps:
            gcfg["scene_step_t"] = steps
        return gcfg

    def stage_graph(self, k: int) -> dict:
        from view_agent.train.graphrl.vgd.graph import GraphConfig
        from view_agent.train.graphrl.vgd.graph_update import snapshot, update_once

        stage = self.exp / f"iter_{k:03d}" / "graph"
        info = read_done(stage)
        if info:
            return info
        root = self.graph_root(k)
        gcfg = self.graph_cfg_dict()
        log(self.exp, f"iter {k}: graph update {root} <- {[str(d) for d in self.graph_traj_dirs(k)]}")
        if self.dry:
            return {}
        episodes = self.check_round_episodes(k)
        entry = update_once(root, self.graph_traj_dirs(k), GraphConfig.from_dict(gcfg), tag=f"iter{k}",
                            success_only=self.variant == "success_only")
        snap = snapshot(root, f"iter{k}", validity=True, env_class=self.cfg["env"]["class"],
                        env_config=self.env_config())
        st = snap["stats"]
        log(self.exp, f"iter {k}: graph {st['nodes']} nodes / {st['edges']} edges / {st['scenes']} scenes, "
                      f"validity {json.dumps(snap.get('validity'))}")
        return write_done(stage, {"root": str(root), "snapshot": str(root / "snapshots" / f"iter{k}"), "update": entry,
                                  "episodes": episodes,
                                  "stats": {k2: st[k2] for k2 in ("scenes", "nodes", "edges", "avg_nodes_per_scene", "avg_actions_per_edge")},
                                  "validity": snap.get("validity")})

    def stage_data(self, k: int, graph_root: Optional[Path], traj_dirs: Sequence[Path]) -> Path:
        stage = self.exp / f"iter_{k:03d}" / "sft_data"
        info = read_done(stage)
        if info:
            return Path(info["data"])
        cmd = [self.py, "-m", "view_agent.train.graphrl.vgd.sft_build", "--config", str(self.exp / "config.yaml"),
               "--iteration", str(k), "--out", str(stage)]
        if graph_root is not None:
            cmd += ["--graph", str(graph_root)]
        for d in traj_dirs:
            cmd += ["--traj", str(d)]
        log(self.exp, f"iter {k}: SFT data ({self.variant}, {self.cfg['distill'].get('generators')})")
        if self.dry:
            log(self.exp, "  dry-run: " + " ".join(cmd))
            return stage
        env = dict(os.environ, PYTHONPATH=f"{REPO}:{REPO / 'VAGEN'}:" + os.environ.get("PYTHONPATH", ""))
        code = subprocess.run(cmd, env=env).returncode
        if code != 0:
            raise RuntimeError(f"sft_build failed for iteration {k}")
        st = json.loads((stage / "stats.json").read_text())
        log(self.exp, f"iter {k}: SFT data {st.get('datasets')}")
        write_done(stage, {"data": str(stage), "datasets": st.get("datasets")})
        return stage

    def stage_sft(self, k: int, model: str, data: Path) -> str:
        stage = self.exp / f"iter_{k:03d}" / "sft"
        info = read_done(stage)
        if info:
            return info["model"]
        info_file = Path(data) / "dataset_info.json"
        if not self.dry and (not info_file.is_file() or not json.loads(info_file.read_text())):
            # Only success-only distillation can legitimately have nothing to distill (no successful
            # episode yet). For every other variant an empty dataset means missing inputs (e.g. a restore
            # that lost graph images) and must stop the run, not silently keep the model and go on.
            if not self.cfg["distill"].get("allow_empty_sft", self.variant == "success_only"):
                raise RuntimeError(f"iter {k}: empty SFT data in {data} for variant {self.variant!r}; the round's "
                                   f"inputs are missing or broken (set distill.allow_empty_sft to accept a skip)")
            log(self.exp, f"iter {k}: no SFT data (e.g. no successful episode yet) -> SFT skipped, model unchanged")
            return write_done(stage, {"model": str(model), "skipped": "empty dataset"})["model"]
        cl, sft = self.cfg["cluster"], self.cfg["sft"]
        lf_model, lf_data = model, Path(data)
        if not self.dry:
            from view_agent.train.graphrl.vgd.launch_sft import lf_dataset_dir, lf_model_dir, lf_template

            lf_model = str(lf_model_dir(Path(model), Path(self.cfg["model"]), stage))   # transformers-5 RL save -> LF
            # the datasets as the model family's chat template renders images (launch_sft rebuilds the same view)
            lf_data = lf_dataset_dir(Path(data), lf_template(lf_model, sft.get("overrides")), stage)
        self.sync([Path(data), Path(lf_model)] + ([lf_data] if lf_data != Path(data) else []), f"iter {k} SFT inputs")
        cmd = [self.py, "-m", "view_agent.train.graphrl.vgd.launch_sft", "--model", str(lf_model),
               "--base-model", str(self.cfg["model"]), "--data", str(data),
               "--out", str(stage), "--epochs", str(sft.get("epochs", 3)), "--nnodes", str(cl["nnodes"]),
               "--gpus-per-node", str(cl["gpus_per_node"]), "--deepspeed", str(sft.get("deepspeed", "ds_z2_config.json")),
               "--launcher", str(cl.get("sft_launcher", "auto"))]
        if sft.get("grad_accum"):
            cmd += ["--grad-accum", str(sft["grad_accum"])]
        else:
            cmd += ["--global-batch", str(sft.get("global_batch", 32))]
        lg = self.cfg.get("logging") or {}
        if lg.get("run_prefix"):
            cmd += ["--override", f"run_name={json.dumps(self.run_name(stage))}"]
        for kk, vv in (sft.get("overrides") or {}).items():
            cmd += ["--override", f"{kk}={json.dumps(vv)}"]
        log(self.exp, f"iter {k}: SFT {sft.get('epochs', 3)} epochs from {model}")
        if self.dry:
            log(self.exp, "  dry-run: " + " ".join(cmd))
            return str(stage / "best")
        env = dict(os.environ, PYTHONPATH=f"{REPO}:" + os.environ.get("PYTHONPATH", ""))
        if self.wandb_project():
            env["WANDB_PROJECT"] = self.wandb_project()     # LLaMA-Factory (HF Trainer) reads the project here
        code = subprocess.run(cmd, env=env).returncode
        if code != 0:
            raise RuntimeError(f"SFT stage failed for iteration {k}; see {stage}/train*.log")
        best = json.loads((stage / "best.json").read_text())
        log(self.exp, f"iter {k}: SFT best epoch step {best['step']} eval_loss {best['eval_loss']:.4f}")
        return write_done(stage, {"model": best["model"], "eval_loss": best["eval_loss"], "step": best["step"]})["model"]

    # ------------------------------------------------------------------ rounds
    def side_processes(self, k: int, rl_stage: Path) -> List[List[str]]:
        """Run alongside the RL stage: the graph daemon, or the random collector."""
        d = self.cfg["distill"]
        if self.variant in ("graph", "traj_relabel", "success_only"):
            gcfg = self.graph_cfg_dict()
            gpath = self.exp / "configs" / "graph_config.json"
            gpath.parent.mkdir(parents=True, exist_ok=True)
            gpath.write_text(json.dumps(gcfg))
            return [[self.py, "-m", "view_agent.train.graphrl.vgd.graph_update", "--graph", str(self.graph_root(k)),
                     "--traj", str(self.exp / "trajectories" / f"rl_iter{k}"), "--config", str(gpath),
                     "--watch", "--interval", str(d.get("daemon_interval_s", 120)), "--stop-file", str(rl_stage / "RL_FINISHED"),
                     "--tag", f"iter{k}"] + (["--success-only"] if self.variant == "success_only" else [])]
        if self.variant == "random_graph":
            out = self.exp / "trajectories" / f"random_iter{k}"
            if (out / "collect_summary.json").is_file():
                return []
            return [[self.py, "-m", "view_agent.train.graphrl.vgd.random_collect", "--config", str(self.exp / "config.yaml"),
                     "--iteration", str(k), "--out", str(out)]]
        return []

    def round(self, k: int, model: str) -> str:
        it = self.exp / f"iter_{k:03d}"
        reuse = self.cfg["schedule"].get("reuse_iteration0_from") if k == 0 else None
        if self.variant == "ground_truth":
            # the SFT -> RL baseline: no RL and no graph in its one round; the SFT data are ground-truth demonstrations
            # (sft_build -> ground_truth_demos) and the SFT starts from the start model, which the skipped stage names
            rl_model, graph_root, traj = model, None, []
            if read_done(it / "rl") is None:
                log(self.exp, f"iter {k}: RL skipped (variant ground_truth); the SFT starts from {model}")
                if not self.dry:
                    write_done(it / "rl", {"model": str(model), "skipped": "variant ground_truth: no RL stage ran in "
                                           "this round; 'model' is the start model, unchanged"})
        elif reuse:
            src = Path(reuse)
            rl_model = read_done(src / "iter_000" / "rl")["model"]
            write_done(it / "rl", {"model": rl_model, "reused_from": str(src)})
            graph_root = src / GRAPH_DIRS.get(self.variant, "graph") / "snapshots" / "iter0"
            if not (graph_root / "graph.json").is_file():
                raise FileNotFoundError(f"reuse_iteration0_from: no iteration-0 graph snapshot at {graph_root}")
            traj = [src / "trajectories" / "rl_iter0"]
            log(self.exp, f"iter 0: reusing RL model + graph from {src}")
        else:
            rl_cfg = dict(self.cfg["rl"])
            train = self.train_yaml(f"iter{k}", bool(self.cfg["distill"].get("record_rl")))
            side = self.side_processes(k, it / "rl") if not self.dry else []
            rl_model = self.stage_rl(it / "rl", model, rl_cfg, train, save_best=False, side=side,
                                     stop_file=it / "rl" / "RL_FINISHED")
            if self.variant == "random_graph" and not self.dry:
                out = self.exp / "trajectories" / f"random_iter{k}"
                if not (out / "collect_summary.json").is_file():   # the side run failed / was skipped
                    self._run([self.py, "-m", "view_agent.train.graphrl.vgd.random_collect", "--config",
                               str(self.exp / "config.yaml"), "--iteration", str(k), "--out", str(out)])
            graph_root = None
            traj = [self.exp / "trajectories" / f"rl_iter{i}" for i in
                    (range(k + 1) if self.cfg["distill"].get("accumulate", True) else [k])]
            if self.variant in GRAPH_VARIANTS:
                g = self.stage_graph(k)
                graph_root = Path(g.get("snapshot") or self.graph_root(k))
        data = self.stage_data(k, graph_root, traj)
        return self.stage_sft(k, rl_model, data)

    def _run(self, cmd: List[str]) -> None:
        env = dict(os.environ, PYTHONPATH=f"{REPO}:{REPO / 'VAGEN'}:" + os.environ.get("PYTHONPATH", ""))
        if subprocess.run(cmd, env=env).returncode != 0:
            raise RuntimeError(f"failed: {' '.join(cmd)}")

    def run(self) -> str:
        check_output_head(Path(self.cfg["model"]))
        self.write_configs()
        log(self.exp, f"experiment {self.cfg['experiment']['name']} ({self.variant}, {self.K} rounds, "
                      f"final RL {self.cfg['schedule'].get('final_rl', True)}) in {self.exp}")
        model = str(self.cfg["model"])
        for k in range(self.K):
            model = self.round(k, model)
        if self.cfg["schedule"].get("final_rl", True):
            fr = deep_merge(self.cfg["rl"], self.cfg.get("final_rl") or {})
            train = self.train_yaml("final", False)
            model = self.stage_rl(self.exp / "final_rl", model, fr, train, save_best=bool(fr.get("save_best", True)))
        if not self.dry:     # a dry run names the model a run would end with; FINAL.json is only for a finished run
            (self.exp / "FINAL.json").write_text(json.dumps({"model": model, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
        log(self.exp, f"final model: {model}")
        return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true", help="write configs, print the stage commands, run nothing")
    ap.add_argument("overrides", nargs="*", help="key.path=value")
    args = ap.parse_args()
    cfg = finalize_config(load_config(Path(args.config), args.overrides), dry_run=args.dry_run)
    Pipeline(cfg, dry_run=args.dry_run).run()


if __name__ == "__main__":
    main()
