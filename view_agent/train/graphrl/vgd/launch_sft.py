"""One View Graph Distillation SFT stage with LLaMA-Factory (Table 18).

    python -m view_agent.train.graphrl.vgd.launch_sft --model <rl model dir> --data <sft_data dir> \
        --out <exp>/iter_000/sft [--epochs 3] [--nnodes 2 --gpus-per-node 8]

Table 18: lr 1e-5, weight decay 0.01, cosine, warmup 0.1, per-device batch 2, grad accum 2,
cutoff 16384, bf16, FA2, DeepSpeed ZeRO-2, 3 epochs, 20% validation split, eval per epoch,
best model by eval loss. The paper's 8 GPUs x 2 x 2 = 32 rows per update; with more GPUs
``--global-batch 32`` (default) lowers the accumulation (16 GPUs -> 1) to keep it, or pass
``--grad-accum 2`` to keep the per-GPU recipe literally.

"Best by eval loss" is selected after training from the per-epoch evaluations (weights-only
checkpoints, so no optimizer state is written: transformers refuses ``save_only_model`` with
``load_best_model_at_end`` under DeepSpeed); the chosen ``checkpoint-*`` is linked as
``<out>/best`` and reported in ``<out>/best.json``.

The LLaMA-Factory template follows the model family (``LF_TEMPLATES``, by the model's ``model_type``;
``--override template=...`` wins). The SFT rows are the concat-harness transcript with ``<image>``
placeholders; where the model's own chat template, which the RL rollouts and the evaluation use, writes
text after an image that LLaMA-Factory's template does not (``IMAGE_SUFFIX``), LLaMA-Factory reads a
copy of the datasets with that text added (``lf_dataset_dir``), so the trained tokens equal the
rollout tokens (``tests/test_prompt_golden.py``).

Multi-node: with ``--nnodes > 1`` one torchrun per node is started through the running Ray
cluster (``RAY_ADDRESS``; the same cluster the RL stage used) -- one task per node with all
its GPUs, global rank 0 (checkpoints, trainer state, eval losses) on the driver node, which
is also the rendezvous master; the multi-node launcher's helper (``MN_HELPER``, its ``exec``)
when set. The dataset and the start model must exist on every node (the controller syncs them).
``--launcher env`` instead runs only this node's share (NNODES / NODE_RANK / MASTER_ADDR /
MASTER_PORT from the environment), for a scheduler that starts the command on every node.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

REPO = Path(__file__).resolve().parents[4]
LF_DIR = Path(os.environ.get("VGD_LF_DIR", REPO / "LLaMA-Factory"))

TABLE18: Dict[str, Any] = {
    "stage": "sft",
    "do_train": True,
    "finetuning_type": "full",
    "template": "qwen2_vl",
    "trust_remote_code": True,
    "cutoff_len": 16384,
    "preprocessing_num_workers": 16,
    "dataloader_num_workers": 4,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 2,
    "learning_rate": 1.0e-5,
    "num_train_epochs": 3.0,
    "weight_decay": 0.01,
    "lr_scheduler_type": "cosine",
    "warmup_ratio": 0.1,
    "bf16": True,
    "flash_attn": "fa2",
    "gradient_checkpointing": True,
    "logging_steps": 10,
    "overwrite_output_dir": True,
    "overwrite_cache": True,
    "val_size": 0.2,
    "eval_strategy": "epoch",
    "per_device_eval_batch_size": 2,
    "save_strategy": "epoch",
    "save_only_model": True,
    "load_best_model_at_end": False,
    "report_to": "none",
    "ddp_timeout": 180000000,
    "seed": 42,
    "use_fast_tokenizer": False,
}

# LLaMA-Factory template of each model family (config.json ``model_type``).
LF_TEMPLATES: Dict[str, str] = {"qwen2_5_vl": "qwen2_vl", "qwen2_vl": "qwen2_vl", "internvl": "intern_vl"}

# Text the model's own chat template writes right after every image and the LLaMA-Factory template does not:
# InternVL3-hf renders an image part as "<IMG_CONTEXT>\n" (its processor expands the context token to
# "<img>" + 256 x "<IMG_CONTEXT>" + "</img>"), LLaMA-Factory's intern_vl plugin replaces "<image>" by the same
# block without the newline. Qwen2-VL's template and the qwen2_vl plugin agree (nothing to add).
IMAGE_SUFFIX: Dict[str, str] = {"intern_vl": "\n"}


def lf_template(model_dir, overrides: Optional[Dict[str, Any]] = None) -> str:
    """The LLaMA-Factory template for a model directory: ``overrides["template"]`` if given, else by its
    ``model_type``; Table 18's (qwen2_vl) for a directory without config.json (dry runs, tests)."""
    if (overrides or {}).get("template"):
        return str(overrides["template"])
    cfg = Path(model_dir) / "config.json"
    if not cfg.is_file():
        return str(TABLE18["template"])
    model_type = json.loads(cfg.read_text()).get("model_type")
    if model_type not in LF_TEMPLATES:
        raise ValueError(f"{model_dir}: no LLaMA-Factory template known for model_type {model_type!r} "
                         f"(known: {sorted(LF_TEMPLATES)}); pass --override template=<name> (sft.overrides.template)")
    return LF_TEMPLATES[model_type]


def lf_dataset_dir(data_dir: Path, template: str, out: Path) -> Path:
    """The dataset directory LLaMA-Factory reads for ``template``: ``data_dir`` itself, or, when the model's chat
    template writes text after each image (``IMAGE_SUFFIX``), ``<out>/_lf_data``: the same datasets and
    dataset_info with that text after every ``<image>`` of the messages. The images stay in ``data_dir``
    (LLaMA-Factory's ``media_dir``). Rewritten on every call from ``data_dir`` (deterministic)."""
    suffix = IMAGE_SUFFIX.get(template, "")
    if not suffix:
        return Path(data_dir)
    data_dir, d = Path(data_dir), Path(out) / "_lf_data"
    info = json.loads((data_dir / "dataset_info.json").read_text())
    d.mkdir(parents=True, exist_ok=True)
    for spec in info.values():
        cols, tags = spec.get("columns") or {}, spec.get("tags") or {}
        mkey, ckey = cols.get("messages", "conversations"), tags.get("content_tag", "value")
        rows = json.loads((data_dir / spec["file_name"]).read_text())
        for row in rows:
            for m in row.get(mkey) or []:
                if isinstance(m.get(ckey), str):
                    m[ckey] = m[ckey].replace("<image>", "<image>" + suffix)
        tmp = d / (spec["file_name"] + ".partial")
        tmp.write_text(json.dumps(rows, ensure_ascii=False))
        tmp.replace(d / spec["file_name"])
    (d / "dataset_info.json").write_text(json.dumps(info, indent=1))
    return d


def lf_config(model: str, data_dir: Path, out_dir: Path, world_size: int, overrides: Optional[Dict[str, Any]] = None,
              global_batch: Optional[int] = 32, grad_accum: Optional[int] = None, deepspeed: str = "ds_z2_config.json",
              dataset_dir: Optional[Path] = None) -> Dict[str, Any]:
    """LLaMA-Factory config: Table 18, the template of the model family, the datasets of ``data_dir`` (images
    relative to it), read from ``dataset_dir`` (default ``data_dir``; see ``lf_dataset_dir``)."""
    info = json.loads((Path(data_dir) / "dataset_info.json").read_text())
    cfg = dict(TABLE18)
    cfg.update({
        "model_name_or_path": str(model),
        "template": lf_template(model),
        "dataset": ",".join(sorted(info)),
        "dataset_dir": str(dataset_dir or data_dir),
        "media_dir": str(data_dir),
        "output_dir": str(out_dir),
        "deepspeed": str(LF_DIR / "examples" / "deepspeed" / deepspeed),
    })
    if grad_accum is None and global_batch:
        grad_accum = max(1, round(global_batch / (cfg["per_device_train_batch_size"] * world_size)))
    if grad_accum is not None:
        cfg["gradient_accumulation_steps"] = int(grad_accum)
    cfg.update(overrides or {})
    if os.environ.get("WANDB_API_KEY") and cfg.get("report_to") == "none":
        cfg["report_to"] = "wandb"
        cfg.setdefault("run_name", out_dir.parent.name + "_" + out_dir.name)
    return cfg


# Files of the base model that the RL stage never changes (config, processor, tokenizer).
_BASE_FILES = ("config.json", "generation_config.json", "preprocessor_config.json", "video_preprocessor_config.json",
               "processor_config.json", "chat_template.json", "chat_template.jinja", "tokenizer.json",
               "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json")


def _weight_keys(model_dir: Path) -> set:
    idx = model_dir / "model.safetensors.index.json"
    if idx.is_file():
        return set(json.loads(idx.read_text())["weight_map"])
    from safetensors import safe_open

    keys: set = set()
    for f in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(f), "pt") as fh:
            keys.update(fh.keys())
    return keys


def needs_bridge(model_dir: Path) -> bool:
    """A transformers-5 save (VAGEN/verl's HF weights): nested text_config and a unified
    processor_config.json, which LLaMA-Factory's transformers 4.x cannot read."""
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    major = int(str(cfg.get("transformers_version", "4")).split(".")[0] or 4)
    return major >= 5 or not (Path(model_dir) / "preprocessor_config.json").is_file()


def lf_model_dir(model: Path, base: Optional[Path], out: Path) -> Path:
    """The model directory LLaMA-Factory loads. An RL checkpoint saved by transformers 5 is
    bridged: its weights (same parameter names as the base model) are linked next to the base
    model's config / processor / tokenizer files, which RL does not change."""
    model = Path(model)
    if base is None or not needs_bridge(model):
        return model
    base = Path(base)
    rk, bk = _weight_keys(model), _weight_keys(base)
    if rk != bk:
        raise RuntimeError(f"{model}: weight names differ from the base model {base} "
                           f"(e.g. {sorted(rk - bk)[:3]} / {sorted(bk - rk)[:3]}); cannot bridge to transformers 4")
    d = Path(out) / "_lf_model"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for f in model.glob("*.safetensors"):
        try:
            os.link(f, d / f.name)     # a real file: node-to-node sync copies it (a symlink would dangle)
        except OSError:
            (d / f.name).symlink_to(f.resolve())
    if (model / "model.safetensors.index.json").is_file():
        shutil.copy(model / "model.safetensors.index.json", d)
    for name in _BASE_FILES:
        if (base / name).is_file():
            shutil.copy(base / name, d / name)
    (d / "BRIDGE.json").write_text(json.dumps({"weights": str(model.resolve()), "config_and_processor": str(base.resolve())}, indent=1))
    return d


def lf_cli() -> List[str]:
    cli = os.environ.get("LF_CLI")
    if cli:
        return cli.split()
    exe = shutil.which("llamafactory-cli")
    if exe:
        return [exe]
    return [sys.executable, "-m", "llamafactory.cli"]


def _env(nnodes: int, rank: int, nproc: int, master: str, port: int) -> Dict[str, str]:
    env = dict(os.environ)
    env.update({"FORCE_TORCHRUN": "1", "NNODES": str(nnodes), "NODE_RANK": str(rank), "NPROC_PER_NODE": str(nproc),
                "MASTER_ADDR": master, "MASTER_PORT": str(port), "TOKENIZERS_PARALLELISM": "false",
                "DISABLE_VERSION_CHECK": env.get("DISABLE_VERSION_CHECK", "1")})
    if (LF_DIR / "src").is_dir():
        env["PYTHONPATH"] = f"{LF_DIR / 'src'}:{REPO}" + (f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else "")
    # LLaMA-Factory's launcher calls `torchrun` from PATH: use the one next to its interpreter
    exe = Path(lf_cli()[0])
    if exe.is_absolute() and (exe.parent / "torchrun").exists():
        env["PATH"] = f"{exe.parent}:{env.get('PATH', '')}"
    return env


def run_local(cfg_path: Path, nproc: int, log: Path, nnodes: int = 1, rank: int = 0, master: str = "127.0.0.1",
              port: int = 29531) -> int:
    with open(log, "a") as fh:
        p = subprocess.run(lf_cli() + ["train", str(cfg_path)], env=_env(nnodes, rank, nproc, master, port),
                           stdout=fh, stderr=subprocess.STDOUT)
    return p.returncode


def run_ray(cfg_path: Path, nnodes: int, gpus: int, log_dir: Path, port: int = 29531) -> int:
    """One torchrun per node through the running Ray cluster, rank 0 on THIS (driver) node:
    global rank 0 writes the checkpoints, trainer_state.json and the eval losses, and the
    controller reads them here. With a multi-node launcher's helper (``MN_HELPER``) its ``exec``
    does the fan-out (same ranking); otherwise one pinned Ray task per node."""
    if os.environ.get("MN_HELPER"):
        cmd = [sys.executable, os.environ["MN_HELPER"], "exec", "--nnodes", str(nnodes), "--gpus-per-node", str(gpus),
               "--port", str(port), "--"] + lf_cli() + ["train", str(cfg_path)]
        env = _env(nnodes, 0, gpus, "127.0.0.1", port)
        for k in ("NNODES", "NODE_RANK", "MASTER_ADDR", "MASTER_PORT", "NPROC_PER_NODE"):
            env.pop(k, None)       # exec sets them per node
        with open(log_dir / "train.log", "a") as fh:
            return subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode

    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    ray.init(address=os.environ.get("RAY_ADDRESS", "auto"), ignore_reinit_error=True)
    here = ray.get_runtime_context().get_node_id()
    nodes = sorted((n for n in ray.nodes() if n.get("Alive")),
                   key=lambda n: (n["NodeID"] != here, n.get("NodeManagerAddress", "")))
    if len(nodes) < nnodes:
        raise RuntimeError(f"{len(nodes)} alive Ray nodes < --nnodes {nnodes}")
    nodes = nodes[:nnodes]
    master = nodes[0]["NodeManagerAddress"]

    @ray.remote(num_cpus=1)
    def train(rank: int) -> int:
        return run_local(cfg_path, gpus, log_dir / f"train_rank{rank}.log", nnodes, rank, master, port)

    refs = [train.options(num_gpus=gpus, scheduling_strategy=NodeAffinitySchedulingStrategy(n["NodeID"], soft=False))
            .remote(r) for r, n in enumerate(nodes)]
    return max(ray.get(refs))


def select_best(out_dir: Path) -> Dict[str, Any]:
    """Lowest ``eval_loss`` over the per-epoch evaluations -> that epoch's checkpoint."""
    state = None
    for cand in [out_dir / "trainer_state.json"] + sorted(out_dir.glob("checkpoint-*/trainer_state.json"),
                                                          key=lambda p: int(p.parent.name.split("-")[1]), reverse=True):
        if cand.is_file():
            state = json.loads(cand.read_text())
            break
    if state is None:
        raise FileNotFoundError(f"no trainer_state.json under {out_dir}")
    evals = [(e["eval_loss"], int(e["step"])) for e in state.get("log_history", []) if "eval_loss" in e]
    ckpts = {int(p.name.split("-")[1]): p for p in out_dir.glob("checkpoint-*") if p.is_dir()}
    if not evals or not ckpts:
        raise RuntimeError(f"no per-epoch evaluation / checkpoint found in {out_dir}")
    loss, step = min(e for e in evals if e[1] in ckpts)
    best = ckpts[step]
    link = out_dir / "best"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(best.name)
    info = {"model": str(best.resolve()), "step": step, "eval_loss": loss, "evals": [{"step": s, "eval_loss": l} for l, s in evals]}
    (out_dir / "best.json").write_text(json.dumps(info, indent=1))
    return info


def cleanup(out_dir: Path, keep: Path) -> None:
    for p in out_dir.glob("checkpoint-*"):
        if p.resolve() != keep.resolve():
            shutil.rmtree(p, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-model", default=None, help="the experiment's base model: config/processor for a transformers-5 RL save")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--nnodes", type=int, default=int(os.environ.get("NNODES", 1)))
    ap.add_argument("--gpus-per-node", type=int, default=int(os.environ.get("GPUS_PER_NODE", 8)))
    ap.add_argument("--global-batch", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=None)
    ap.add_argument("--deepspeed", default="ds_z2_config.json")
    ap.add_argument("--launcher", choices=["auto", "local", "ray", "env"], default="auto")
    ap.add_argument("--override", action="append", default=[], help="key=value (yaml value) LF overrides")
    ap.add_argument("--keep-all-checkpoints", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    over = {"num_train_epochs": args.epochs}
    for kv in args.override:
        k, v = kv.split("=", 1)
        over[k] = yaml.safe_load(v)
    world = args.nnodes * args.gpus_per_node
    model = lf_model_dir(Path(args.model), Path(args.base_model) if args.base_model else None, out)
    # the controller builds the same directory before it replicates the stage inputs to every node
    data_view = lf_dataset_dir(Path(args.data), lf_template(model, over), out)
    cfg = lf_config(str(model), Path(args.data), out, world, over, args.global_batch, args.grad_accum, args.deepspeed,
                    dataset_dir=data_view)
    cfg_path = out / "lf_sft.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"[launch_sft] {cfg_path}: world {world}, rows/update {cfg['per_device_train_batch_size'] * cfg['gradient_accumulation_steps'] * world}")
    if args.dry_run:
        return
    launcher = args.launcher
    if launcher == "auto":
        launcher = "ray" if args.nnodes > 1 else "local"
    if launcher == "local":
        code = run_local(cfg_path, args.gpus_per_node, out / "train.log")
    elif launcher == "env":
        code = run_local(cfg_path, args.gpus_per_node, out / f"train_rank{os.environ.get('NODE_RANK', '0')}.log",
                         int(os.environ.get("NNODES", 1)), int(os.environ.get("NODE_RANK", 0)),
                         os.environ.get("MASTER_ADDR", "127.0.0.1"), int(os.environ.get("MASTER_PORT", 29531)))
        if os.environ.get("NODE_RANK", "0") != "0":
            sys.exit(code)
    else:
        code = run_ray(cfg_path, args.nnodes, args.gpus_per_node, out)
    if code != 0:
        sys.exit(f"LLaMA-Factory exited with {code}; see {out}/train*.log")
    info = select_best(out)
    if not args.keep_all_checkpoints:
        cleanup(out, Path(info["model"]))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
