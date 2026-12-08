"""The VGD controller's prebuilt env yamls (``env.train_yaml`` / ``env.val_yaml``) and the downstream GRPO stage.

- Without the keys the controller's IVP path is unchanged (the yamls it writes are the ones its own builders produce).
- With them the final RL stage trains / validates on the given yamls; the guards refuse a missing file and rounds.
- The shipped downstream configs run real GRPO through rl.sh -- adv_estimator grpo, no critic, no filter, rollout
  n = 8, actor lr 1e-6, no KL loss and kl_coef 0 -- checked on the hydra arguments rl.sh hands to the trainer
  (the trainer itself replaced by a stub that records them).
"""
from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest
import yaml

from view_agent.train.downstream import env_yamls, splits
from view_agent.train.graphrl.vgd import controller
from view_agent.train.graphrl.vgd.controller import Pipeline, finalize_config, load_config
from view_agent.train.graphrl.vgd.tests.synth import SynthWorld

VGD_CONFIGS = Path(controller.__file__).resolve().parent / "configs"
DS_CONFIGS = Path(env_yamls.__file__).resolve().parent / "configs"


@pytest.fixture
def ivp_env(tmp_path, monkeypatch):
    world = SynthWorld(tmp_path / "world")
    monkeypatch.setenv("VGD_EXP_ROOT", str(tmp_path / "exps"))
    monkeypatch.setenv("VGD_TRAIN_JSONL", str(world.jsonl))
    monkeypatch.setenv("VGD_DEV_JSONL", str(world.jsonl))
    monkeypatch.setenv("VGD_CLIENT_URL", "https://localhost:8813")
    monkeypatch.setenv("VGD_DEV_SUBSET_FILE", "")
    return world


def _dump(spec) -> str:
    return yaml.safe_dump(spec, sort_keys=False, width=200, default_flow_style=None)


@pytest.mark.parametrize("name", ["scannet_main_method", "scannet_direct_grpo", "scannet_direct_ppo", "scannet_supervision_plus_both",
                                  "scannet_random_graph"])
def test_vgd_path_unchanged_without_override(ivp_env, name):
    cfg = finalize_config(load_config(VGD_CONFIGS / f"{name}.yaml"))
    assert "train_yaml" not in cfg["env"] and "val_yaml" not in cfg["env"]
    p = Pipeline(cfg)
    p.write_configs()
    n = len(ivp_env.rows)
    reg, rec = cfg["env"]["registry_name"], cfg["env"]["record_registry_name"]
    assert p.train_yaml("final", False).read_text() == _dump(
        p._spec(reg, "scannet_ivp_train", list(range(n)), p.env_config()))
    rec_cfg = {"dir": str(p.exp / "trajectories"), "tag": "rl_iter0", "policy": "rl"}
    assert p.train_yaml("iter0", True).read_text() == _dump(
        p._spec(rec, "scannet_ivp_train", list(range(n)), p.env_config(record=rec_cfg)))
    val = p.val_yaml()
    assert val == p.exp / "configs" / "val_dev100.yaml"
    assert val.read_text() == _dump(
        p._spec(reg, "scannet_ivp_dev", p.dev_indices(), p.env_config(jsonl=cfg["data"]["dev_jsonl"])))


@pytest.fixture
def ds_yamls(tmp_path, scannet, monkeypatch):
    split = tmp_path / "split.json"
    split.write_text(__import__("json").dumps(splits.draw_p2v_v2p(scannet, target_rows=6, seed=0)))
    out = env_yamls.write_yamls("p2v_v2p", scannet, tmp_path / "exp_configs", split)
    monkeypatch.setenv("DS_TRAIN_YAML", out["train"])
    monkeypatch.setenv("DS_VAL_YAML", out["val"])
    monkeypatch.setenv("VGD_EXP_ROOT", str(tmp_path / "exps"))
    monkeypatch.setenv("VGD_BASE_MODEL", str(tmp_path / "start_model"))
    return out


def test_override_replaces_the_final_rl_yamls(ds_yamls):
    cfg = finalize_config(load_config(DS_CONFIGS / "p2v_v2p.yaml"))
    p = Pipeline(cfg)
    p.write_configs()
    assert p.train_yaml("final", False) == Path(ds_yamls["train"])
    assert p.val_yaml() == Path(ds_yamls["val"])
    assert not (p.exp / "configs" / "val_dev100.yaml").exists()          # no IVP dev subset is built
    with pytest.raises(ValueError, match="cannot record"):
        p.train_yaml("iter0", True)


def test_override_guards(ds_yamls, monkeypatch, tmp_path):
    monkeypatch.setenv("DS_VAL_YAML", str(tmp_path / "missing.yaml"))
    with pytest.raises(ValueError, match="no such file"):
        finalize_config(load_config(DS_CONFIGS / "p2v_v2p.yaml"))
    monkeypatch.delenv("DS_TRAIN_YAML")
    with pytest.raises(ValueError, match="no such file"):                # unset -> the placeholder path fails loudly
        finalize_config(load_config(DS_CONFIGS / "p2v_v2p.yaml"))
    monkeypatch.setenv("DS_TRAIN_YAML", ds_yamls["train"])
    monkeypatch.setenv("DS_VAL_YAML", ds_yamls["val"])
    with pytest.raises(ValueError, match="iterations: 0"):
        finalize_config(load_config(DS_CONFIGS / "p2v_v2p.yaml", ["schedule.iterations=1"]))


@pytest.mark.parametrize("task,batch,micro,prompt,response", [("p2v_v2p", 64, 2, 4000, 2000),
                                                               ("mindcube", 32, 1, 3000, 4000)])
def test_downstream_configs_table26(ds_yamls, task, batch, micro, prompt, response):
    cfg = finalize_config(load_config(DS_CONFIGS / f"{task}.yaml"))
    assert cfg["schedule"] == {"iterations": 0, "final_rl": True, "reuse_iteration0_from": None}
    fr = controller.deep_merge(cfg["rl"], cfg["final_rl"])
    assert (fr["algo"], fr["n"], fr["actor_lr"], fr["steps"]) == ("grpo", 8, 1e-6, 401)
    assert (fr["train_batch"], fr["mini_batch"], fr["micro_batch_per_gpu"]) == (batch, 32, micro)
    assert (fr["max_prompt_length"], fr["max_response_length"]) == (prompt, response)
    assert (fr["test_freq"], fr["save_freq"], fr["val_before_train"]) == (20, 20, True)
    assert (fr["save_best"], fr["select_metric"], fr["plateau_patience_steps"]) == (True, "success", 200)
    assert "filter.enable=False" in fr["extra"]
    assert cfg["cluster"]["nnodes"] == 1


def _stub_python(path: Path) -> Path:
    """Stands in for the trainer's python: records the hydra arguments, leaves a checkpoint, exits 0."""
    path.write_text("""#!/bin/bash
if [ "$2" = vagen.training.main ]; then
  printf '%s\\n' "$@" > "$OUT/trainer_args.txt"
  mkdir -p "$OUT/verl_checkpoints/global_step_2/actor/huggingface"
  echo '{}' > "$OUT/verl_checkpoints/global_step_2/actor/huggingface/config.json"
  echo 2 > "$OUT/verl_checkpoints/latest_checkpointed_iteration.txt"
fi
exit 0
""")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _last(args, key):
    vals = [a.split("=", 1)[1] for a in args if a.split("=", 1)[0] == key]
    assert vals, f"{key} not passed to the trainer"
    return vals[-1]                                                       # hydra: the last value wins


def test_downstream_stage_is_real_grpo(ds_yamls, tmp_path, monkeypatch):
    monkeypatch.setenv("VAGEN_PY", str(_stub_python(tmp_path / "py")))
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    cfg = finalize_config(load_config(DS_CONFIGS / "p2v_v2p.yaml", [f"cluster.vagen_python={tmp_path / 'py'}"]))
    final = Pipeline(cfg).run()
    stage = Path(cfg["experiment"]["dir"]) / "final_rl"
    assert final.endswith("global_step_2/actor/huggingface") and (stage / "DONE.json").is_file()
    args = (stage / "trainer_args.txt").read_text().splitlines()
    assert _last(args, "algorithm.adv_estimator") == "grpo"
    assert _last(args, "critic.enable") == "False"
    assert _last(args, "filter.enable") == "False"
    assert _last(args, "actor_rollout_ref.rollout.n") == "8"
    assert float(_last(args, "actor_rollout_ref.actor.optim.lr")) == 1e-6
    assert _last(args, "actor_rollout_ref.actor.use_kl_loss") == "False"
    assert float(_last(args, "algorithm.kl_ctrl.kl_coef")) == 0.0
    assert _last(args, "data.train_batch_size") == "64"
    assert _last(args, "actor_rollout_ref.actor.ppo_mini_batch_size") == "32"
    assert (_last(args, "data.max_prompt_length"), _last(args, "data.max_response_length")) == ("4000", "2000")
    assert _last(args, "trainer.total_training_steps") == "401"
    assert (_last(args, "trainer.test_freq"), _last(args, "trainer.save_freq")) == ("20", "20")
    assert _last(args, "trainer.val_before_train") == "True"
    assert _last(args, "actor_rollout_ref.model.enable_gradient_checkpointing") == "True"
    assert (_last(args, "data.train_files"), _last(args, "data.val_files")) == (ds_yamls["train"], ds_yamls["val"])
    assert _last(args, "+env_registry.ScanNetP2V") == "view_agent.envs.scannet.scannet_p2v.env.ScanNetP2V"
    assert _last(args, "huggingface_hub.hf_save_freq") == "null"           # never a Hub upload
