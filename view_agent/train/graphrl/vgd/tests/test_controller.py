"""Experiment configs, env yamls, SFT launcher config and best-checkpoint selection."""
import json
import os
import sys
from pathlib import Path

import pytest
import yaml

from view_agent.train.graphrl.vgd import launch_sft
from view_agent.train.graphrl.vgd.conversation import effective_env_config
from view_agent.train.graphrl.vgd.controller import Pipeline, finalize_config, load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

EXPECTED = {   # config -> (variant, generators, iterations, final_rl, final algo)
    "scannet_main_method": ("graph", ["planning", "view_diff", "view_diff_mcq"], 3, True, "ppo"),
    "scannet_traj_relabel": ("traj_relabel", ["planning", "view_diff", "view_diff_mcq"], 3, True, "ppo"),
    "scannet_success_only": ("success_only", ["planning", "view_diff", "view_diff_mcq"], 3, True, "ppo"),
    "scannet_random_graph": ("random_graph", ["planning", "view_diff", "view_diff_mcq"], 3, True, "ppo"),
    "scannet_iter1_rl": ("graph", ["planning", "view_diff", "view_diff_mcq"], 1, True, "ppo"),
    "scannet_iter2_rl": ("graph", ["planning", "view_diff", "view_diff_mcq"], 2, True, "ppo"),
    "scannet_direct_ppo": ("graph", ["planning", "view_diff", "view_diff_mcq"], 0, True, "ppo"),
    "scannet_direct_grpo": ("graph", ["planning", "view_diff", "view_diff_mcq"], 0, True, "grpo"),
    "scannet_supervision_planning_only": ("graph", ["planning"], 1, False, "ppo"),
    "scannet_supervision_plus_estimation": ("graph", ["planning", "view_diff"], 1, False, "ppo"),
    "scannet_supervision_plus_mcq": ("graph", ["planning", "view_diff_mcq"], 1, False, "ppo"),
    "scannet_supervision_plus_both": ("graph", ["planning", "view_diff", "view_diff_mcq"], 1, False, "ppo"),
}


@pytest.fixture
def data_env(world, tmp_path, monkeypatch):
    monkeypatch.setenv("VGD_EXP_ROOT", str(tmp_path / "exps"))
    monkeypatch.setenv("VGD_TRAIN_JSONL", str(world.jsonl))
    monkeypatch.setenv("VGD_DEV_JSONL", str(world.jsonl))
    monkeypatch.setenv("VGD_CLIENT_URL", "https://localhost:8813")
    monkeypatch.setenv("VGD_DEV_SUBSET_FILE", "")        # the synthetic dev file: seeded subset
    return tmp_path


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_shipped_configs(name, data_env):
    cfg = finalize_config(load_config(CONFIGS / f"{name}.yaml"))
    variant, gens, iters, final, algo = EXPECTED[name]
    assert cfg["variant"] == variant
    assert cfg["distill"]["generators"] == gens
    assert cfg["schedule"]["iterations"] == iters and cfg["schedule"]["final_rl"] == final
    assert cfg["final_rl"]["algo"] == algo
    assert Path(cfg["experiment"]["dir"]).name == name                  # experiment name = config file name
    # Table 17 / 18 and Table 21 defaults survive inheritance
    rl = cfg["rl"]
    assert (rl["steps"], rl["train_batch"], rl["mini_batch"], rl["micro_batch_per_gpu"]) == (60, 128, 128, 2)
    assert (rl["actor_lr"], rl["critic_lr"], rl["max_prompt_length"], rl["max_response_length"]) == (1e-6, 1e-5, 4000, 10000)
    assert cfg["sft"]["epochs"] == (6 if name.startswith("scannet_supervision_") else 3)   # C.8: longer distillation
    d = cfg["distill"]
    assert d["graph"]["merge_pos_m"] == 0.25 and d["graph"]["merge_rot_deg"] == 15.0
    assert d["graph"]["filter"]["void_threshold"] == 0.7 and d["graph"]["filter"]["std_threshold"] == 10.0
    assert (d["planning"]["min_len"], d["planning"]["max_len"], d["planning"]["per_scene"], d["planning"]["oversample"]) == (3, 5, 20, 10)
    assert d["planning"]["balanced"] is False
    for t in ("view_diff", "view_diff_mcq"):
        assert (d[t]["min_len"], d[t]["max_len"], d[t]["per_scene"], d[t]["balanced"]) == (2, 5, 15, True)
    assert cfg["env"]["config"]["protocol"] == "paper"
    env = effective_env_config(cfg["env"]["config"])     # what ScanNetIVP runs
    assert env["image_size"] == [256, 256] and env["render_size"] == [256, 256] and env["allow_rotate"] is False
    assert env["max_actions_per_turn"] == 4 and env["over_max_actions"] == "error" and env["atomic_turns"] is True
    assert env["format"] == "action_legacy" and env["max_turns"] == 10 and env["format_reward"] == 0.1
    assert env["answer_reward"] == 1.0 and env["success_inclusive"] is True and env["tol_trans_l2_m"] == 0.5
    assert env["clamp_pitch"] is True and env["is_snap_every_step"] is True
    assert "camera_local_movement" not in env    # the default action space


def test_env_resolution_and_overrides(data_env, monkeypatch):
    monkeypatch.setenv("NNODES", "4")
    cfg = finalize_config(load_config(CONFIGS / "scannet_main_method.yaml", ["cluster.gpus_per_node=16", "rl.steps=2"]))
    assert cfg["cluster"]["nnodes"] == 4 and cfg["cluster"]["gpus_per_node"] == 16 and cfg["rl"]["steps"] == 2
    monkeypatch.delenv("NNODES")
    cfg = finalize_config(load_config(CONFIGS / "scannet_main_method.yaml"))
    assert cfg["cluster"]["nnodes"] == 2


@pytest.mark.parametrize("config,var", [("ai2thor_main_method.yaml", "AI2THOR_CORPUS"),
                                        ("habitat_gs_main_method.yaml", "HABITAT_GS_CORPUS")])
def test_corpus_variable(data_env, monkeypatch, config, var):
    """The corpus of a config comes from its variable, else data/<corpus> below the working directory."""
    monkeypatch.delenv(var, raising=False)
    train = lambda: finalize_config(load_config(CONFIGS / config))["data"]["train_jsonl"]  # noqa: E731
    assert train() == str(Path.cwd() / "data" / config.split("_main")[0] / "interactive_view_planning_train.jsonl")
    monkeypatch.setenv(var, "/corpus/new")
    assert train() == "/corpus/new/interactive_view_planning_train.jsonl"


def test_env_yamls(data_env, world):
    cfg = finalize_config(load_config(CONFIGS / "scannet_main_method.yaml"))
    p = Pipeline(cfg)
    p.write_configs()
    tr = yaml.safe_load(p.train_yaml("iter0", True).read_text())["envs"][0]
    assert tr["name"] == "ScanNetIVPRecord" and tr["seed_list"] == list(range(len(world.rows)))
    assert tr["max_turns"] == 10 and tr["config"]["protocol"] == "paper"
    assert tr["config"]["vgd_record"] == {"dir": str(p.exp / "trajectories"), "tag": "rl_iter0", "policy": "rl"}
    assert tr["max_turns"] == 10 and tr["config"]["client_url"] == "https://localhost:8813"
    fin = yaml.safe_load(p.train_yaml("final", False).read_text())["envs"][0]
    assert fin["name"] == "ScanNetIVP" and "vgd_record" not in fin["config"]
    val = yaml.safe_load((p.exp / "configs" / "val_dev100.yaml").read_text())["envs"][0]
    assert val["name"] == "ScanNetIVP" and val["n_envs"] == min(100, len(world.rows))
    # the dev subset is a function of (dev jsonl, seed) only: identical across experiments
    other = Pipeline(finalize_config(load_config(CONFIGS / "scannet_traj_relabel.yaml")))
    assert other.dev_indices() == p.dev_indices() == val["seed_list"]
    rnd = finalize_config(load_config(CONFIGS / "scannet_random_graph.yaml"))
    assert rnd["distill"]["record_rl"] is False
    assert finalize_config(load_config(CONFIGS / "scannet_success_only.yaml"))["distill"]["record_rl"] is True


def test_lf_config_table18(tmp_path):
    data = tmp_path / "d"
    data.mkdir()
    (data / "dataset_info.json").write_text(json.dumps({"vgd_planning": {}, "vgd_view_diff": {}}))
    c8 = launch_sft.lf_config("/m", data, tmp_path / "o", world_size=8)
    assert (c8["learning_rate"], c8["weight_decay"], c8["lr_scheduler_type"], c8["warmup_ratio"]) == (1e-5, 0.01, "cosine", 0.1)
    assert (c8["per_device_train_batch_size"], c8["gradient_accumulation_steps"], c8["cutoff_len"]) == (2, 2, 16384)
    assert c8["bf16"] and c8["flash_attn"] == "fa2" and c8["deepspeed"].endswith("ds_z2_config.json")
    assert c8["val_size"] == 0.2 and c8["eval_strategy"] == "epoch" and c8["num_train_epochs"] == 3.0
    assert c8["template"] == "qwen2_vl" and c8["dataset"] == "vgd_planning,vgd_view_diff" and c8["media_dir"] == str(data)
    assert launch_sft.lf_config("/m", data, tmp_path / "o", world_size=16)["gradient_accumulation_steps"] == 1
    assert launch_sft.lf_config("/m", data, tmp_path / "o", world_size=16, grad_accum=2)["gradient_accumulation_steps"] == 2


def test_select_best_checkpoint(tmp_path):
    out = tmp_path / "sft"
    for s in (10, 20, 30):
        (out / f"checkpoint-{s}").mkdir(parents=True)
    hist = [{"loss": 1.0, "step": 5}, {"eval_loss": 0.9, "step": 10}, {"eval_loss": 0.7, "step": 20},
            {"eval_loss": 0.8, "step": 30}]
    (out / "trainer_state.json").write_text(json.dumps({"log_history": hist}))
    info = launch_sft.select_best(out)
    assert info["step"] == 20 and info["eval_loss"] == 0.7
    assert os.readlink(out / "best") == "checkpoint-20"
    launch_sft.cleanup(out, Path(info["model"]))
    assert sorted(p.name for p in out.glob("checkpoint-*")) == ["checkpoint-20"]


def test_agent_workers_divide_the_rollout_batch():
    from view_agent.train.graphrl.vgd.controller import agent_workers

    assert agent_workers(128) == 8 and agent_workers(128 * 4) == 8      # PPO / GRPO n=4 (Table 17 batch)
    assert agent_workers(8) == 8 and agent_workers(4) == 4 and agent_workers(100) == 5 and agent_workers(7) == 7


def test_val_yaml_follows_config(data_env, world):
    p = Pipeline(finalize_config(load_config(CONFIGS / "scannet_main_method.yaml")))
    p.write_configs()
    idx = yaml.safe_load(p.val_yaml().read_text())["envs"][0]["seed_list"]
    # a restarted run with an edited env config validates with the new config, same subset
    p2 = Pipeline(finalize_config(load_config(CONFIGS / "scannet_main_method.yaml", ["env.config.success_criterion=no_submit"])))
    val = yaml.safe_load(p2.val_yaml().read_text())["envs"][0]
    assert val["config"]["success_criterion"] == "no_submit" and val["seed_list"] == idx
    saved = json.loads((p.exp / "configs" / "dev_subset_indices.json").read_text())
    assert saved["indices"] == idx and saved["dev_jsonl"] == str(p.cfg["data"]["dev_jsonl"])


# the ScanNet corpus: $SCANNET_CORPUS, default <repo>/data/scannet (tests that need it skip when absent)
SCANNET_DEV = (Path(os.environ.get("SCANNET_CORPUS") or Path(__file__).resolve().parents[5] / "data" / "scannet")
               / "interactive_view_planning_dev.jsonl")


def test_dev100_subset_file():
    """The repo's fixed dev subset: 100 unique ScanNet dev sample_ids = seeded shuffle, first 100."""
    from view_agent.train.graphrl.vgd.controller import dev_subset_from_file, seeded_subset

    spec = json.loads((CONFIGS / "scannet_dev100.json").read_text())
    assert spec["n"] == 100 and len(set(spec["sample_ids"])) == 100 and spec["source_rows"] == 378
    assert spec["row_indices"] == seeded_subset(378, 100, 0)
    if SCANNET_DEV.is_file():
        assert dev_subset_from_file(CONFIGS / "scannet_dev100.json", str(SCANNET_DEV)) == spec["row_indices"]


def test_default_config_uses_dev100(monkeypatch, tmp_path):
    if not SCANNET_DEV.is_file():
        pytest.skip("ScanNet corpus not available")
    monkeypatch.setenv("VGD_EXP_ROOT", str(tmp_path))
    monkeypatch.setenv("VGD_DEV_JSONL", str(SCANNET_DEV))
    p = Pipeline(finalize_config(load_config(CONFIGS / "scannet_main_method.yaml")))
    val = yaml.safe_load(p.val_yaml().read_text())["envs"][0]
    spec = json.loads((CONFIGS / "scannet_dev100.json").read_text())
    assert val["seed_list"] == spec["row_indices"] and val["n_envs"] == 100
    assert val["config"]["jsonl_path"] == str(SCANNET_DEV) and val["config"]["protocol"] == "paper"


def _fake_model(d: Path, tf_version: str, keys, processor_file: str):
    import torch
    from safetensors.torch import save_file

    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"model_type": "qwen2_5_vl", "transformers_version": tf_version}))
    (d / processor_file).write_text("{}")
    (d / "tokenizer.json").write_text("{}")
    save_file({k: torch.zeros(2) for k in keys}, str(d / "model.safetensors"))
    return d


def test_lf_bridge_for_transformers5_rl_checkpoint(tmp_path):
    keys = ["model.embed_tokens.weight", "visual.patch_embed.proj.weight"]
    base = _fake_model(tmp_path / "base", "4.57.1", keys, "preprocessor_config.json")
    rl = _fake_model(tmp_path / "rl", "5.8.1", keys, "processor_config.json")
    assert launch_sft.lf_model_dir(base, base, tmp_path / "o1") == base           # a 4.x save is used as is
    d = launch_sft.lf_model_dir(rl, base, tmp_path / "o2")
    assert d != rl and os.stat(d / "model.safetensors").st_ino == os.stat(rl / "model.safetensors").st_ino   # hard link
    assert not (d / "model.safetensors").is_symlink()                                 # a real file for node sync
    assert json.loads((d / "config.json").read_text())["transformers_version"] == "4.57.1"
    assert (d / "preprocessor_config.json").is_file() and not (d / "processor_config.json").exists()
    bad = _fake_model(tmp_path / "bad", "5.8.1", ["model.language_model.embed_tokens.weight"], "processor_config.json")
    with pytest.raises(RuntimeError):
        launch_sft.lf_model_dir(bad, base, tmp_path / "o3")


def test_stage_rl_removes_a_leftover_stop_file(data_env, world, monkeypatch, tmp_path):
    """A failed attempt's RL_FINISHED is deleted before the side processes start."""
    from view_agent.train.graphrl.vgd import controller

    p = Pipeline(finalize_config(load_config(CONFIGS / "scannet_main_method.yaml", ["rl.steps=1", "cluster.nnodes=1"])))
    p.write_configs()
    stage = p.exp / "iter_000" / "rl"
    stop = stage / "RL_FINISHED"
    stage.mkdir(parents=True)
    stop.touch()                                               # left by a failed attempt
    probe = stage / "side_saw_stop_file"
    fake = tmp_path / "rl.sh"
    fake.write_text(f"""#!/bin/bash
for i in $(seq 1 200); do [ -f {probe} ] && break; sleep 0.1; done   # 'RL' runs while the watcher is up
mkdir -p "$OUT/verl_checkpoints/global_step_1/actor/huggingface"
echo '{{}}' > "$OUT/verl_checkpoints/global_step_1/actor/huggingface/config.json"
echo 1 > "$OUT/verl_checkpoints/latest_checkpointed_iteration.txt"
""")
    monkeypatch.setattr(controller, "RL_SH", fake)
    side = [[sys.executable, "-c", f"import os; open({str(probe)!r}, 'w').write(str(os.path.exists({str(stop)!r})))"]]
    model = p.stage_rl(stage, str(p.cfg["model"]), dict(p.cfg["rl"]), p.train_yaml("iter0", False), save_best=False,
                       side=side, stop_file=stop)
    assert probe.read_text() == "False" and stop.exists()       # gone at start, touched again at the end
    assert model.endswith("global_step_1/actor/huggingface")


def test_reuse_iteration0_requires_one_round(data_env):
    """reuse_iteration0_from with more rounds would break graph accumulation."""
    with pytest.raises(ValueError, match="iterations: 1"):
        finalize_config(load_config(CONFIGS / "scannet_supervision_plus_both.yaml", ["schedule.reuse_iteration0_from=/x", "schedule.iterations=2"]))
    finalize_config(load_config(CONFIGS / "scannet_supervision_plus_both.yaml", ["schedule.reuse_iteration0_from=/x"]))


def test_best_step_selection_needs_aligned_freqs(data_env):
    with pytest.raises(ValueError, match="multiple of save_freq"):
        finalize_config(load_config(CONFIGS / "scannet_main_method.yaml", ["final_rl.test_freq=10", "final_rl.save_freq=20"]))


def test_random_graph(data_env):
    """300 fresh episodes per round, 1-3 actions per turn, a separate graph per round."""
    p = Pipeline(finalize_config(load_config(CONFIGS / "scannet_random_graph.yaml")))
    rc = p.cfg["distill"]["random_collect"]
    assert (rc["episodes_per_iter"], rc["min_actions"], rc["max_actions"]) == (300, 1, 3)
    assert p.graph_root(1).name == "graph_iter1" and p.graph_root(0) != p.graph_root(1)
    assert [d.name for d in p.graph_traj_dirs(2)] == ["random_iter2"]
    assert p.expected_episodes(1) == 300
    acc = Pipeline(finalize_config(load_config(CONFIGS / "scannet_random_graph.yaml", ["distill.accumulate=true"])))
    assert acc.graph_root(1).name == "graph" and len(acc.graph_traj_dirs(2)) == 3


def test_success_only_uses_its_own_success_graph(data_env):
    p = Pipeline(finalize_config(load_config(CONFIGS / "scannet_success_only.yaml")))
    assert p.graph_root(0).name == "graph_success" and p.cfg["distill"]["record_rl"] is True
    side = p.side_processes(0, p.exp / "iter_000" / "rl")
    assert "--success-only" in side[0] and str(p.graph_root(0)) in side[0]


def test_multi_node_sync_contract(data_env, monkeypatch, tmp_path):
    """2+ nodes: driver-node files a stage reads everywhere go through cluster.sync_cmd / MN_HELPER;
    without either (and no shared_storage declaration) the stage refuses to start."""
    p = Pipeline(finalize_config(load_config(CONFIGS / "scannet_main_method.yaml", ["cluster.nnodes=2"])))
    p.write_configs()
    monkeypatch.delenv("MN_HELPER", raising=False)
    with pytest.raises(RuntimeError, match="sync_cmd"):
        p.sync([p.exp / "configs"], "test")
    log = tmp_path / "synced.txt"
    p.cfg["cluster"]["sync_cmd"] = f"echo {{paths}} >> {log}"
    p.sync([p.exp / "configs", tmp_path / "missing"], "test")
    assert log.read_text().strip() == str(p.exp / "configs")                 # existing paths only
    p.cfg["cluster"].pop("sync_cmd")
    p.cfg["cluster"]["shared_storage"] = True
    p.sync([p.exp / "configs"], "test")                                     # declared shared: no-op
    one = Pipeline(finalize_config(load_config(CONFIGS / "scannet_main_method.yaml", ["cluster.nnodes=1"])))
    one.sync([one.exp], "test")                                             # single node: no-op


@pytest.mark.parametrize("config,allowed", [("scannet_main_method.yaml", False), ("scannet_traj_relabel.yaml", False),
                                            ("scannet_random_graph.yaml", False), ("scannet_success_only.yaml", True)])
def test_empty_sft_data_fails_unless_success_only(data_env, config, allowed):
    """An empty SFT dataset (e.g. a restore that lost graph images) must stop the run; only success-only
    distillation may legitimately have nothing to distill yet (no successful episode) and skip."""
    p = Pipeline(finalize_config(load_config(CONFIGS / config)))
    data = p.exp / "iter_001" / "sft_data"
    data.mkdir(parents=True)
    (data / "dataset_info.json").write_text("{}")
    if allowed:
        assert p.stage_sft(1, "/models/rl_iter1", data) == "/models/rl_iter1"
    else:
        with pytest.raises(RuntimeError, match="empty SFT data"):
            p.stage_sft(1, "/models/rl_iter1", data)
    override = Pipeline(finalize_config(load_config(CONFIGS / config, ["distill.allow_empty_sft=true"])))
    data2 = override.exp / "iter_002" / "sft_data"
    data2.mkdir(parents=True)
    (data2 / "dataset_info.json").write_text("{}")
    assert override.stage_sft(2, "/models/rl_iter2", data2) == "/models/rl_iter2"
