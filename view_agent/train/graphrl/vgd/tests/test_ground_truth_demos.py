"""The SFT -> RL baseline (variant ``ground_truth``): ground-truth demonstrations and the controller's round.

1. ``split_turns``: the turn structure of a demonstration.
2. A demonstration IS the concat-harness transcript of its responses (as ``test_prompt_golden`` checks for the graph
   demos): system prompt, reset observation, every per-turn observation, the image order and pixels.
3. On real training rows (skipped without the corpus): the first two messages are byte-identical to what the
   evaluation config's IVP env shows for the same row.
4. The controller: the round runs no RL (``iter_000/rl/DONE.json`` says so and names the start model), builds the
   data with ``graph_root=None`` and starts the SFT from the start model; the other variants' rounds are unchanged.
"""
import asyncio
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image

from view_agent.train.graphrl.vgd import controller
from view_agent.train.graphrl.vgd.controller import Pipeline, finalize_config, load_config
from view_agent.train.graphrl.vgd.conversation import (
    DEFAULT_ENV_CLASS, DEFAULT_ENV_CONFIG, EnvFactory, FrameServer, ResponseStyle, effective_env_config, import_object,
)
from view_agent.train.graphrl.vgd.ground_truth_demos import (
    DATASET_NAME, GroundTruthConfig, build_demos, build_ground_truth_dataset, read_rows, row_actions, split_turns,
)
from view_agent.train.graphrl.vgd.tests.synth import noise_image

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
REPO = Path(__file__).resolve().parents[5]
CORPUS = Path(os.environ.get("SCANNET_CORPUS", REPO / "data" / "scannet"))
NAMES = ["move_forward", "move_backward", "move_left", "move_right", "move_up", "move_down",
         "turn_left", "turn_right", "look_up", "look_down"]


# ---------------------------------------------------------------------------- 1. turn structure
@pytest.mark.parametrize("n", range(1, 21))
def test_split_turns(n):
    acts = [NAMES[i % len(NAMES)] for i in range(n)]
    groups = split_turns(acts)
    assert [a for g in groups for a in g] == acts                      # order kept, nothing lost
    assert len(groups) == min(n, 5)                                     # <= 5 move turns (the main method's paths)
    sizes = [len(g) for g in groups]
    assert max(sizes) - min(sizes) <= 1 and sizes == sorted(sizes, reverse=True) and max(sizes) <= 4
    assert len(groups) + 1 <= 10                                        # + the answer turn, within the budget


def test_split_turns_limits():
    assert split_turns(["turn_left"] * 10) == [("turn_left",) * 2] * 5
    assert [len(g) for g in split_turns(["turn_left"] * 7)] == [2, 2, 1, 1, 1]
    assert [len(g) for g in split_turns(["turn_left"] * 24)] == [4, 4, 4, 4, 4, 4]   # > 4 per turn would be an error
    with pytest.raises(ValueError):
        split_turns(["turn_left"] * 37)                                 # 10 move turns + answer > 10 turns


# ---------------------------------------------------------------------------- 2. = the harness transcript
def _render_pose(scene, pose, *_args):
    """The deterministic stand-in for the render service: one noise image per (scene, pose)."""
    return noise_image(f"{scene}/{np.round(np.asarray(pose, dtype=float), 4).tolist()}")


def _offline_env(jsonl):
    return EnvFactory().make(Path(jsonl), fallback=_render_pose)


def _text(content):
    if isinstance(content, str):
        return content
    return "".join(p["text"] if p.get("type") == "text" else "<image>" for p in content)


class _Client:
    def __init__(self, responses):
        self.responses, self.calls, self.images = list(responses), [], []

    async def create(self, messages, **kw):
        self.calls.append(copy.deepcopy([{k: v for k, v in m.items() if k != "images"} for m in messages]))
        self.images = [list(m.get("images") or []) for m in messages]
        return SimpleNamespace(text=self.responses.pop(0), call_id=len(self.calls),
                               usage=SimpleNamespace(response_tokens=0), is_empty=False, token_ids=None, tokenizer=None)

    def size(self, msgs):
        return 0

    def reward_call(self, call_id, reward):
        pass


def _run_harness(jsonl, responses, seed):
    """The training rollout path (VAGEN run_episode + concat harness) with the same stand-in renderer."""
    from vagen.envs import build_env
    from vagen.envs._common.adapter import GymEnvAdapter
    from vagen.harness import build_harness
    from vagen.rollout.runner import run_episode

    from view_agent.envs.scannet.scannet_ivp.env import ScanNetIVP

    cfg = {**DEFAULT_ENV_CONFIG, "jsonl_path": str(jsonl), "client_url": "http://unused.invalid"}
    wrapped = build_env(ScanNetIVP, cfg, max_turns=10)
    base = wrapped
    while not hasattr(base, "renderer") or type(base).__name__ == "TurnLimit":
        base = base.env
    base.renderer = FrameServer(base, fallback=_render_pose)
    client = _Client(responses)
    result = asyncio.run(run_episode(GymEnvAdapter(wrapped, "ScanNetIVP", {}), build_harness("concat"), client,
                                     seed=seed, max_turns=10))
    return client, result


def test_demo_equals_concat_harness_transcript(world):
    rows = read_rows(world.jsonl)
    convs, st, failures = asyncio.run(build_demos(lambda: _offline_env(world.jsonl), rows, ResponseStyle(),
                                                  GroundTruthConfig(concurrency=2)))
    assert not failures and st["built"] == len(rows) and all(c is not None for c in convs)
    for (idx, row), conv in zip(rows, convs):
        acts = row_actions(row)
        assert conv.meta["turn_sizes"] == [len(g) for g in split_turns(acts)] and conv.meta["n_actions"] == len(acts)
        responses = [m["content"] for m in conv.messages if m["role"] == "assistant"]
        assert responses[-1].startswith("<think>The current view matches the target view")   # the VGD template
        client, result = _run_harness(world.jsonl, responses, seed=idx)
        assert result.terminated and result.info.get("success") is True
        harness = client.calls[-1] + [{"role": "assistant", "content": responses[-1]}]
        assert [m["role"] for m in harness] == [m["role"] for m in conv.messages]
        assert [_text(m["content"]) for m in harness] == [m["content"] for m in conv.messages]
        h_imgs = [im for per_msg in client.images for im in per_msg]
        assert len(h_imgs) == len(conv.images) == 3 + len(split_turns(acts))
        for him, img in zip(h_imgs, conv.images):
            ref = img if isinstance(img, Image.Image) else Image.open(img).convert("RGB")
            assert np.array_equal(np.asarray(him.convert("RGB")), np.asarray(ref.convert("RGB")))


def test_dataset_files(world, tmp_path, monkeypatch):
    monkeypatch.setenv("VGD_EXP_ROOT", str(tmp_path / "exps"))
    monkeypatch.setenv("VGD_TRAIN_JSONL", str(world.jsonl))
    monkeypatch.setenv("VGD_DEV_JSONL", str(world.jsonl))
    monkeypatch.setenv("VGD_CLIENT_URL", "https://localhost:8813")
    cfg = finalize_config(load_config(CONFIGS / "scannet_ground_truth_sft_rl.yaml"))
    out = tmp_path / "sft_data"
    st = build_ground_truth_dataset(cfg, out, make_env=lambda: _offline_env(world.jsonl))
    assert st["rows"] == st["demonstrations"] == len(world.rows) and st["failed"] == 0
    info = json.loads((out / "dataset_info.json").read_text())
    assert list(info) == [DATASET_NAME]
    data = json.loads((out / f"{DATASET_NAME}.json").read_text())
    assert len(data) == len(world.rows)
    for r in data:
        assert sum(m["content"].count("<image>") for m in r["messages"]) == len(r["images"])
        assert all((out / p).is_file() for p in r["images"])
    with pytest.raises(ValueError):                                   # planning demonstrations only
        build_ground_truth_dataset({**cfg, "distill": {**cfg["distill"], "generators": ["planning", "view_diff"]}}, out)


# ---------------------------------------------------------------------------- 3. first turn = the evaluation's
def _eval_ivp_env_config():
    spec = yaml.safe_load((REPO / "view_agent" / "eval" / "configs" / "scannet_test.yaml").read_text())
    env = next(e for e in spec["envs"] if e["name"] == "ScanNetIVP")
    return {k: v for k, v in env["config"].items() if k not in ("jsonl_path", "client_url")}


@pytest.mark.skipif(not (CORPUS / "interactive_view_planning_train.jsonl").is_file(),
                    reason="needs the ScanNet corpus (SCANNET_CORPUS)")
def test_first_turn_equals_evaluation_prompt(tmp_path, monkeypatch):
    jsonl = CORPUS / "interactive_view_planning_train.jsonl"
    monkeypatch.setenv("VGD_EXP_ROOT", str(tmp_path / "exps"))
    monkeypatch.setenv("VGD_TRAIN_JSONL", str(jsonl))
    monkeypatch.setenv("VGD_DEV_JSONL", str(CORPUS / "interactive_view_planning_dev.jsonl"))
    monkeypatch.setenv("VGD_CLIENT_URL", "https://localhost:8813")
    cfg = finalize_config(load_config(CONFIGS / "scannet_ground_truth_sft_rl.yaml"))
    rows = read_rows(jsonl)
    picked = [rows[i] for i in np.linspace(0, len(rows) - 1, 12).astype(int)]
    convs, _st, failures = asyncio.run(build_demos(lambda: EnvFactory(cfg["env"]["class"], cfg["env"]["config"])
                                                   .make(jsonl, fallback=_render_pose), picked, ResponseStyle(),
                                                   GroundTruthConfig(concurrency=4)))
    assert not failures
    ev = EnvFactory(DEFAULT_ENV_CLASS, _eval_ivp_env_config()).make(jsonl)

    async def first(idx):
        obs, _ = await ev.reset(idx)
        return (await ev.system_prompt())["obs_str"], obs["obs_str"]

    for (idx, _row), conv in zip(picked, convs):
        system, reset = asyncio.run(first(idx))
        assert conv.messages[0]["content"] == system and conv.messages[1]["content"] == reset


# ---------------------------------------------------------------------------- 4. the controller
@pytest.fixture
def data_env(world, tmp_path, monkeypatch):
    monkeypatch.setenv("VGD_EXP_ROOT", str(tmp_path / "exps"))
    monkeypatch.setenv("VGD_TRAIN_JSONL", str(world.jsonl))
    monkeypatch.setenv("VGD_DEV_JSONL", str(world.jsonl))
    monkeypatch.setenv("VGD_CLIENT_URL", "https://localhost:8813")
    monkeypatch.setenv("VGD_DEV_SUBSET_FILE", "")
    return tmp_path


def test_config(data_env):
    cfg = finalize_config(load_config(CONFIGS / "scannet_ground_truth_sft_rl.yaml"))
    main = finalize_config(load_config(CONFIGS / "scannet_main_method.yaml"))
    assert cfg["variant"] == "ground_truth" and cfg["distill"]["generators"] == ["planning"]
    assert cfg["schedule"] == {**main["schedule"], "iterations": 1} and cfg["distill"]["record_rl"] is False
    for k in ("rl", "final_rl", "sft", "env", "model", "cluster"):      # Table 17 / 18, the env, the final RL: as main
        assert cfg[k] == main[k], k
    assert effective_env_config(cfg["env"]["config"])["max_actions_per_turn"] == 4
    for bad in (["schedule.iterations=2"], ["schedule.iterations=0"], ["schedule.reuse_iteration0_from=/x"]):
        with pytest.raises(ValueError):
            finalize_config(load_config(CONFIGS / "scannet_ground_truth_sft_rl.yaml", bad))


def _record_stages(monkeypatch, calls):
    def rl(self, stage, model, rl, train, save_best, side=(), stop_file=None):
        calls.append(("rl", stage.relative_to(self.exp).as_posix(), str(model)))
        return str(stage / "out_model")

    def graph(self, k):
        calls.append(("graph", k))
        return {"snapshot": str(self.exp / "graph" / "snapshots" / f"iter{k}")}

    def data(self, k, graph_root, traj_dirs):
        calls.append(("sft_data", k, None if graph_root is None else "graph", len(traj_dirs)))
        return self.exp / f"iter_{k:03d}" / "sft_data"

    def sft(self, k, model, data):
        calls.append(("sft", k, str(model)))
        return str(self.exp / f"iter_{k:03d}" / "sft" / "best")

    monkeypatch.setattr(Pipeline, "stage_rl", rl)
    monkeypatch.setattr(Pipeline, "stage_graph", graph)
    monkeypatch.setattr(Pipeline, "stage_data", data)
    monkeypatch.setattr(Pipeline, "stage_sft", sft)
    monkeypatch.setattr(controller, "check_output_head", lambda m: None)


def test_controller_round_without_rl(data_env, monkeypatch):
    calls = []
    _record_stages(monkeypatch, calls)
    p = Pipeline(finalize_config(load_config(CONFIGS / "scannet_ground_truth_sft_rl.yaml")))
    start = str(p.cfg["model"])
    final = p.run()
    assert calls == [("sft_data", 0, None, 0), ("sft", 0, start),
                     ("rl", "final_rl", str(p.exp / "iter_000" / "sft" / "best"))]
    done = json.loads((p.exp / "iter_000" / "rl" / "DONE.json").read_text())
    assert done["model"] == start and "skipped" in done and "no RL stage ran" in done["skipped"]
    assert final == str(p.exp / "final_rl" / "out_model")
    calls.clear()
    p.run()                                                     # a resumed run keeps the skipped stage as it is
    assert json.loads((p.exp / "iter_000" / "rl" / "DONE.json").read_text())["finished"] == done["finished"]


@pytest.mark.parametrize("name,rounds", [("scannet_main_method", 3), ("scannet_traj_relabel", 3), ("scannet_direct_ppo", 0)])
def test_controller_rounds_of_other_variants_unchanged(data_env, monkeypatch, name, rounds):
    calls = []
    _record_stages(monkeypatch, calls)
    p = Pipeline(finalize_config(load_config(CONFIGS / f"{name}.yaml")))
    p.run()
    want, model = [], str(p.cfg["model"])
    for k in range(rounds):
        want += [("rl", f"iter_{k:03d}/rl", model), ("graph", k), ("sft_data", k, "graph", k + 1)]
        want.append(("sft", k, str(p.exp / f"iter_{k:03d}" / "rl" / "out_model")))
        model = str(p.exp / f"iter_{k:03d}" / "sft" / "best")
    want.append(("rl", "final_rl", model))
    assert calls == want
    assert not any((p.exp / f"iter_{k:03d}" / "rl" / "DONE.json").exists() for k in range(rounds))
