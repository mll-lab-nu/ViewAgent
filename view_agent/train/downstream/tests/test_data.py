"""Data conversion of the downstream runs: held-out slices of the train splits and the env-spec yamls."""
from __future__ import annotations

import asyncio
import json
from collections import Counter

import pytest
import yaml

from view_agent.envs.mindcube.env import MindCube
from view_agent.envs.scannet.scannet_p2v.env import ScanNetP2V
from view_agent.envs.scannet.scannet_v2p.env import ScanNetV2P
from view_agent.train.downstream import env_yamls, splits


def _write_split(tmp_path, split, name="split.json"):
    p = tmp_path / name
    p.write_text(json.dumps(split))
    return p


def test_draw_units_is_deterministic_and_reaches_the_target():
    rows = {f"s{i}": 3 + i % 4 for i in range(30)}
    a, b = splits.draw_units(rows, 20, seed=0), splits.draw_units(rows, 20, seed=0)
    assert a == b == sorted(a)
    assert sum(rows[u] for u in a) >= 20 and sum(rows[u] for u in a[:-1]) < 20 + max(rows.values())
    assert splits.draw_units(rows, 20, seed=1) != a
    assert splits.draw_units(rows, 0, seed=0) == []


def test_p2v_v2p_split_is_scene_disjoint(scannet, tmp_path):
    split = splits.draw_p2v_v2p(scannet, target_rows=6, seed=0)
    assert split["unit"] == "scene_id" and split["rows_per_file"] == {"val": 10, "train": 10}   # 5 rows per scene
    rows = splits.read_rows(scannet / splits.P2V_TRAIN)
    tr, va = splits.partition(rows, split["heldout_units"], splits.scene_unit)
    assert sorted(tr + va) == list(range(len(rows))) and not set(tr) & set(va)
    assert not {rows[i]["scene_id"] for i in tr} & {rows[i]["scene_id"] for i in va}
    assert splits.load_split(_write_split(tmp_path, split), scannet)["heldout_units"] == split["heldout_units"]


def test_split_refuses_another_source_file(scannet, tmp_path):
    p = _write_split(tmp_path, splits.draw_p2v_v2p(scannet, target_rows=6))
    with open(scannet / splits.P2V_TRAIN, "a") as fh:
        fh.write(json.dumps({"scene_id": "scene0009_00", "sample_id": "x", "gt_answer": "A", "image_path": [],
                             "prompt": ""}) + "\n")
    with pytest.raises(ValueError, match="sha256"):
        splits.load_split(p, scannet)


def test_p2v_v2p_must_be_parallel(scannet):
    rows = splits.read_rows(scannet / splits.V2P_TRAIN)
    rows[3]["sample_id"] = "other"
    (scannet / splits.V2P_TRAIN).write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="not parallel"):
        splits.draw_p2v_v2p(scannet, target_rows=6)


def test_mindcube_split_is_group_disjoint_and_stratified(mindcube):
    split = splits.draw_mindcube(mindcube, target_rows=8, seed=0)
    rows = splits.read_rows(mindcube / splits.MINDCUBE_TRAIN)
    tr, va = splits.partition(rows, split["heldout_units"], splits.image_group_unit)
    assert sorted(tr + va) == list(range(len(rows)))
    assert not {splits.image_group_unit(rows[i]) for i in tr} & {splits.image_group_unit(rows[i]) for i in va}
    settings = Counter(splits.setting_of_group(u) for u in split["heldout_units"])
    assert set(settings) == {"among", "around", "rotation"}               # every setting is represented
    assert split["rows_per_file"]["val"] == len(va) and sum(split["val_rows_by_setting"].values()) == len(va)


def test_committed_splits_are_well_formed():
    for name, unit, n_val in (("scannet_p2v_v2p.json", "scene_id", 300), ("mindcube.json", "image_group", 530)):
        s = json.loads((splits.SPLIT_DIR / name).read_text())
        assert s["unit"] == unit and s["rows_per_file"]["val"] == n_val and s["seed"] == 0
        assert s["heldout_units"] == sorted(set(s["heldout_units"])) and s["sources"]


def test_env_yamls_p2v_v2p(scannet, tmp_path):
    split = splits.draw_p2v_v2p(scannet, target_rows=6, seed=0)
    out = env_yamls.write_yamls("p2v_v2p", scannet, tmp_path / "out", _write_split(tmp_path, split))
    tr, va = yaml.safe_load(open(out["train"])), yaml.safe_load(open(out["val"]))
    assert [e["name"] for e in tr["envs"]] == ["ScanNetP2V", "ScanNetV2P"] == [e["name"] for e in va["envs"]]
    assert out["rows"] == {"p2v": {"train": 10, "val": 10, "file_rows": 20}, "v2p": {"train": 10, "val": 10, "file_rows": 20}}
    n = 20
    for e in tr["envs"] + va["envs"]:
        assert e["max_turns"] == 1 and e["response_length_per_turn"] == 2048 and e["stop_strings"] == []
        assert e["n_envs"] == len(e["seed_list"])
        c = e["config"]
        assert (c["format"], c["image_size"], c["is_snap_every_step"]) == ("action_legacy", [256, 256], False)
        assert (c["format_reward"], c["answer_reward"]) == (0.1, 0.9)
    p2v_va, v2p_va = va["envs"][0]["seed_list"], va["envs"][1]["seed_list"]
    assert [s % n for s in v2p_va] == p2v_va and min(v2p_va) >= 1000 * n     # same pairs, distinct seeds
    held = set(split["heldout_units"])
    rows = splits.read_rows(scannet / splits.P2V_TRAIN)
    assert all(rows[s]["scene_id"] in held for s in p2v_va)
    assert not any(rows[s % n]["scene_id"] in held for e in tr["envs"] for s in e["seed_list"])
    # the env reads exactly the intended row for an offset seed
    v2p = ScanNetV2P(va["envs"][1]["config"])
    _, info = asyncio.run(v2p.reset(v2p_va[0]))
    assert info["jsonl_idx"] == p2v_va[0] and info["sample_id"] == rows[p2v_va[0]]["sample_id"]
    p2v = ScanNetP2V(va["envs"][0]["config"])
    obs, info = asyncio.run(p2v.reset(p2v_va[0]))
    assert len(obs["multi_modal_input"]["<image>"]) == 6 and obs["obs_str"].count("<image>") == 6


def test_env_yamls_mindcube(mindcube, tmp_path):
    split = splits.draw_mindcube(mindcube, target_rows=8, seed=0)
    out = env_yamls.write_yamls("mindcube", mindcube, tmp_path / "out", _write_split(tmp_path, split))
    tr, va = yaml.safe_load(open(out["train"])), yaml.safe_load(open(out["val"]))
    (t,), (v,) = tr["envs"], va["envs"]
    assert t["name"] == v["name"] == "MindCube" and t["data_source"] == "mindcube"
    assert sorted(t["seed_list"] + v["seed_list"]) == list(range(out["rows"]["mindcube"]["file_rows"]))
    c = t["config"]
    assert (c["format"], c["image_size"], c["format_reward"], c["answer_reward"]) == ("eval_mode", [512, 512], 0.2, 0.8)
    assert c["dataset_root"] == str(mindcube.resolve()) and c["jsonl_path"].endswith("raw/MindCube_train.jsonl")
    env = MindCube(c)
    obs, info = asyncio.run(env.reset(v["seed_list"][0]))
    assert info["jsonl_idx"] == v["seed_list"][0] and obs["obs_str"].startswith("[Question]\n<image>")


def test_vagen_reads_the_yamls(scannet, mindcube, tmp_path):
    from vagen.training.dataset import load_envspecs

    a = env_yamls.write_yamls("p2v_v2p", scannet, tmp_path / "a",
                              _write_split(tmp_path, splits.draw_p2v_v2p(scannet, target_rows=6), "a.json"))
    b = env_yamls.write_yamls("mindcube", mindcube, tmp_path / "b",
                              _write_split(tmp_path, splits.draw_mindcube(mindcube, target_rows=8), "b.json"))
    for f in (a["train"], a["val"], b["train"], b["val"]):
        for s in load_envspecs(f).specs:
            assert s.max_turns == 1 and s.stop_strings == [] and len(s.seed_list) == s.n_envs > 0


def test_mindcube_eval_config_keeps_greedy_sampling(monkeypatch):
    """No per-env chat_config: eval_data_parallel.sh's repetition_penalty override reaches every MindCube request."""
    from pathlib import Path

    from omegaconf import OmegaConf
    from vagen.evaluation.cli import _load_config, _parse_env_specs

    import view_agent

    cfg = Path(view_agent.__file__).parent / "eval" / "configs" / "mindcube_test.yaml"
    raw = yaml.safe_load(cfg.read_text())
    (e,) = raw["envs"]
    assert "chat_config" not in e and raw["default_chat_config"] == {"max_tokens": 2048}
    assert (e["name"], e["n_envs"], e["seed"], e["max_turns"]) == ("MindCube", 1050, [1, 1050, 1], 1)
    assert e["config"]["jsonl_path"] == "${corpus}/raw/MindCube_tinybench.jsonl"
    monkeypatch.setenv("VIEWAGENT_ROOT", "/tmp")
    monkeypatch.setenv("MINDCUBE_ROOT", "/tmp/mc")
    c = OmegaConf.to_container(_load_config(str(cfg), ["+default_chat_config.repetition_penalty=1.0"]), resolve=True)
    (spec,) = _parse_env_specs(c)
    cc = spec.chat_config
    assert (cc["temperature"], cc["top_p"], cc["max_tokens"], cc["repetition_penalty"]) == (0.0, 1.0, 2048, 1.0)
