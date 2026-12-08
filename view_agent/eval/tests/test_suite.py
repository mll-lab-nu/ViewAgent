"""Pure parts of the suite runner: task expansion, GPU placement, job configs, tag suffix."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

from view_agent.eval import services, suite


def test_expand_tasks_corpus_and_ids_in_canonical_order():
    assert suite.expand_tasks(["ai2thor_ivp", "scannet"]) == ["scannet_p2v", "scannet_v2p", "scannet_ivp", "ai2thor_ivp"]
    with pytest.raises(ValueError):
        suite.expand_tasks(["mindcube"])


def test_plan_gpus_balances_three_services_over_eight_gpus():
    workers = {"scannet": 29, "ai2thor": 18, "habitat_gs": 16}
    plan = services.plan_gpus(workers, list(range(8)))
    assert plan[("scannet", 0)][0] == 0 and plan[("ai2thor", 0)][0] == 29 % 8 and plan[("habitat_gs", 0)][0] == (29 + 18) % 8
    load = services.per_gpu_load(workers, plan)
    assert sum(load.values()) == 63 and max(load.values()) - min(load.values()) <= 1


def test_replica_presets_place_every_instance_and_ports_never_collide():
    workers = {"scannet": 29, "ai2thor": 18, "habitat_gs": 16}
    for preset, total in (("api", 4 * 29 + 4 * 18 + 3 * 16), ("local", 2 * 63)):
        reps = services.resolve_replicas(preset)
        plan = services.plan_gpus(workers, list(range(8)), reps)
        load = services.per_gpu_load(workers, plan)
        assert sum(load.values()) == total and max(load.values()) - min(load.values()) <= 1
        ports = [services.instance_port(c, i) for (c, i) in plan]
        assert len(ports) == len(set(ports))
    # a partial request fills the rest in at one replica each, over every corpus
    # services knows about -- including the renderer-ablation one
    assert services.resolve_replicas({"ai2thor": 6}) == {**{c: 1 for c in services.CORPORA}, "ai2thor": 6}
    assert services.resolve_replicas(None) == {c: 1 for c in services.CORPORA}


def test_build_job_configs_filters_tasks_and_applies_limit(tmp_path):
    out = suite.build_job_configs("scannet", ["scannet_p2v", "scannet_ivp"], tmp_path, limit=7)
    assert [p.name for p in out] == ["scannet_mcq.yaml", "scannet_ivp.yaml"]
    mcq = yaml.safe_load(out[0].read_text())
    assert [e["tag_id"] for e in mcq["envs"]] == ["scannet_p2v"]
    assert mcq["envs"][0]["n_envs"] == 7 and mcq["envs"][0]["seed"] == [1, 7, 1]
    assert all(os.path.isabs(d) for d in mcq["defaults"])
    ivp = yaml.safe_load(out[1].read_text())
    assert ivp["envs"][0]["harness"] == "concat"
    assert ivp["envs"][0]["config"]["format"] == "action_legacy"


def test_load_suite_local_mode_and_limit_suffix(tmp_path):
    cfg = tmp_path / "s.yaml"
    cfg.write_text(yaml.safe_dump({
        "mode": "local", "tasks": ["ai2thor"], "serve": {"data_parallel": 8},
        "models": [{"path": "/ckpt/step_200", "name": "m1", "serve": {"tensor_parallel": 2}}, "/ckpt/other"],
    }))
    s = suite.load_suite(cfg, limit=10)
    assert [m.tag for m in s.models] == ["m1_limit10", "other_limit10"]
    assert s.models[0].path == "/ckpt/step_200" and s.models[0].serve == {"tensor_parallel": 2}
    assert s.corpora == ["ai2thor"] and s.needs_services()
    ov = suite.model_overrides(s, s.models[0], "http://127.0.0.1:8311/v1")
    assert "backends.openrouter.model=m1" in ov and "default_chat_config.extra_body=null" in ov
    assert "backends.openrouter.base_url=http://127.0.0.1:8311/v1" in ov


def test_load_suite_api_mode_cli_models_replace_yaml(tmp_path):
    cfg = tmp_path / "s.yaml"
    cfg.write_text(yaml.safe_dump({"mode": "api", "models": [{"model": "a/b"}]}))
    s = suite.load_suite(cfg, models=["openai/gpt-5.4"], tasks=["habitat_gs_p2v"])
    assert [m.tag for m in s.models] == ["openai_gpt-5.4"]
    assert s.tasks == ["habitat_gs_p2v"] and not s.needs_services()


def test_instance_ports_and_public_urls(monkeypatch):
    ports = {"scannet": [8080, 8086, 6006], "ai2thor": [1111]}
    assert services.instance_port("scannet", 1, ports) == 8086
    assert services.instance_port("ai2thor", 1, ports) == services.SPECS["ai2thor"].port + 10   # past the list: default scheme
    assert services.public_url(8080, None) is None
    assert services.public_url(8080, {"host": "http://1.2.3.4", "port_map": {8080: 41703}}) == "http://1.2.3.4:41703"
    assert services.public_url(9999, {"host": "http://1.2.3.4", "port_map": {}}) == "http://1.2.3.4:9999"
    monkeypatch.setenv("RENDER_PUBLIC_HOST", "http://203.0.113.140")
    monkeypatch.setenv("RENDER_PORT_MAP", "8080:41703")
    assert services.public_url(8080, "env") == "http://203.0.113.140:41703"
    # a port the host does not forward is reachable as itself
    assert services.public_url(8767, "env") == "http://203.0.113.140:8767"
    monkeypatch.delenv("RENDER_PUBLIC_HOST")
    with pytest.raises(RuntimeError, match="RENDER_PUBLIC_HOST"):
        services.public_url(8080, "env")



def test_thinking_budget_becomes_a_sglang_logit_processor_request(tmp_path, monkeypatch):
    from vagen.evaluation.cli import _load_config

    monkeypatch.setattr(suite, "thinking_budget_processor", lambda serve: '{"callable": "80049a"}')
    cfg = tmp_path / "s.yaml"
    cfg.write_text(yaml.safe_dump({"mode": "local", "tasks": ["ai2thor"], "serve": {"thinking_budget": 1024},
                                   "models": [{"path": "/ckpt/a", "name": "a"}]}))
    s = suite.load_suite(cfg)
    ov = suite.model_overrides(s, s.models[0], "http://127.0.0.1:8311/v1")
    budget = [o for o in ov if o.startswith("default_chat_config.extra_body={")]
    assert len(budget) == 1 and ov.index(budget[0]) > ov.index("default_chat_config.extra_body=null")
    base = str(Path(suite.__file__).resolve().parent / "configs" / "suite" / "ai2thor_test.yaml")
    loaded = _load_config(base, [o for o in ov if not o.startswith("backends.openrouter.model=")])
    body = dict(loaded.default_chat_config.extra_body)
    assert body["custom_logit_processor"] == '{"callable": "80049a"}'
    assert dict(body["custom_params"]) == {"thinking_budget": 1024}
    # without a budget nothing is added
    s.serve = {}
    assert not [o for o in suite.model_overrides(s, s.models[0], "http://x/v1") if o.startswith("default_chat_config.extra_body={")]



def test_plan_does_not_need_sglang_and_a_real_run_explains_what_is_missing(tmp_path, monkeypatch):
    cfg = tmp_path / "s.yaml"
    cfg.write_text(yaml.safe_dump({"mode": "local", "tasks": ["ai2thor"],
                                   "serve": {"thinking_budget": 512, "python": "/nonexistent/python"},
                                   "models": [{"path": "/ckpt/a", "name": "a"}]}))
    monkeypatch.delenv("SGLANG_PY", raising=False)
    s = suite.load_suite(cfg)
    ov = suite.model_overrides(s, s.models[0], "http://x/v1", resolve=False)
    body = [o for o in ov if o.startswith("default_chat_config.extra_body={")]
    assert body and "Qwen3ThinkingBudgetLogitProcessor.to_str()" in body[0] and '"thinking_budget": 512' in body[0]
    with pytest.raises((RuntimeError, OSError)):
        suite.model_overrides(s, s.models[0], "http://x/v1")
