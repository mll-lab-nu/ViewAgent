"""Plateau early stop of the final RL stage (final_rl.plateau_patience_steps) and the W&B project override."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from view_agent.train.graphrl.vgd.ckpt_keeper import EARLY_STOP_FILE, Keeper, plateau, stage_config
from view_agent.train.graphrl.vgd.controller import Pipeline, deep_merge, finalize_config, load_config
from view_agent.train.graphrl.vgd.tests.test_ckpt_keeper import _ckpt, _val

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
EARLY_RUN = Path(__file__).resolve().parents[1] / "launch" / "early_stop_run.sh"


def _scores(seq):
    return {str(s): {"success": v, "reward": v} for s, v in seq}


def test_plateau_rule():
    assert plateau(_scores([(0, 0.02), (20, 0.03)]), None) is None          # off
    assert plateau(_scores([(0, 0.02), (20, 0.03)]), 0) is None
    seq = [(0, 0.02), (20, 0.05), (40, 0.05), (60, 0.04)]                  # best first reached at 20; ties do not count
    assert plateau(_scores(seq), 60) is None                               # 60 - 20 = 40 < 60
    d = plateau(_scores(seq + [(80, 0.05)]), 60)
    assert d and d["best_step"] == 20 and d["last_validated_step"] == 80 and d["stop_after_step"] == 80
    assert plateau(_scores(seq + [(80, 0.06)]), 60) is None                # a strict improvement resets the clock
    d0 = plateau(_scores([(0, 0.10), (20, 0.05), (40, 0.08)]), 40)        # the input model (step 0) is the best
    assert d0 and d0["best_step"] == 0 and d0["stop_after_step"] == 40
    rew = {"0": {"success": 0.1, "reward": 0.2}, "20": {"success": 0.1, "reward": 0.3}, "40": {"success": 0.2, "reward": 0.25}}
    assert plateau(rew, 20, "success") is None and plateau(rew, 20, "reward")["best_step"] == 20


def test_keeper_requests_early_stop_and_keeps_the_best(tmp_path):
    st = tmp_path / "final_rl"
    _val(st, 0, [0, 0, 0, 1])                      # 0.25
    _val(st, 20, [1, 1, 0, 0])                     # 0.50: best
    _ckpt(st, 20, latest=20)
    k = Keeper(st, "/models/sft", plateau_patience_steps=40)
    k.poll()
    assert k.check_early_stop() is None and not (st / EARLY_STOP_FILE).exists()
    _val(st, 40, [1, 0, 0, 0])
    _ckpt(st, 40, latest=40)
    k.poll()
    assert k.check_early_stop() is None            # 40 - 20 < 40
    _val(st, 60, [1, 1, 0, 0], [1.1, 1.1, 0.6, 0.6])   # equal success, higher reward: kept, but no improvement of success
    _ckpt(st, 60, latest=60)
    best = k.poll()
    req = k.check_early_stop()
    on_disk = json.loads((st / EARLY_STOP_FILE).read_text())
    assert req["stop_after_step"] == 60 and on_disk["best_step"] == 20 and on_disk["patience_steps"] == 40
    assert best["step"] == 60                      # the keeper's selection is unchanged (success tie -> higher reward)
    assert Keeper(st, "/models/sft", plateau_patience_steps=None).check_early_stop() is None   # off without the setting


def test_keeper_cli_reads_stage_config(tmp_path):
    """An already-running controller starts the keeper without the flag: <stage>/keeper_config.json applies."""
    st = tmp_path / "final_rl"
    for step, succ in ((0, [1, 0]), (20, [0, 0]), (40, [1, 0])):
        _val(st, step, succ)
        if step:
            _ckpt(st, step, latest=step)
    assert stage_config(st) == {}
    (st / "keeper_config.json").write_text(json.dumps({"plateau_patience_steps": 40}))
    stop = st / "RL_FINISHED"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    p = subprocess.Popen([sys.executable, "-m", "view_agent.train.graphrl.vgd.ckpt_keeper", "--stage", str(st), "--input-model",
                          "/models/sft", "--watch", "--stop-file", str(stop), "--interval", "0.2"], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for _ in range(100):
        if (st / EARLY_STOP_FILE).exists():
            break
        time.sleep(0.1)
    stop.touch()
    out, _ = p.communicate(timeout=60)
    assert p.returncode == 0, out
    req = json.loads((st / EARLY_STOP_FILE).read_text())
    assert req["best_step"] == 0 and req["stop_after_step"] == 40 and "plateau early stop: 40 steps" in out


def _run_early(tmp_path, trainer: str, **env):
    req, track, log = tmp_path / "EARLY_STOP.json", tmp_path / "latest.txt", tmp_path / "run.log"
    e = dict(os.environ, EARLY_STOP_POLL_S="1", EARLY_STOP_GRACE_S="2", EARLY_STOP_CKPT_WAIT_S="30", **env)
    p = subprocess.Popen(["bash", str(EARLY_RUN), str(req), str(track), str(log), "--", "bash", "-c", trainer], env=e,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p, req, track, log


def test_early_stop_run_passes_the_exit_code_through(tmp_path):
    p, _, _, log = _run_early(tmp_path, "echo trainer-output; exit 3")
    out, _ = p.communicate(timeout=60)
    assert p.returncode == 3 and "trainer-output" in out and "trainer-output" in log.read_text()


def test_early_stop_run_stops_after_the_requested_checkpoint(tmp_path):
    pidf = tmp_path / "grandchild.pid"
    p, req, track, log = _run_early(tmp_path, f"sleep 300 & echo $! > {pidf}; echo up; wait")
    for _ in range(50):
        if pidf.exists() and pidf.read_text().strip():
            break
        time.sleep(0.1)
    track.write_text("40")
    req.write_text(json.dumps({"reason": "plateau", "stop_after_step": 60}))
    time.sleep(3)
    assert p.poll() is None                        # waits for step 60's checkpoint
    track.write_text("60")
    out, _ = p.communicate(timeout=60)
    assert p.returncode == 0, out
    assert "early stop requested" in log.read_text() and "early stop done" in log.read_text()
    gc = int(pidf.read_text())
    time.sleep(0.5)
    assert not Path(f"/proc/{gc}").exists() or "zombie" in Path(f"/proc/{gc}/status").read_text().lower()


@pytest.fixture
def cfg_env(world, tmp_path, monkeypatch):
    monkeypatch.setenv("VGD_EXP_ROOT", str(tmp_path / "exps"))
    monkeypatch.setenv("VGD_TRAIN_JSONL", str(world.jsonl))
    monkeypatch.setenv("VGD_DEV_JSONL", str(world.jsonl))
    monkeypatch.setenv("VGD_CLIENT_URL", "https://localhost:8813")
    monkeypatch.setenv("VGD_DEV_SUBSET_FILE", "")
    monkeypatch.delenv("VGD_WANDB_PROJECT", raising=False)
    return tmp_path


def test_controller_applies_plateau_to_the_final_stage_only(cfg_env):
    p = Pipeline(finalize_config(load_config(CONFIGS / "scannet_main_method.yaml", ["cluster.nnodes=1"])))
    fr = deep_merge(p.cfg["rl"], p.cfg["final_rl"])
    assert fr["plateau_patience_steps"] == 200 and fr["steps"] == 1000
    cmd = p.keeper_cmd(p.exp / "final_rl", "/m", fr, p.exp / "final_rl" / "RL_FINISHED")
    assert cmd[cmd.index("--plateau-patience-steps") + 1] == "200" and cmd[cmd.index("--metric") + 1] == "success"
    assert "plateau_patience_steps" not in p.cfg["rl"] and p.cfg["rl"]["steps"] == 60     # rounds: fixed 60 steps
    off = Pipeline(finalize_config(load_config(CONFIGS / "scannet_main_method.yaml", ["final_rl.plateau_patience_steps=null"])))
    fr_off = deep_merge(off.cfg["rl"], off.cfg["final_rl"])
    assert "--plateau-patience-steps" not in off.keeper_cmd(off.exp / "final_rl", "/m", fr_off, off.exp / "x")
    with pytest.raises(ValueError, match="save_best"):
        finalize_config(load_config(CONFIGS / "scannet_main_method.yaml", ["final_rl.save_best=false"]))


def test_wandb_project_from_env(cfg_env, monkeypatch):
    p = Pipeline(finalize_config(load_config(CONFIGS / "scannet_main_method.yaml")))
    assert p.wandb_project() is None                                      # rl.sh then uses "vgd" (unchanged)
    local = Pipeline(finalize_config(load_config(CONFIGS / "scannet_main_method_local.yaml")))
    assert local.wandb_project() is None
    monkeypatch.setenv("VGD_WANDB_PROJECT", "viewagent-runs")             # as a cluster launcher exports it
    assert p.wandb_project() == "viewagent-runs" and local.wandb_project() == "viewagent-runs"
