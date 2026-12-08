"""Best dev-subset checkpoint selection next to an RL stage (ckpt_keeper)."""
import json
import os
import time
from pathlib import Path

from view_agent.train.graphrl.vgd.ckpt_keeper import Keeper, score_validation


def _val(stage: Path, step: int, success, reward=None, seeds=None):
    d = stage / "validation"
    d.mkdir(parents=True, exist_ok=True)
    seeds = seeds or list(range(len(success)))
    with open(d / f"{step}.jsonl", "w") as fh:
        for s, r, e in zip(success, reward or success, seeds):
            fh.write(json.dumps({"traj_success": s, "reward": r, "env_seed": e, "step": step}) + "\n")
    old = time.time() - 60
    os.utime(d / f"{step}.jsonl", (old, old))


def _ckpt(stage: Path, step: int, latest: int):
    hf = stage / "verl_checkpoints" / f"global_step_{step}" / "actor" / "huggingface"
    hf.mkdir(parents=True, exist_ok=True)
    (hf / "config.json").write_text(json.dumps({"step": step}))
    (hf / "model.safetensors").write_bytes(b"w" * 16 + bytes([step]))
    (stage / "verl_checkpoints" / "latest_checkpointed_iteration.txt").write_text(str(latest))
    return hf


def test_score_dedups_padded_seeds(tmp_path):
    _val(tmp_path, 3, [1.0, 0.0, 0.0, 1.0], [1.1, 0.1, 0.1, 1.1], seeds=[7, 8, 9, 7])
    sc = score_validation(tmp_path / "validation" / "3.jsonl")
    assert sc["n"] == 3 and abs(sc["success"] - 1 / 3) < 1e-9


def test_keeper_selects_best_success_and_survives_pruning(tmp_path):
    st = tmp_path / "final_rl"
    _val(st, 0, [0, 0, 1, 0])                      # input model: 0.25
    _val(st, 2, [1, 1, 0, 0])                      # 0.50
    hf2 = _ckpt(st, 2, latest=2)
    k = Keeper(st, "/models/sft_best")
    assert k.poll()["step"] == 2
    _val(st, 4, [1, 1, 1, 0], [0.1, 0.1, 0.1, 0.1])  # 0.75 success, low reward: success wins
    assert k.poll()["step"] == 2                   # step 4 not checkpointed yet -> pending
    hf4 = _ckpt(st, 4, latest=4)
    best = k.poll()
    assert best["step"] == 4 and abs(best["success"] - 0.75) < 1e-9
    kept = st / "best_hf" / "model.safetensors"
    assert os.stat(kept).st_ino == os.stat(hf4 / "model.safetensors").st_ino     # hard link, no copy
    import shutil
    shutil.rmtree(st / "verl_checkpoints")         # verl's retention deletes the step
    assert kept.read_bytes()[-1] == 4 and json.loads((st / "best_hf" / "best.json").read_text())["step"] == 4
    _val(st, 6, [1, 0, 1, 0])                      # worse: settled, never promoted
    assert Keeper(st, "/models/sft_best").poll()["step"] == 4                    # state persists across restarts


def test_keeper_step0_is_the_input_model(tmp_path):
    st = tmp_path / "rl"
    _val(st, 0, [1, 1, 0, 0])
    _val(st, 2, [1, 0, 0, 0])
    _ckpt(st, 2, latest=2)
    best = Keeper(st, "/models/start").poll()
    assert best["step"] == 0 and best["model"] == "/models/start"


def test_keeper_reward_metric(tmp_path):
    st = tmp_path / "rl"
    _val(st, 2, [1, 0], [1.1, 0.0])
    _ckpt(st, 2, latest=2)
    _val(st, 4, [0, 0], [0.9, 0.9])
    _ckpt(st, 4, latest=4)
    assert Keeper(st, None, "success").poll()["step"] == 2
    assert Keeper(st, None, "reward").poll()["step"] == 4       # a changed rule re-selects
    assert Keeper(tmp_path / "x", None).poll() is None           # nothing validated yet


def test_better_step_with_deleted_weights_fails_loudly(tmp_path):
    """True best step 20 (0.8) whose checkpoint verl's retention already
    deleted must not silently yield step 60 (0.5)."""
    import pytest

    from view_agent.train.graphrl.vgd.ckpt_keeper import WeightsGone

    st = tmp_path / "final_rl"
    _val(st, 20, [1, 1, 1, 1, 0])                  # 0.8
    _val(st, 40, [1, 1, 0, 0, 0])                  # 0.4
    _val(st, 60, [1, 1, 0, 1, 0][:4] + [0])        # 0.6
    _ckpt(st, 60, latest=60)                       # only the last checkpoint survives
    with pytest.raises(WeightsGone, match="step 20"):
        Keeper(st, "/models/start").poll()


def test_stale_stop_file_is_ignored(tmp_path):
    from view_agent.train.graphrl.vgd.ckpt_keeper import stop_requested

    f = tmp_path / "RL_FINISHED"
    f.touch()
    old = time.time() - 3600
    os.utime(f, (old, old))
    started = time.time()
    assert not stop_requested(f, started)          # a previous attempt's file
    f.touch()
    assert stop_requested(f, started)
    assert not stop_requested(tmp_path / "missing", started)
