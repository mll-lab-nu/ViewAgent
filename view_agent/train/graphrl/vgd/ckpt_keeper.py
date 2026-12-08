"""Best-checkpoint selection on the fixed dev subset for an RL stage (App. C.7).

VAGEN's ``save_best_actor`` writes ``verl_checkpoints/best_actor`` through verl's checkpoint
manager, which registers it as one more retained checkpoint: with
``max_actor_ckpt_to_keep=1`` the next periodic save deletes it (seen in the smoke run:
"remove previous save local path: .../best_actor"). It also selects on reward (success +
0.1 x format) and writes the FSDP shards and optimizer state, not just the weights.

This keeper runs next to the RL stage instead (VAGEN's own best-actor save is switched off):

- every validation VAGEN dumps to ``<stage>/validation/<step>.jsonl`` (one line per dev
  episode, ``traj_success`` / ``reward`` / ``env_seed``) is scored: success rate over the
  dev episodes (mean per ``env_seed`` first, so batch padding cannot weigh twice), reward as
  the tie-break -- or the other way round with ``--metric reward``;
- when a step beats every earlier one and its HF weights are complete
  (``latest_checkpointed_iteration.txt`` >= step), ``global_step_<n>/actor/huggingface`` is
  hard-linked (copied across devices) to ``<stage>/best_hf`` (atomic replace) with
  ``best.json``; step 0 (``val_before_train``) stands for the stage's input model.

The checkpoint of a validated step lives until the next periodic save (``save_freq`` steps
later), so a poll every few seconds is in time; the final pass after the stage covers the
last step. A validated step that beats the kept one but whose weights are already gone
(verl's retention ran first: the keeper was not running, or test_freq is not a multiple of
save_freq) raises ``WeightsGone`` -- the selection never silently falls back to a worse
step. A stop file older than the watcher is ignored (a previous attempt's).

Plateau early stop (``final_rl.plateau_patience_steps``; final RL only, the rounds keep their
fixed steps): when the dev metric (success rate; reward with ``--metric reward``) has not
strictly improved for >= ``--plateau-patience-steps`` steps since the step that first reached
its best value (step 0 = the input model counts), the watcher writes ``<stage>/EARLY_STOP.json``
(``stop_after_step`` = the last validated step). ``launch/early_stop_run.sh`` (rl.sh) then stops
the trainer once that step's checkpoint is complete and exits 0; the stage keeps its best step as
always. Without the flag the setting is read from ``<stage>/keeper_config.json`` when present
(how an already-running controller's final stage picks up the rule); otherwise it is off.

    python -m view_agent.train.graphrl.vgd.ckpt_keeper --stage <rl stage dir> --input-model <dir> \
        [--metric success|reward] [--watch --stop-file <stage>/RL_FINISHED] [--plateau-patience-steps 200]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


EARLY_STOP_FILE = "EARLY_STOP.json"          # <stage>/EARLY_STOP.json, honoured by launch/early_stop_run.sh
KEEPER_CONFIG_FILE = "keeper_config.json"    # optional <stage>/keeper_config.json: settings not on the command line


class WeightsGone(RuntimeError):
    """A better validated step can no longer be kept: its checkpoint was deleted."""


def plateau(scores: Dict[str, Dict[str, Any]], patience: Optional[int], metric: str = "success") -> Optional[Dict[str, Any]]:
    """The early-stop decision over the scored validations (``{step: {"success", "reward", ...}}``):
    the selection metric's primary value has not strictly improved for >= ``patience`` steps since
    the step that first reached its best value. None while it is still improving (or when off)."""
    if not patience or int(patience) <= 0:
        return None
    key = "success" if metric == "success" else "reward"
    steps = sorted(int(s) for s, sc in scores.items() if sc.get(key) is not None)
    if not steps:
        return None
    best_step, best = steps[0], float(scores[str(steps[0])][key])
    for s in steps[1:]:
        v = float(scores[str(s)][key])
        if v > best + 1e-9:
            best_step, best = s, v
    last = steps[-1]
    if last - best_step < int(patience):
        return None
    return {"reason": "plateau", "metric": key, "patience_steps": int(patience), "best_step": best_step,
            "best_value": best, "last_validated_step": last, "stop_after_step": last}


def stage_config(stage: Path) -> Dict[str, Any]:
    """``<stage>/keeper_config.json`` (e.g. ``{"plateau_patience_steps": 200}``), or {}."""
    try:
        cfg = json.loads((Path(stage) / KEEPER_CONFIG_FILE).read_text())
        return cfg if isinstance(cfg, dict) else {}
    except (OSError, ValueError):
        return {}


def score_validation(path: Path) -> Optional[Dict[str, Any]]:
    """Success rate / mean reward of one validation dump (None if empty or unreadable)."""
    per_seed: Dict[str, List[Tuple[float, float]]] = {}
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                seed = str(r.get("env_seed", len(per_seed)))
                per_seed.setdefault(seed, []).append((float(r.get("traj_success") or 0.0), float(r.get("reward") or 0.0)))
    except (OSError, ValueError):
        return None
    if not per_seed:
        return None
    succ = [sum(s for s, _ in v) / len(v) for v in per_seed.values()]
    rew = [sum(r for _, r in v) / len(v) for v in per_seed.values()]
    return {"success": sum(succ) / len(succ), "reward": sum(rew) / len(rew), "n": len(per_seed)}


def _key(sc: Dict[str, Any], metric: str) -> Tuple[float, float]:
    return (sc["success"], sc["reward"]) if metric == "success" else (sc["reward"], sc["success"])


def _checkpointed_step(ckpt_dir: Path) -> int:
    try:
        return int((ckpt_dir / "latest_checkpointed_iteration.txt").read_text().strip())
    except (OSError, ValueError):
        return -1


def _link_tree(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True)
    for p in src.rglob("*"):
        q = dst / p.relative_to(src)
        if p.is_dir():
            q.mkdir(parents=True, exist_ok=True)
            continue
        q.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(p, q)          # survives verl's rmtree of the source; no 15-30 GB copy
        except OSError:
            shutil.copy2(p, q)


class Keeper:
    def __init__(self, stage: Path, input_model: Optional[str], metric: str = "success",
                 plateau_patience_steps: Optional[int] = None):
        self.stage = Path(stage)
        self.ckpt = self.stage / "verl_checkpoints"
        self.input_model = input_model
        self.metric = metric
        self.patience = int(plateau_patience_steps) if plateau_patience_steps else None
        self.best_file = self.stage / "best_hf" / "best.json"
        self.state_file = self.stage / "keeper_state.json"
        st = json.loads(self.state_file.read_text()) if self.state_file.is_file() else {}
        if st.get("metric", metric) != metric:          # selection rule changed: start over
            st = {}
        self.scores: Dict[str, Dict[str, Any]] = st.get("scores", {})
        self.best: Optional[Dict[str, Any]] = st.get("best")

    def _save_state(self) -> None:
        self.stage.mkdir(parents=True, exist_ok=True)
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"metric": self.metric, "best": self.best, "scores": self.scores}, indent=1))
        os.replace(tmp, self.state_file)

    def _promote(self, step: int, sc: Dict[str, Any]) -> bool:
        if step == 0:
            model = self.input_model
        else:
            hf = self.ckpt / f"global_step_{step}" / "actor" / "huggingface"
            saved_through = _checkpointed_step(self.ckpt)
            if not (hf / "config.json").is_file():
                if saved_through >= step:
                    raise WeightsGone(
                        f"{self.stage}: step {step} validated best so far ({self.metric} {sc['success']:.3f} success, "
                        f"{sc['reward']:.3f} reward) but {hf} no longer exists (checkpoints saved through step "
                        f"{saved_through}); the best-step selection cannot keep it")
                return False                     # not saved yet: retry on the next pass
            if saved_through < step:
                return False
            tmp = self.stage / "best_hf.tmp"
            if tmp.exists():
                shutil.rmtree(tmp)
            _link_tree(hf, tmp)
            old = self.stage / "best_hf"
            if old.exists():
                shutil.rmtree(old)
            os.replace(tmp, old)
            model = str(old)
        self.best = {"step": step, "metric": self.metric, **sc, "model": model}
        if step != 0:
            (self.stage / "best_hf" / "best.json").write_text(json.dumps(self.best, indent=1))
        return True

    def poll(self) -> Optional[Dict[str, Any]]:
        vdir = self.stage / "validation"
        for f in sorted(vdir.glob("*.jsonl"), key=lambda p: int(p.stem) if p.stem.isdigit() else -1):
            if not f.stem.isdigit():
                continue
            step = int(f.stem)
            mtime = f.stat().st_mtime
            old = self.scores.get(str(step))
            if old is None or mtime > float(old.get("mtime", 0)) + 1:   # new, or re-validated after a resume
                if time.time() - mtime < 5:      # still being written
                    continue
                sc = score_validation(f)
                if sc is None:
                    continue
                if self.best is not None and self.best.get("step") == step:
                    self.best.update({k: sc[k] for k in ("success", "reward", "n")})   # same weights, new score
                    self.scores[str(step)] = {**sc, "mtime": mtime, "promoted": True}
                    continue
                self.scores[str(step)] = {**sc, "mtime": mtime, "promoted": False}
            sc = self.scores[str(step)]
            if sc.get("promoted"):
                continue
            if self.best is not None and _key(sc, self.metric) <= _key(self.best, self.metric):
                sc["promoted"] = None                         # scored, not better: settled
                continue
            if self._promote(step, {k: sc[k] for k in ("success", "reward", "n")}):
                sc["promoted"] = True
        self._save_state()
        return self.best

    def check_early_stop(self) -> Optional[Dict[str, Any]]:
        """Plateau rule on the scored validations: write ``<stage>/EARLY_STOP.json`` (once, atomically)."""
        dec = plateau(self.scores, self.patience, self.metric)
        if dec is None:
            return None
        f = self.stage / EARLY_STOP_FILE
        if not f.is_file():
            dec = {**dec, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "kept": {k: (self.best or {}).get(k) for k in ("step", "success", "reward", "model")}}
            tmp = f.with_name(f.name + ".tmp")
            tmp.write_text(json.dumps(dec, indent=1))
            os.replace(tmp, f)
            print(f"[ckpt_keeper] early stop requested: dev {dec['metric']} {dec['best_value']:.3f} first reached at step "
                  f"{dec['best_step']}, no improvement through step {dec['last_validated_step']} "
                  f"(patience {dec['patience_steps']} steps)", flush=True)
        return dec

    def watch(self, stop_file: Optional[Path], interval: float = 5.0) -> Optional[Dict[str, Any]]:
        started = time.time()
        while True:
            stop = stop_requested(stop_file, started)
            try:
                self.poll()
                if self.patience:
                    self.check_early_stop()
            except WeightsGone:
                raise
            except Exception as exc:  # noqa: BLE001 -- transient (a file being written); the final pass is synchronous
                print(f"[ckpt_keeper] pass failed: {exc!r}", flush=True)
            if stop:
                return self.poll()
            time.sleep(interval)


def stop_requested(stop_file: Optional[Path], started: float) -> bool:
    """The stop file exists AND was created after the watcher started (not a leftover)."""
    try:
        return stop_file is not None and Path(stop_file).stat().st_mtime >= started - 1.0
    except FileNotFoundError:
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--input-model", default=None, help="the stage's starting model (step-0 validation)")
    ap.add_argument("--metric", choices=["success", "reward"], default="success")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--stop-file", default=None)
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--plateau-patience-steps", type=int, default=None,
                    help="request an early stop (EARLY_STOP.json) after this many steps without improvement "
                         "(default: <stage>/keeper_config.json plateau_patience_steps, else off)")
    args = ap.parse_args()
    patience = args.plateau_patience_steps
    if patience is None:
        patience = stage_config(Path(args.stage)).get("plateau_patience_steps")
    if patience:
        print(f"[ckpt_keeper] plateau early stop: {int(patience)} steps without improvement of dev {args.metric}", flush=True)
    k = Keeper(Path(args.stage), args.input_model, args.metric, plateau_patience_steps=patience)
    best = k.watch(Path(args.stop_file) if args.stop_file else None, args.interval) if args.watch else k.poll()
    print(json.dumps(best, indent=1))


if __name__ == "__main__":
    main()
