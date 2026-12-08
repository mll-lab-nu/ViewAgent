"""GraphRL trainer: VagenPPOTrainerColocateAsync plus three things.

1. GRPO group hygiene. After the on-policy batch is sampled, every prompt group whose
   trajectory returns are all equal (all-zero or all-one) is dropped: its normalised
   advantage is zero anyway, and dropping it keeps the loss a mean over rows that carry
   signal. The all-zero / all-one ratios are logged per step. DAPO-style re-rollout is
   not used (with pass@8 around 1-7% it would multiply rollout cost); instead a replay
   bank of recent non-degenerate groups fills the update up to ``bank.groups`` groups.
   Replayed rows are re-inserted into TransferQueue under a fresh uid, so the actor
   recomputes ``old_log_probs`` for them (ratio 1: treated as on-policy). Limits:
   ``bank.max_age`` steps and ``bank.max_uses`` replays per group.

2. Demo mode (``trainer.v1.graphrl.demo_mode=true``): the dataset rows are demonstrations
   replayed through the rollout path by ``ScriptedClient``; every row gets advantage +1
   on its response tokens, so the clipped PPO loss is the masked NLL of the demonstration.
   No group filter, no bank. This is the in-trainer SFT phase of rl -> sft -> rl.

3. Validation cadence: ``_validate`` runs with ``val_kwargs.n`` = ``pass8_n`` (8) when the
   step ends an epoch (or is the last step) and ``pass1_n`` (1) otherwise; the per-prompt
   ``__rollout_n__`` column carries the choice to the agent loop.

4. Checkpoint knobs (shared by both pipelines): ``save_best`` keeps a copy of the HF
   weights of the best pass@k validation so far under ``default_local_dir/best_eval``
   (``best_eval.json`` records step and score). ``hf_upload_final`` / ``hf_upload_best``
   must stay false: uploading to the Hugging Face Hub is not allowed (organization policy),
   and the trainer refuses to start when either is set. Resumable checkpoints are verl's own (``save_freq`` + ``resume_mode``).

Config (``trainer.v1.graphrl``): demo_mode=false, filter_degenerate=true (set false for a critic
estimator such as token_level_gae / default_gae -- the zero-variance group filter is GRPO's),
bank={groups: 8, max_age: 8, max_uses: 2, capacity: 64}, pass8_n=8, pass1_n=1,
save_best=true, best_n=8, hf_upload_final=false, hf_upload_best=false, hf_name=null,
hf_namespace=null. Launch with ``python -m view_agent.train.graphrl.rl.main`` (see main.py), which builds
this trainer and GraphRL's agent loop on top of VAGEN main.

5. After each checkpoint save, older ``global_step_N`` folders whose ``actor/`` verl already
   retired (``max_actor_ckpt_to_keep``) are removed: verl leaves their ``transfer_queue/``
   (~10 GB with images) and ``data.pt`` behind.
"""
from __future__ import annotations

import collections
import json
import logging
import os
import re
import shutil
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import transfer_queue as tq
from tensordict import TensorDict
from transfer_queue import KVBatchMeta

from vagen.training.trainer.v1 import VagenPPOTrainerColocateAsync
from verl.workers.utils.padding import response_to_nested
from verl.utils.debug import marked_timer

logger = logging.getLogger(__name__)


@dataclass
class _BankEntry:
    keys: list[str]              # "{uid}_{session}_{index}" per row
    fields: TensorDict           # every TQ field of the rows, in key order
    tags: list[dict]
    step: int
    uses: int = 0
    reward_values: list[float] = field(default_factory=list)


class ReplayBank:
    """Recent non-degenerate GRPO groups, replayed to fill short updates."""

    def __init__(self, capacity: int, max_age: int, max_uses: int):
        self.capacity, self.max_age, self.max_uses = int(capacity), int(max_age), int(max_uses)
        self._entries: collections.OrderedDict[str, _BankEntry] = collections.OrderedDict()

    def add(self, uid: str, entry: _BankEntry) -> None:
        self._entries[uid] = entry
        while len(self._entries) > self.capacity:
            self._entries.popitem(last=False)

    def prune(self, step: int) -> None:
        for uid in [u for u, e in self._entries.items()
                    if step - e.step > self.max_age or e.uses >= self.max_uses]:
            del self._entries[uid]

    def take(self, n: int, step: int, exclude: set[str]) -> list[tuple[str, _BankEntry]]:
        """Up to n groups, newest first, not in ``exclude``; marks them used."""
        out = []
        for uid, e in sorted(self._entries.items(), key=lambda kv: -kv[1].step):
            if len(out) >= n:
                break
            if uid in exclude or step - e.step > self.max_age or e.uses >= self.max_uses:
                continue
            e.uses += 1
            out.append((uid, e))
        return out

    def __len__(self) -> int:
        return len(self._entries)


def _split_key(key: str) -> tuple[str, str, str]:
    uid, session, index = key.split("_")
    return uid, session, index


class GraphRLTrainer(VagenPPOTrainerColocateAsync):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        g = self.config.trainer.v1.get("graphrl", None) or {}
        self.demo_mode = bool(g.get("demo_mode", False))
        self.filter_degenerate = bool(g.get("filter_degenerate", True)) and not self.demo_mode
        bank = g.get("bank", None) or {}
        self.bank_groups = int(bank.get("groups", 8))
        self.bank = ReplayBank(capacity=int(bank.get("capacity", 64)), max_age=int(bank.get("max_age", 8)),
                               max_uses=int(bank.get("max_uses", 2)))
        self.pass8_n = int(g.get("pass8_n", 8))
        self.pass1_n = int(g.get("pass1_n", 1))
        self._skipped_updates = 0
        self.save_best = bool(g.get("save_best", True))
        self.best_n = int(g.get("best_n", self.pass8_n))
        self.best_source = str(g.get("best_source", self.BEST_SOURCE))   # data_source whose pass@k picks the best checkpoint
        self.hf_upload_final = bool(g.get("hf_upload_final", False))
        self.hf_upload_best = bool(g.get("hf_upload_best", False))
        if self.hf_upload_final or self.hf_upload_best:   # organization policy: nothing goes to the Hugging Face Hub
            from view_agent.train.graphrl.rl.hf_upload import HUB_UPLOADS_DISABLED, HubUploadDisabled
            raise HubUploadDisabled(f"hf_upload_final/hf_upload_best are set: {HUB_UPLOADS_DISABLED}")
        self.hf_name = g.get("hf_name", None)
        self.hf_namespace = g.get("hf_namespace", None)
        self.hf_repo = g.get("hf_repo", None)            # collection repo owner/name (the launch script passes HF_REPO)
        self._best: dict = {"score": None, "step": None}
        best_json = os.path.join(self.config.trainer.default_local_dir, "best_eval.json")
        if os.path.isfile(best_json):                       # resumed run: keep the earlier best
            try:
                self._best = json.load(open(best_json))
            except Exception:  # noqa: BLE001
                pass
        logger.info("[graphrl] demo_mode=%s filter_degenerate=%s bank(groups=%d, age<=%d, uses<=%d) pass8_n=%d",
                    self.demo_mode, self.filter_degenerate, self.bank_groups, self.bank.max_age,
                    self.bank.max_uses, self.pass8_n)

    # ------------------------------------------------------------------ step
    def _step_once(self, metrics: dict, timing_raw: dict, sample_batch_size: int) -> KVBatchMeta:
        with marked_timer("gen", timing_raw, color="red"):
            self.on_sample_begin()
            batch, off_policy_metrics = self.replay_buffer.sample(
                global_steps=self.global_steps, partition_id="train", batch_size=sample_batch_size)
            metrics.update(off_policy_metrics)
            batch.extra_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
            self.on_sample_end()

        if self.reward_loop_manager.reward_loop_worker_handles is None:
            with marked_timer("reward", timing_raw, color="yellow"):
                batch = self._compute_reward_colocate(batch, metrics=metrics)

        # Every rolled-out row goes to <rollout_data_dir>_all before the group filter: the
        # all-zero groups the update drops are exactly the trajectories the her
        # builders relabel, and the base class only dumps the (filtered, replay-filled)
        # update batch.
        rollout_dir = self.config.trainer.get("rollout_data_dir", None)
        if rollout_dir:
            with marked_timer("dump_rollout_all", timing_raw, color="green"):
                self._log_rollout_data(batch, timing_raw, f"{rollout_dir}_all")

        self._log_train_all(batch, metrics)          # unfiltered training score of the step, every estimator
        if self.filter_degenerate:
            with marked_timer("graphrl_bank", timing_raw, color="magenta"):
                batch = self._filter_and_fill(batch, metrics)
            if len(batch.keys) == 0:
                self._skipped_updates += 1
                metrics["graphrl/skipped_updates"] = self._skipped_updates
                logger.warning("[graphrl] step %d: no non-degenerate group and empty bank; update skipped",
                               self.global_steps)
                return batch

        batch = self._balance_batch(batch, metrics=metrics)
        with marked_timer("old_log_prob", timing_raw, color="blue"):
            batch = self._compute_old_log_prob(batch, metrics=metrics)
        if self.use_reference_policy:
            with marked_timer("ref", timing_raw, color="olive"):
                batch = self._compute_ref_log_prob(batch, metrics=metrics)
        if self.use_critic:
            with marked_timer("values", timing_raw, color="cyan"):
                batch = self._compute_values(batch, metrics=metrics)
        with marked_timer("adv", timing_raw, color="brown"):
            batch = self._compute_advantage(batch, metrics=metrics)
        if self.use_critic:
            with marked_timer("update_critic", timing_raw, color="pink"):
                batch = self._update_critic(batch, metrics=metrics)
        if self.config.trainer.critic_warmup <= self.global_steps:
            with marked_timer("update_actor", timing_raw, color="red"):
                batch = self._update_actor(batch, metrics=metrics)
        return batch

    # ------------------------------------------------------------------ groups
    def _group_returns(self, batch: KVBatchMeta) -> dict[str, dict[str, float]]:
        """uid -> {session -> trajectory return (sum of its rows' rm_scores)}."""
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["rm_scores"])
        scores = data["rm_scores"]
        out: dict[str, dict[str, float]] = collections.defaultdict(lambda: collections.defaultdict(float))
        for i, key in enumerate(batch.keys):
            uid, session, _ = _split_key(key)
            out[uid][session] += float(torch.as_tensor(scores[i]).sum().item())
        return out

    def _log_train_all(self, batch: KVBatchMeta, metrics: dict) -> None:
        """Scores of EVERY rollout of the step, before any filtering (critic/score/* below only
        sees the rows that reach the update): the unfiltered training success and return."""
        returns = self._group_returns(batch)
        all_vals = np.array([v for sessions in returns.values() for v in sessions.values()], dtype=np.float64)
        metrics["graphrl/train_all/return_mean"] = float(all_vals.mean()) if len(all_vals) else 0.0
        metrics["graphrl/train_all/success_rate"] = float((all_vals >= 1.0).mean()) if len(all_vals) else 0.0
        metrics["graphrl/train_all/trajectories"] = int(len(all_vals))
        metrics["graphrl/groups_total"] = len(returns)

    def _filter_and_fill(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        returns = self._group_returns(batch)
        by_uid: dict[str, list[int]] = collections.defaultdict(list)
        for i, key in enumerate(batch.keys):
            by_uid[_split_key(key)[0]].append(i)
        keep_uids, all_zero, all_one, degenerate = [], 0, 0, 0
        for uid, sessions in returns.items():
            vals = np.array(list(sessions.values()), dtype=np.float64)
            if len(vals) < 2 or vals.std() < 1e-6:   # zero reward variance (returns are 0, 0.1, 1.1 + turn bonus; real gaps are >= 0.1)
                degenerate += 1
                # returns carry the format bonus (+0.1), so "all-0" means every rollout
                # failed (return < 1) and "all-1" means every rollout succeeded (>= 1)
                if np.all(vals < 1.0):
                    all_zero += 1
                elif np.all(vals >= 1.0):
                    all_one += 1
            else:
                keep_uids.append(uid)
        n_groups = max(1, len(returns))
        metrics["graphrl/all_zero_groups_ratio"] = all_zero / n_groups
        metrics["graphrl/all_one_groups_ratio"] = all_one / n_groups
        metrics["graphrl/degenerate_groups_ratio"] = degenerate / n_groups
        metrics["graphrl/filtered_groups"] = degenerate
        metrics["graphrl/filtered_groups_ratio"] = degenerate / n_groups
        metrics["graphrl/valid_onpolicy_groups"] = len(keep_uids)
        metrics["graphrl/trained_groups_ratio"] = len(keep_uids) / n_groups
        kept_vals = np.array([v for u in keep_uids for v in returns[u].values()], dtype=np.float64)
        metrics["graphrl/train_kept/return_mean"] = float(kept_vals.mean()) if len(kept_vals) else 0.0
        metrics["graphrl/train_kept/success_rate"] = float((kept_vals >= 1.0).mean()) if len(kept_vals) else 0.0
        metrics["graphrl/train_kept/trajectories"] = int(len(kept_vals))

        # Bank the surviving groups (full rows) before the step clears them from TQ. Rows
        # are fetched per group by their own keys: a TensorDict of nested tensors cannot be
        # index-selected, and the keys are what the replay re-inserts them under (they are
        # unique -- the step that produced them cleared them from TQ when it ended).
        for u in keep_uids:
            ukeys = [batch.keys[i] for i in by_uid[u]]
            fields = tq.kv_batch_get(keys=ukeys, partition_id=batch.partition_id)
            self.bank.add(u, _BankEntry(
                keys=ukeys, fields=fields, tags=[dict(batch.tags[i]) for i in by_uid[u]],
                step=self.global_steps, reward_values=list(returns[u].values())))
        drop_keys = [batch.keys[i] for u in returns if u not in keep_uids for i in by_uid[u]]
        if drop_keys:
            tq.kv_clear(partition_id=batch.partition_id, keys=drop_keys)

        keep_idx = [i for u in keep_uids for i in by_uid[u]]
        keys = [batch.keys[i] for i in keep_idx]
        tags = [batch.tags[i] for i in keep_idx]
        # Fill with replayed groups: same keys, same uid (unique to the group), so both the
        # verl estimator (groups by key prefix) and VAGEN's (group_idx) see one group.
        self.bank.prune(self.global_steps)
        need = max(0, self.bank_groups - len(keep_uids))
        replayed = self.bank.take(need, self.global_steps, exclude=set(keep_uids)) if need else []
        for _old_uid, entry in replayed:
            tq.kv_batch_put(keys=entry.keys, partition_id=batch.partition_id, fields=entry.fields, tags=entry.tags)
            keys.extend(entry.keys)
            tags.extend(entry.tags)
        metrics["graphrl/replayed_groups"] = len(replayed)
        metrics["graphrl/bank_size"] = len(self.bank)
        metrics["graphrl/update_groups"] = len(keep_uids) + len(replayed)
        return KVBatchMeta(partition_id=batch.partition_id, keys=keys, tags=tags)

    # ------------------------------------------------------------------ actor update
    def _update_actor(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """One mini-batch per step sized to the rows actually present.

        verl splits the update batch into mini-batches of ppo_mini_batch_size x rollout.n rows
        and floors the count, so a step whose surviving rows (after the degenerate-group
        filter, without a replay bank) are fewer than that would make no update at all, and
        leftovers are dropped. Here the mini-batch is the whole step (rounded down to a
        multiple of the data-parallel size); with loss_agg_mode=token-mean the gradient is
        the mean over every response token of the step, so short successful trajectories
        are not favoured over long ones.
        """
        actor_cfg = self.config.actor_rollout_ref.actor
        n = int(self.config.actor_rollout_ref.rollout.n)
        dp = int(getattr(self.actor_rollout_wg, "world_size", 0) or self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes)
        rows = len(batch.keys)
        unit = max(n, dp)                     # the base multiplies by n; the engine needs a multiple of dp
        rows_used = rows - rows % unit if rows >= unit else 0
        metrics["graphrl/update_rows"] = rows
        metrics["graphrl/update_rows_used"] = rows_used
        if rows_used == 0:
            self._skipped_updates += 1
            metrics["graphrl/skipped_updates"] = self._skipped_updates
            logger.warning("[graphrl] step %d: %d rows, fewer than %d; update skipped", self.global_steps, rows, unit)
            return batch
        saved = actor_cfg.ppo_mini_batch_size
        actor_cfg.ppo_mini_batch_size = rows_used // n
        try:
            return super()._update_actor(batch, metrics)
        finally:
            actor_cfg.ppo_mini_batch_size = saved

    # ------------------------------------------------------------------ advantage
    def _compute_advantage(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        if not self.demo_mode:
            return super()._compute_advantage(batch, metrics)
        # Demonstrations: +1 on every response token; the clipped PPO loss with ratio 1 is
        # then the masked NLL of the demonstration (see module docstring).
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["response_mask"])
        response_mask = data["response_mask"]
        padded = data.to_padded_tensor()
        adv = padded["response_mask"].to(torch.float32)
        output = TensorDict({"advantages": response_to_nested(adv, response_mask),
                             "returns": response_to_nested(adv.clone(), response_mask)}, batch_size=len(batch))
        metrics["graphrl/demo_rows"] = len(batch)
        return tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=output)

    # ------------------------------------------------------------------ validation
    def _validate(self) -> dict[str, float]:
        is_last = self.global_steps >= self.total_training_steps
        epoch_end = self.steps_per_epoch > 0 and self.global_steps % self.steps_per_epoch == 0
        n = self.pass8_n if (is_last or epoch_end or self.global_steps == 0) else self.pass1_n
        logger.info("[graphrl] validation at step %d with n=%d", self.global_steps, n)
        original = self.val_dataloader

        def with_n():
            for batch_dict in original:
                size = len(batch_dict["raw_prompt"]) if "raw_prompt" in batch_dict else len(next(iter(batch_dict.values())))
                batch_dict["__rollout_n__"] = np.array([n] * size, dtype=object)
                yield batch_dict

        self.val_dataloader = with_n()
        try:
            out = super()._validate()
        finally:
            self.val_dataloader = original
        out = {f"{k}/n{n}" if k.startswith("val-core") else k: v for k, v in out.items()}
        out["graphrl/val_n"] = n
        score = self._pass_at_k_score(out, n, source=self.best_source)
        if score is not None:
            out[f"graphrl/pass@{n}"] = score
        for src in sorted({k.split("/")[1] for k in out if k.startswith("val-aux/") and k.count("/") >= 3}):
            s_src = self._pass_at_k_score(out, n, source=src)
            if s_src is not None:
                out[f"graphrl/pass@{n}/{src}"] = s_src          # e.g. graphrl/pass@1/scannet_ivp_test
        if score is not None and n == self.best_n and self.save_best and (self._best["score"] is None or score > self._best["score"]):
            self._record_best(score)
            out["graphrl/best_pass@k"] = score
        return out

    # ------------------------------------------------------------------ best checkpoint
    BEST_SOURCE = "scannet_ivp_eval"     # default split that picks the best checkpoint (trainer.v1.graphrl.best_source overrides)

    @classmethod
    def _pass_at_k_score(cls, metrics: dict, n: int, source: str | None = None):
        """Mean over prompts of best@n (n > 1) or mean@1 of traj_success for one data source
        (default: the eval split); None if absent."""
        src = source or cls.BEST_SOURCE
        # verl names them val-aux/<source>/traj_success/mean@1 (n = 1) and .../traj_success/best@<n>/mean (n > 1)
        want = f"traj_success/best@{n}/mean" if n > 1 else "traj_success/mean@1"
        vals = [v for k, v in metrics.items() if k.startswith(f"val-aux/{src}/") and k.endswith(want)]
        if not vals:                          # single-split validation without the data_source prefix
            vals = [v for k, v in metrics.items() if "traj_success" in k and k.endswith(want)]
        return float(sum(vals) / len(vals)) if vals else None

    def _latest_hf_dir(self):
        root = self.config.trainer.default_local_dir
        cands = sorted((d for d in os.listdir(root) if d.startswith("global_step_")) if os.path.isdir(root) else [],
                       key=lambda d: int(d.split("_")[-1]))
        for d in reversed(cands):
            hf = os.path.join(root, d, "actor", "huggingface")
            if os.path.isdir(hf) and any(f.endswith(".safetensors") for f in os.listdir(hf)):
                return hf
        return None

    def _record_best(self, score: float) -> None:
        """Save a checkpoint at this step (if none exists) and copy its HF weights to best_eval/."""
        root = self.config.trainer.default_local_dir
        step_dir = os.path.join(root, f"global_step_{self.global_steps}")
        if not os.path.isdir(os.path.join(step_dir, "actor", "huggingface")):
            self._save_checkpoint()
        hf = os.path.join(step_dir, "actor", "huggingface")
        if not os.path.isdir(hf):
            logger.warning("[graphrl] best checkpoint: no HF weights at %s (save_contents needs hf_model)", hf)
            return
        best_dir = os.path.join(root, "best_eval")
        tmp = best_dir + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(hf, tmp)
        shutil.rmtree(best_dir, ignore_errors=True)
        os.rename(tmp, best_dir)
        self._best = {"score": float(score), "step": int(self.global_steps), "n": self.best_n, "source": hf}
        with open(os.path.join(root, "best_eval.json"), "w") as f:
            json.dump(self._best, f, indent=1)
        logger.info("[graphrl] new best pass@%d %.4f at step %d -> %s", self.best_n, score, self.global_steps, best_dir)

    def on_train_end(self):
        super().on_train_end()
        self._upload_hub()

    # ------------------------------------------------------------------ checkpoints
    def _save_checkpoint(self):
        super()._save_checkpoint()
        self._prune_stale_step_dirs()

    def _prune_stale_step_dirs(self) -> None:
        """Finish verl's max_actor_ckpt_to_keep: verl removes only ``global_step_N/actor`` of the
        checkpoints it retires, leaving ``transfer_queue/`` (the in-flight batch, ~10 GB with images)
        and ``data.pt`` behind. Remove every older step folder whose actor is already gone; folders
        that still hold an actor (the kept ones, including the one a run resumed from) are untouched."""
        if not self.config.trainer.get("max_actor_ckpt_to_keep", None):
            return
        root = self.config.trainer.default_local_dir
        if not os.path.isdir(root):
            return
        for name in os.listdir(root):
            m = re.fullmatch(r"global_step_(\d+)", name)
            if not m or int(m.group(1)) >= self.global_steps:
                continue
            folder = os.path.join(root, name)
            if os.path.isdir(os.path.join(folder, "actor")):
                continue
            shutil.rmtree(folder, ignore_errors=True)
            logger.info("[graphrl] removed stale checkpoint folder %s (actor already pruned)", folder)

    def _shutdown_dump_executor(self):
        """VAGEN V1 returns straight after its last step without ``on_train_end``; this is the
        cleanup hook it calls on every exit path (see vagen v1.py), so the Hub upload lives here."""
        super()._shutdown_dump_executor()
        if self.global_steps >= self.total_training_steps:      # not on the val-only path
            self._upload_hub()

    def _upload_hub(self):
        """No-op: Hugging Face Hub uploads are disabled (organization policy); __init__ refuses hf_upload_*."""
        return


__all__ = ["GraphRLTrainer", "ReplayBank"]
