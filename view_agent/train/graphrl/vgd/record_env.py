"""``RecordingScanNetIVP``: the paper-era IVP environment that also logs its episodes.

Behaviour towards the model is unchanged -- every prompt, observation, reward and the
episode end are ``ScanNetIVP``'s (the class only wraps ``reset`` / ``step`` / ``close``) --
so a run that trains on it is a run on ``ScanNetIVP``. On top, each finished episode is
appended as one JSON line (``trajectories`` schema) to

    <vgd_record.dir>/<vgd_record.tag>/<host>_<pid>.jsonl

and each frame the model was shown after a turn (and the initial view) is written once per
(scene, pose) to ``<vgd_record.frames_dir or dir/frames>/<scene>/<pose key>.png`` at the
observation size, i.e. the exact pixels of the observation.

Where the files are written (``vgd_record.sink``):

- ``auto`` (default): inside a Ray worker (a VAGEN rollout on any node) the episode and the
  PNG bytes of its frames go to the ``RecordSink`` actor on the driver node
  (``record_sink``), which writes them there -- node-local experiment directories lose
  nothing; outside Ray (the random collector, tests) the env writes the files itself;
- ``ray`` / ``direct``: force one of the two.

Nothing is swallowed: a record that cannot be delivered (after retries) is logged at ERROR
and counted in ``vgd_record_failures``; with ``vgd_record.strict`` the env raises instead
(the random collector retries such an episode). The controller checks that each RL round
delivered >= ``distill.min_record_fraction`` of its ``steps x batch x n`` episodes.

Env config (``envs[].config`` of the train yaml)::

    vgd_record:
      dir: /path/to/exp/trajectories      # unset (and no $VGD_RECORD_DIR) = recording off
      tag: iter0                          # one sub-directory per collection round
      policy: rl                          # rl | random
      frames_dir: null                    # default <dir>/frames
      sink: auto                          # auto | ray | direct
      strict: false                       # raise when a record cannot be written

Register for VAGEN with ``+env_registry.ScanNetIVPRecord=view_agent.train.graphrl.vgd.record_env.RecordingScanNetIVP``.
"""
from __future__ import annotations

import asyncio
import io
import logging
import os
import socket
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from view_agent.envs._common.data import resolve_rel_image
from view_agent.envs._common.frame_cache import frame_key
from view_agent.envs.scannet.scannet_ivp.env import ScanNetIVP
from view_agent.train.graphrl.vgd.trajectories import SCHEMA_VERSION, append_record

logger = logging.getLogger(__name__)

_NAV = {
    "move_forward", "move_backward", "move_right", "move_left", "move_up", "move_down",
    "turn_left", "turn_right", "look_up", "look_down", "rotate_ccw", "rotate_cw",
}


def frame_path(frames_dir: Path, scene_id: str, pose6) -> Path:
    """Where the frame of (scene, pose) lives: one file per pose key, its content fixed by the pose."""
    return (Path(frames_dir) / str(scene_id) / f"{frame_key(pose6)}.png").absolute()


def png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def save_frame_png(frames_dir: Path, scene_id: str, pose6, image: Image.Image) -> str:
    """Write ``image`` once per (scene, pose), atomically; returns the absolute path. Raises on failure."""
    path = frame_path(frames_dir, scene_id, pose6)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".tmp{os.getpid()}_{uuid.uuid4().hex[:6]}")
        image.convert("RGB").save(tmp, format="PNG")
        os.replace(tmp, path)
    return str(path)


def _pose_list(p) -> List[float]:
    return [float(x) for x in p]


class RecordingMixin:
    """Wraps a ``ProxyToolEnv`` subclass; mix in ahead of it."""

    def _vgd_init(self, env_config: Dict[str, Any]) -> None:
        rec = dict(env_config.get("vgd_record") or {})
        rdir = rec.get("dir") or os.environ.get("VGD_RECORD_DIR")
        self._vgd_dir: Optional[Path] = Path(rdir) if rdir else None
        self._vgd_tag = str(rec.get("tag") or os.environ.get("VGD_RECORD_TAG") or "default")
        self._vgd_policy = str(rec.get("policy") or "rl")
        frames = rec.get("frames_dir") or (str(self._vgd_dir / "frames") if self._vgd_dir else None)
        self._vgd_frames: Optional[Path] = Path(frames) if frames else None
        self._vgd_episode: Optional[Dict[str, Any]] = None
        self._vgd_turn_actions: Optional[List[str]] = None
        self._vgd_system_prompt: Optional[str] = None
        self._vgd_mode = str(rec.get("sink") or "auto")
        if self._vgd_mode not in ("auto", "ray", "direct"):
            raise ValueError(f"vgd_record.sink must be auto | ray | direct, got {self._vgd_mode!r}")
        self._vgd_strict = bool(rec.get("strict", False))
        self._vgd_pending: List[Tuple[str, bytes]] = []     # frames of the open episode (sink mode)
        self._vgd_sent: set = set()                        # frame paths this env already delivered
        self._vgd_sink = None
        self.vgd_record_failures = 0
        self.vgd_records_written = 0

    @property
    def vgd_recording(self) -> bool:
        return self._vgd_dir is not None

    def _vgd_rel_file(self) -> str:
        return str(Path(self._vgd_tag) / f"{socket.gethostname()}_{os.getpid()}.jsonl")

    def _vgd_use_sink(self) -> bool:
        if self._vgd_mode == "direct":
            return False
        try:
            import ray

            live = ray.is_initialized()
        except ImportError:
            live = False
        if self._vgd_mode == "ray" and not live:
            raise RuntimeError("vgd_record.sink=ray but this process is not a Ray worker")
        return live

    def _vgd_error(self, what: str, exc: BaseException) -> None:
        self.vgd_record_failures += 1
        logger.error("[vgd-record] %s FAILED (%d failure(s) in this env, %s:%s): %r", what,
                     self.vgd_record_failures, socket.gethostname(), os.getpid(), exc)
        if self._vgd_strict:
            raise exc

    def _vgd_frame(self, scene_id: str, pose6, image: Image.Image) -> Optional[str]:
        """The record's path of this observation's frame; queued for the sink or written now."""
        if self._vgd_frames is None:
            return None
        path = frame_path(self._vgd_frames, scene_id, pose6)
        try:
            if self._vgd_use_sink():
                if str(path) not in self._vgd_sent:
                    self._vgd_pending.append((str(path), png_bytes(image)))
                return str(path)
            return save_frame_png(self._vgd_frames, scene_id, pose6, image)
        except Exception as exc:  # noqa: BLE001 -- counted and logged (raised when strict)
            self._vgd_error(f"frame {path}", exc)
            return None

    async def _vgd_put(self, ep: Dict[str, Any], frames: List[Tuple[str, bytes]], attempts: int = 3) -> None:
        from view_agent.train.graphrl.vgd.record_sink import get_sink

        delay, last = 1.0, None
        for _ in range(attempts):
            try:
                if self._vgd_sink is None:
                    self._vgd_sink = get_sink(self._vgd_dir, self._vgd_frames)
                await self._vgd_sink.put.remote(self._vgd_rel_file(), ep, frames)
                self._vgd_sent.update(p for p, _ in frames)
                return
            except Exception as exc:  # noqa: BLE001 -- retried, then raised to _vgd_flush
                last, self._vgd_sink = exc, None
                await asyncio.sleep(delay)
                delay *= 2
        raise last  # type: ignore[misc]

    async def _vgd_flush(self) -> None:
        ep, self._vgd_episode = self._vgd_episode, None
        frames, self._vgd_pending = self._vgd_pending, []
        if ep is None or not self.vgd_recording:
            return
        ep["time"] = time.time()
        try:
            if self._vgd_use_sink():
                await self._vgd_put(ep, frames)
            else:
                append_record(self._vgd_dir / self._vgd_rel_file(), ep)
            self.vgd_records_written += 1
        except Exception as exc:  # noqa: BLE001 -- counted and logged (raised when strict)
            self._vgd_error(f"episode {ep.get('episode_uid')} ({ep.get('scene_id')})", exc)

    def _vgd_view(self, name: str, item: Dict[str, Any]) -> Dict[str, Any]:
        pack = (item.get("image_detail") or {}).get(name) or {}
        view = self._named_views.get(name) if name != "target_view" else self.target_view
        out: Dict[str, Any] = {"pose": _pose_list(view["c2w_se3_deg"]) if view else None, "image": None}
        if pack.get("path"):
            out["image"] = str(resolve_rel_image(self.jsonl_path, pack["path"], self.dataset_root).resolve())
        return out

    # ------------------------------------------------------------------ env API
    async def system_prompt(self) -> Dict[str, Any]:
        # The concat harness asks for it right AFTER reset, so fill the open episode too.
        out = await super().system_prompt()
        self._vgd_system_prompt = out.get("obs_str")
        if self._vgd_episode is not None and not self._vgd_episode.get("system_prompt"):
            self._vgd_episode["system_prompt"] = self._vgd_system_prompt
        return out

    async def reset(self, seed: int):
        await self._vgd_flush()
        obs, info = await super().reset(seed)
        if not self.vgd_recording:
            return obs, info
        item = self.current_item or {}
        init = self._vgd_view("init_view", item)
        # Keep the initial view at the observation size too (index 1 of the reset images:
        # target, init, top-down -- ``ProxyToolEnv._load_sample_views``).
        imgs = (obs.get("multi_modal_input") or {}).get("<image>") or []
        if self._vgd_frames is not None and init["pose"] is not None and len(imgs) == 3:
            saved = self._vgd_frame(str(item.get("scene_id")), init["pose"], imgs[1])
            if saved:
                init = {**init, "image": saved, "dataset_image": init["image"]}
        self._vgd_episode = {
            "v": SCHEMA_VERSION,
            "episode_uid": uuid.uuid4().hex,
            "tag": self._vgd_tag,
            "policy": self._vgd_policy,
            "scene_id": item.get("scene_id"),
            "sample_id": item.get("sample_id"),
            "jsonl_idx": self.current_index,
            "jsonl_path": str(Path(self.jsonl_path).resolve()),
            "max_turns": int(self.max_turns),
            "init": init,
            "target": self._vgd_view("target_view", item),
            "topdown": self._vgd_view("top_down_view", item),
            "system_prompt": self._vgd_system_prompt,
            "reset_obs": obs.get("obs_str"),
            "turns": [],
            "submitted": False,
            "success": False,
            "success_no_submit": bool(info.get("success_no_submit", False)) if isinstance(info, dict) else False,
            "pos_err_m": None,
            "ang_err_deg": None,
            "reward": 0.0,
            "finish": "open",
            "host": socket.gethostname(),
            "pid": os.getpid(),
        }
        return obs, info

    def _execute_action(self, action):
        res = super()._execute_action(action)
        if self._vgd_turn_actions is not None and res.get("success") and action.name in _NAV:
            self._vgd_turn_actions.append(action.name)
        return res

    async def step(self, action_str: str, response_token_ids=None, tokenizer=None):
        # VAGEN's TurnLimit forwards response tokens to a step that names them (or takes
        # **kwargs); ProxyToolEnv.step takes the text only, so they stop here.
        ep = self._vgd_episode
        if ep is None:
            return await super().step(action_str)
        cam = bool(getattr(self, "_has_active_camera", False))
        pose_before = _pose_list(self.current_pose6()) if cam else None
        self._vgd_turn_actions = []
        try:
            obs, reward, done, info = await super().step(action_str)
        finally:
            actions, self._vgd_turn_actions = self._vgd_turn_actions, None
        pose_after = _pose_list(self.current_pose6()) if getattr(self, "_has_active_camera", False) else None
        imgs = (obs.get("multi_modal_input") or {}).get("<image>") or []
        image = None
        if imgs and pose_after is not None:
            image = self._vgd_frame(str(ep.get("scene_id")), pose_after, imgs[-1])
        err = info.get("error") if isinstance(info, dict) else None
        turn = {
            "t": len(ep["turns"]) + 1,
            "response": action_str,
            "ok": err is None,
            "actions": list(actions or []),
            "error": err,
            "pose_before": pose_before,
            "pose_after": pose_after,
            "image": image,
            "obs": obs.get("obs_str"),
            "submit": None,
            "done": bool(done),
            "format_correct": info.get("format_correct") if isinstance(info, dict) else None,
        }
        ep["turns"].append(turn)
        ep["reward"] = float(ep.get("reward") or 0.0) + float(reward or 0.0)
        if isinstance(info, dict) and "success_no_submit" in info:
            ep["success_no_submit"] = bool(info["success_no_submit"])
        if done:
            if isinstance(info, dict) and "pos_err_m" in info:
                ep["submitted"] = True
                ep["success"] = bool(info.get("success"))
                ep["pos_err_m"] = float(info["pos_err_m"])
                ep["ang_err_deg"] = float(info["ang_err_deg"])
            ep["finish"] = "answer" if ep["submitted"] else "done"
            await self._vgd_flush()
        return obs, reward, done, info

    def _logs_no_submit(self) -> bool:
        # ProxyToolEnv logs ``success_no_submit`` only when ``type(self).step`` is its own
        # step; ours wraps the wrapped class's step, so that class decides (the infos -- and
        # VAGEN's metrics -- stay those of the plain env).
        from view_agent.envs._common.proxy_tool_env import ProxyToolEnv

        base = next(c for c in type(self).__mro__ if not issubclass(c, RecordingMixin))
        return getattr(base, "step", None) is ProxyToolEnv.step

    async def close(self) -> None:
        await self._vgd_flush()
        await super().close()


class RecordingScanNetIVP(RecordingMixin, ScanNetIVP):
    """``ScanNetIVP`` + episode records for View Graph Distillation."""

    def __init__(self, env_config: Dict[str, Any]):
        super().__init__(env_config)
        self._vgd_init(env_config)


def _habitat_gs_ivp():
    from view_agent.envs.habitat_gs.habitat_gs_ivp.env import HabitatGSIVP

    return HabitatGSIVP


class RecordingHabitatGSIVP(RecordingMixin, _habitat_gs_ivp()):
    """``HabitatGSIVP`` + episode records (per-scene step and step-scaled tolerance come from the
    rows, exactly as in the plain env). Register with
    ``+env_registry.HabitatGSIVPRecord=view_agent.train.graphrl.vgd.record_env.RecordingHabitatGSIVP``."""

    def __init__(self, env_config: Dict[str, Any]):
        super().__init__(env_config)
        self._vgd_init(env_config)


__all__ = ["RecordingHabitatGSIVP", "RecordingMixin", "RecordingScanNetIVP", "frame_path", "png_bytes", "save_frame_png"]
