"""The multi-turn pose-estimation proxy task, shared by every corpus.

One class replaces the three ``GymProxyTool`` copies. What used to differ is now a hook
or a class attribute:

- :meth:`ProxyToolEnv._default_intrinsics` -- ScanNet has a calibration constant, the
  synthetic worlds derive K from (render size, fov);
- ``TOL_SCALE_WITH_STEP_DEFAULT`` -- Habitat-GS scales the translation step per scene, so
  its success tolerance follows the step instead of the path length.

Per-sample step sizes (``meta.step_translation_m`` and friends) are honoured for every
corpus; rows without them keep the env's configured steps.

Obs types:
  1) reset obs: full instruction + known init/topdown pose + thresholds
  2) step obs (non-answer):
     - "format: ok" + current 6-DoF pose (if camera active) + optional <image> + step counter
     - or "format: error | ..." + step counter
  3) answer obs:
     - answer msg (pred/gt/errors) + current 6-DoF pose + optional <image> + step counter

Info types:
  - reset: static one-time fields (scene/sample/gt_action_seq/thresholds/jsonl_idx)
  - step (non-answer): only {"success": False} or {"success": False, "error": ...}
  - answer: current errors + thresholds + success, plus multi-level success flags
  Every info also carries ``success_no_submit``: whether any OBSERVED camera pose so far
  (the initial view and the view returned at the end of each action turn; never the
  unobserved poses inside a multi-action turn) lies within the success thresholds -- the
  paper's No-Submit criterion (App. B.4), scored on the same rollout.

Protocol knobs (all default to the historical behaviour; ``PaperIVP``'s
``protocol: paper`` preset switches them to the paper's protocol):
  success_inclusive     err <= tol (paper) instead of err < tol
  success_slack         [m, deg] added to both success thresholds (default none): e.g. [0.001, 0.01] lets
                        an answer that copies the printed pose (4 / 2 decimals) of a view on the inclusive
                        boundary succeed -- the printed rounding can move it ~0.09 mm past 0.5 m, beyond
                        the 1e-6 guard. Grades the answer, success_no_submit and the reward alike; the
                        prompt still states the thresholds themselves.
  max_actions_per_turn  at most N actions per reply; over_max_actions: error | truncate
  atomic_turns          validate the whole action list before anything executes
  enforce_max_turns     the env ends an unanswered episode itself after max_turns steps
  success_criterion     submit (default) | no_submit: what ``success`` and the success
                        part of the reward report
  intrinsics_size       (w, h) the dataset K refers to; default: the stored image's size.
                        K is rescaled to ``render_size`` before rendering.
"""
from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from view_agent.envs._common.corpus_schema import (
    ACTION_SPACE_VERSION_KEY,
    DEFAULT_ACTION_SPACE_VERSION,
    LEGACY_ACTION_SPACE_VERSION,
    MOVEMENT_FLAG_KEY,
)
from view_agent.envs._common.data import count_lines, read_jsonl_line_by_index, resolve_rel_image, safe_open_rgb
from view_agent.envs._common.geometry import (
    c2w_extrinsic_to_se3,
    ensure_K4x4,
    fmt_pose6_deg,
    geodesic_angle_deg,
    intrinsics_from_fov,
    multi_level_success_flags,
    parse_get_view_arg_deg,
    parse_multi_level_success_rate,
    resolve_thresholds,
    resolve_thresholds_per_action_len,
    scale_intrinsics,
    smooth_closeness_score,
    within_tolerance,
)
from view_agent.envs._common.frame_cache import cache_dir as frame_cache_dir, cache_max_bytes as frame_cache_max_bytes, save_frame
from view_agent.envs._common.parse import ParsedAction
from view_agent.envs._common.prompts import build_reset_prompt, build_system_prompt
from view_agent.envs._common.tool_env import _ROLL_ACTIONS, ToolEnv


_DEFAULT_TOL_PER_ACTION_LEN = "0.25,15;2:0.5,30;3-5:0.5,30;0.5,30"


class ProxyToolEnv(ToolEnv):
    """Multi-turn tool-use proxy task (active exploration + 6-DoF pose answer)."""

    #: Habitat-GS: tolerance = TOL_STEP_MULTIPLE * per-sample step. Others: by path length.
    TOL_SCALE_WITH_STEP_DEFAULT: bool = False

    def __init__(self, env_config: Dict[str, Any]):
        super().__init__(env_config)
        self.config = env_config

        # --- Dataset ---
        self.jsonl_path = Path(self.config["jsonl_path"])
        assert self.jsonl_path.is_file(), f"jsonl not found: {self.jsonl_path}"
        self.total_lines = int(self.config.get("total_lines") or count_lines(self.jsonl_path))
        assert self.total_lines > 0, "empty jsonl"
        self.dataset_root = self.config.get("dataset_root")

        # --- Runtime ---
        self.current_item: Optional[Dict[str, Any]] = None
        self.current_index: Optional[int] = None
        self.current_step: int = 0
        self.episode_done: bool = False
        self.is_format_correct: bool = True

        self.images: List[Image.Image] = []  # (target, init, topdown)
        self._named_views: Dict[str, Dict[str, Any]] = {}
        self.target_view: Optional[Dict[str, Any]] = None

        self._has_active_camera: bool = False
        self.camera_intrinsics: Optional[np.ndarray] = None

        # --- Rewards ---
        self.format_reward = float(self.config.get("format_reward", 0.1))
        self.per_turn_format_reward = float(self.config.get("per_turn_format_reward", 0.0))
        self.answer_reward = float(self.config.get("answer_reward", 1.0))
        self.answer_close_reward = float(self.config.get("answer_close_reward", 0.0))
        self.give_answer_reward = float(self.config.get("give_answer_reward", 0.0))
        self.single_action_reward = float(self.config.get("single_action_reward", 0.0))
        # Episode-level bonus paid with the answer reward on a successful submission:
        # turn_bonus_reward * (1 - turns_used / max_turns). Fewer turns to the same
        # answer earn more; a failure earns nothing from it. 0 disables it.
        self.turn_bonus_reward = float(self.config.get("turn_bonus_reward", 0.0))

        # --- Prompting / Controls ---
        self.max_turns = int(self.config.get("max_turns", 10))
        # Size of the images handed to the model (dataset views and renders alike). Renders
        # happen at ``render_size`` and are downscaled here; see ``_render_current``.
        self.image_size: Optional[Sequence[int]] = self.config.get("image_size", None)
        self.frame_cache: Optional[Path] = frame_cache_dir(self.config)   # dedup'd frames for pools; None = off
        self.frame_cache_max_bytes = frame_cache_max_bytes(self.config)     # size cap (frame_cache_max_gb, default 20 GB)
        # Response format: ``answer`` (evaluation) or ``free_think`` (training).
        self.format: str = self.config.get("format", "answer")

        # --- Tolerances ---
        # Habitat-GS scales the translation step per scene (0.25 m in a small room, up to
        # 8 m in a plaza), so a FIXED metric tolerance does not mean the same thing across
        # that corpus. ScanNet and AI2-THOR use a 0.5 m step with a 0.5 m tolerance -- ratio
        # 1.0 -- and the comparison is strict, so a pose exactly one step away does not count. When tol_scale_with_step is on the
        # tolerance follows the step and tol_per_action_len is disabled.
        self.tol_scale_with_step = bool(self.config.get("tol_scale_with_step", self.TOL_SCALE_WITH_STEP_DEFAULT))
        self.tol_step_multiple = float(self.config.get("tol_step_multiple", 1.0))
        self.tol_per_action_len = None if self.tol_scale_with_step else self.config.get(
            "tol_per_action_len", _DEFAULT_TOL_PER_ACTION_LEN
        )
        if self.tol_per_action_len is None:
            self.tol_trans_l2_m: Optional[float] = float(self.config.get("tol_trans_l2_m", 1.0))
            self.tol_rot_l2_deg: Optional[float] = float(self.config.get("tol_rot_l2_deg", 30.0))
        else:
            self.tol_trans_l2_m = None
            self.tol_rot_l2_deg = None

        # --- Multi-level thresholds (only emitted in answer info) ---
        self.multi_level_success_rate: Optional[str] = self.config.get(
            "multi_level_success_rate", "1,60;1,90;2,60;2,90;3,60;3,90"
        )
        try:
            self._multi_levels = parse_multi_level_success_rate(self.multi_level_success_rate)
        except Exception as e:
            raise ValueError(f"Invalid multi_level_success_rate='{self.multi_level_success_rate}': {e}")

        # --- Protocol knobs (see the module docstring) ---
        self.success_inclusive = bool(self.config.get("success_inclusive", False))
        self.success_slack = self._parse_success_slack(self.config.get("success_slack", None))
        max_actions = self.config.get("max_actions_per_turn", None)
        self.max_actions_per_turn: Optional[int] = None if max_actions in (None, "", 0) else int(max_actions)
        if self.max_actions_per_turn is not None and self.max_actions_per_turn < 1:
            raise ValueError("max_actions_per_turn must be >= 1 (or null for no limit)")
        self.over_max_actions = str(self.config.get("over_max_actions", "error"))
        if self.over_max_actions not in ("error", "truncate"):
            raise ValueError("over_max_actions must be 'error' or 'truncate'")
        self.atomic_turns = bool(self.config.get("atomic_turns", False))
        if self.atomic_turns and not self.action_only_mode:
            # Up-front validation assumes the camera is live from reset (action-only mode);
            # select_view/get_view turns would need a simulated activation.
            raise ValueError("atomic_turns requires action_only_mode")
        self.enforce_max_turns = bool(self.config.get("enforce_max_turns", False))
        self.success_criterion = str(self.config.get("success_criterion", "submit"))
        if self.success_criterion not in ("submit", "no_submit"):
            raise ValueError("success_criterion must be 'submit' or 'no_submit'")
        self._observed_poses: List[np.ndarray] = []
        self._no_submit_hit: bool = False

        # --- Intrinsics ---
        self._override_K = self.config.get("camera_intrinsics_override", None)
        if self._override_K is not None:
            self._override_K = ensure_K4x4(np.array(self._override_K, dtype=np.float64))
        self.fix_intrinsics = bool(self.config.get("fix_intrinsics", True))
        self._default_K = self._default_intrinsics() if self.fix_intrinsics else None
        # Size (w, h) the dataset's K describes. None: the stored image of the same view
        # (512 for the 512-pixel corpora, 256 for a natively-256 one).
        size = self.config.get("intrinsics_size", None)
        self.intrinsics_size: Optional[Tuple[int, int]] = None if not size else (int(size[0]), int(size[1]))

    # ------------------------------------------------------------------ corpus hook
    def _default_intrinsics(self) -> np.ndarray:
        """4x4 K used when the dataset row carries none (or fix_intrinsics is on).

        Default: derived from render size + fov kept in env_config (512 / 90 matches the
        synthetic data generators). ScanNet overrides with its calibration constant.
        """
        width = int(self.config.get("render_width", 512))
        height = int(self.config.get("render_height", 512))
        fov = float(self.config.get("render_fov", 90.0))
        return ensure_K4x4(intrinsics_from_fov(width, height, fov))

    def _default_intrinsics_size(self) -> Tuple[int, int]:
        """(w, h) the K of :meth:`_default_intrinsics` describes."""
        return int(self.config.get("render_width", 512)), int(self.config.get("render_height", 512))

    def _to_render_K(self, K: np.ndarray, K_size: Optional[Sequence[int]]) -> np.ndarray:
        """``K`` (describing a ``K_size`` image) re-expressed for ``render_size``.

        Every backend derives the field of view from K against the requested width, so a
        512-pixel K rendered at 256 pixels would show half the fov. Equal sizes: unchanged.
        """
        K = ensure_K4x4(K)
        if K_size is None or tuple(int(x) for x in K_size) == tuple(int(x) for x in self.render_size):
            return K
        return scale_intrinsics(K, K_size, self.render_size)

    # ------------------------------------------------------------------ ToolEnv hook
    def _get_view_dict(self) -> Dict[str, Any]:
        return self._named_views

    async def system_prompt(self) -> Dict[str, Any]:
        obs_str = build_system_prompt(
            tool_instruction=self._tool_instruction, max_turns=self.max_turns, format_name=self.format,
        )
        return {"obs_str": obs_str}

    # ------------------------------------------------------------------ info builders
    def _info_reset(self, item: Dict[str, Any], idx: int) -> Dict[str, Any]:
        """Reset info: static fields only."""
        pos_thr_m, ang_thr_deg = resolve_thresholds(item, self.tol_trans_l2_m, self.tol_rot_l2_deg)
        info = {
            "success": False,
            "scene_id": item.get("scene_id"),
            "sample_id": item.get("sample_id"),
            # Static identity travels beside the transcript, never inside the
            # model-visible prompt. VAGEN treats this dictionary as opaque and writes its
            # keys into the rollout artifact for offline consumers (graph building).
            "rollout_metadata": {
                "scene_id": item.get("scene_id"),
                "sample_id": item.get("sample_id"),
                "jsonl_idx": idx,
            },
            "gt_action_seq": item.get("gt_action_seq"),
            "pos_threshold_m": float(pos_thr_m),
            "ang_threshold_deg": float(ang_thr_deg),
            "jsonl_idx": idx,
            MOVEMENT_FLAG_KEY: not self.camera_local_movement,
            ACTION_SPACE_VERSION_KEY: (LEGACY_ACTION_SPACE_VERSION if self.camera_local_movement
                                       else DEFAULT_ACTION_SPACE_VERSION),
        }
        if self._logs_no_submit():   # the initial view already inside the thresholds
            info["success_no_submit"] = bool(getattr(self, "_no_submit_hit", False))
        return info

    def _info_step(self, success: bool = False, error: Optional[str] = None) -> Dict[str, Any]:
        hit = bool(getattr(self, "_no_submit_hit", False))
        if getattr(self, "success_criterion", "submit") == "no_submit":
            success = hit
        d: Dict[str, Any] = {"success": bool(success), "format_correct": bool(getattr(self, "_turn_format_ok", True))}
        if self._logs_no_submit():
            d["success_no_submit"] = hit
        if error is not None:
            d["error"] = str(error)
        return d

    def _info_answer(self, success: bool, metrics: Dict[str, Any]) -> Dict[str, Any]:
        """``success`` is the episode verdict under ``success_criterion``; ``success_submit``
        is always the submitted pose's own verdict."""
        info = {
            "success": bool(success),
            "success_submit": bool(metrics.get("success_submit", success)),
            "format_correct": bool(getattr(self, "_turn_format_ok", True)),
            "pos_err_m": float(metrics["pos_err_m"]),
            "ang_err_deg": float(metrics["ang_err_deg"]),
            "pos_threshold_m": float(metrics["pos_threshold_m"]),
            "ang_threshold_deg": float(metrics["ang_threshold_deg"]),
        }
        if "success_slack" in metrics:
            info["success_slack"] = list(metrics["success_slack"])
        if self._logs_no_submit():
            info["success_no_submit"] = bool(getattr(self, "_no_submit_hit", False))
        if getattr(self, "_multi_levels", None):
            info.update(multi_level_success_flags(info["pos_err_m"], info["ang_err_deg"], self._multi_levels,
                                                  inclusive=getattr(self, "success_inclusive", False)))
        return info

    def _logs_no_submit(self) -> bool:
        """Observed poses are recorded by this class's ``step``; an env with its own step
        loop (the structured IVP) does not record them, so it reports no No-Submit verdict."""
        return type(self).step is ProxyToolEnv.step

    # ------------------------------------------------------------------ small helpers
    def _reset_runtime(self) -> None:
        self.episode_done = False
        self.current_step = 0
        self.current_item = None
        self.current_index = None
        self.images.clear()
        self._named_views.clear()
        self.target_view = None
        self._has_active_camera = False
        self.camera_intrinsics = None
        self._observed_poses = []
        self._no_submit_hit = False

    def _set_active_intrinsics(self, K: np.ndarray) -> None:
        self.camera_intrinsics = ensure_K4x4(K)

    def _pose_errors(self, pose6: Sequence[float]) -> Tuple[float, float]:
        """(position error m, geodesic rotation error deg) of a model-frame pose vs the target."""
        assert self.target_view is not None
        target = np.asarray(self.target_view["c2w_se3_deg"], dtype=np.float64)
        pose6 = np.asarray(pose6, dtype=np.float64)
        return float(np.linalg.norm(pose6[:3] - target[:3])), float(geodesic_angle_deg(pose6[3:], target[3:]))

    @staticmethod
    def _parse_success_slack(value: Any) -> Tuple[float, float]:
        """``success_slack``: None (default) = no slack, else [position m, rotation deg], both >= 0."""
        if value is None or value == "" or value == 0:
            return 0.0, 0.0
        if isinstance(value, (int, float, str)) or len(value) != 2:
            raise ValueError(f"success_slack must be [position m, rotation deg], got {value!r}")
        slack = (float(value[0]), float(value[1]))
        if not all(math.isfinite(x) and x >= 0.0 for x in slack):
            raise ValueError(f"success_slack values must be finite and >= 0, got {value!r}")
        return slack

    def _within_thresholds(self, pos_err_m: float, ang_err_deg: float, pos_thr_m: float, ang_thr_deg: float) -> bool:
        slack_m, slack_deg = getattr(self, "success_slack", (0.0, 0.0))
        return (within_tolerance(pos_err_m, pos_thr_m + slack_m, inclusive=self.success_inclusive)
                and within_tolerance(ang_err_deg, ang_thr_deg + slack_deg, inclusive=self.success_inclusive))

    def _record_observed_pose(self) -> None:
        """Log the pose of a view the agent was just shown (No-Submit scoring)."""
        if not self._has_active_camera or self.target_view is None or self.current_item is None:
            return
        pose6 = self.current_pose6()
        self._observed_poses.append(pose6)
        if not self._no_submit_hit:
            self._no_submit_hit = self._within_thresholds(*self._pose_errors(pose6), *self._current_thresholds())

    def _check_turn(self, actions: List[ParsedAction]) -> Tuple[Optional[str], List[ParsedAction]]:
        """Turn-level checks before anything executes. Returns ``(error, actions to run)``.

        The action budget: over ``max_actions_per_turn`` the turn is a format error, or with
        ``over_max_actions: truncate`` only the first N run (and the format bonus is lost).
        With ``atomic_turns`` every action is validated up front -- a reply is either run
        completely or not at all, so a bad action late in the list can never move the camera
        without an observation, and No-Submit sees every pose the agent reached.
        """
        n = self.max_actions_per_turn
        if n is not None and len(actions) > n:
            if self.over_max_actions == "error":
                return f"at most {n} actions are allowed per turn, got {len(actions)}", actions
            self.is_format_correct = self._turn_format_ok = False
            actions = actions[:n]
        if not self.atomic_turns:
            return None, actions
        if not actions:
            return "no action given", actions
        if sum(a.name == "submit" for a in actions) > 1:
            return "at most one answer(...) per turn", actions
        for a in actions:   # action-only mode (enforced at init): navigation actions and answer
            err = self._validate_action(a)
            if err:
                return err, actions
            if a.name == "submit":
                pose = parse_get_view_arg_deg(a.arg) if isinstance(a.arg, str) else None
                if pose is None or not all(math.isfinite(x) for x in pose):
                    return "answer requires 6 plain numbers: tx,ty,tz,rx,ry,rz (DEGREES)", actions
                break   # the episode ends at the answer; anything after it never runs
            if a.name in self._keymap:
                if not self._roll_enabled and a.name in _ROLL_ACTIONS:
                    return f"action disabled by allow_rotate=false: {a.name}", actions
                if self.continuous_actions:
                    magnitude, note = self._parse_magnitude(a)
                    if magnitude is None:
                        return note, actions
                elif a.arg:
                    return f"{a.name} takes no argument", actions
        return None, actions

    def _validate_action(self, a: ParsedAction) -> Optional[str]:
        if self.action_only_mode and a.name not in self._action_only_allowed:
            return f"action must be one of {self._action_only_allowed}"
        if a.name not in self._action_full:
            return f"action must be one of {self._action_full}"
        if a.name in self._keymap and not self._has_active_camera:
            return "Call select_view(view_name) or get_view(tx,ty,tz,rx,ry,rz) before moving/rotating the camera."
        return None

    async def _render_current(self, width: Optional[int] = None, height: Optional[int] = None) -> Image.Image:
        """Render the active camera at ``render_size``; ``_obs`` resizes to ``image_size``.

        Every backend derives its field of view from K against the requested width, so the
        active K is the dataset's K re-expressed for ``render_size`` (``_to_render_K``): a
        512-pixel K rendered at 256 pixels unscaled would crop the view to half the fov.
        ``render_size == image_size`` renders natively at the observation size.
        """
        assert self._has_active_camera, "camera not activated"
        E_c2w = self.view_engine.get_pose(mode="c2w")
        assert self.camera_intrinsics is not None, "active intrinsics not set"
        img = await self.render_image_from_cam_param(self.camera_intrinsics, E_c2w, width=width, height=height)
        if img.mode != "RGB":
            img = img.convert("RGB")   # the service may send RGBA (opaque); stored views are RGB
        if self.frame_cache is not None and self.current_item is not None and width is None and height is None:
            # keep one copy per (scene, pose) at the observation size for the trajectory pools
            save_frame(self.frame_cache, str(self.current_item.get("scene_id")), self._pose6_of(E_c2w), img, self.image_size,
                       max_bytes=self.frame_cache_max_bytes)
        return img

    def _current_pose_block(self) -> Optional[str]:
        if not self._has_active_camera:
            return None
        if str(self.config.get("pose_readout", "every_turn")) == "initial_only":
            # No-Pose protocol variant: the initial pose is given in the reset prompt, later
            # observations return no pose (evaluation-only ablation).
            return "Current camera 6-DoF: not returned (dead-reckon from the initial pose and your actions)"
        se3_deg = self.current_pose6()
        return "\n".join(["Current camera 6-DoF (c2w, Euler XYZ, DEGREES):", fmt_pose6_deg(se3_deg)])

    def _current_thresholds(self) -> Tuple[float, float]:
        assert self.current_item is not None
        position, rotation = resolve_thresholds(self.current_item, self.tol_trans_l2_m, self.tol_rot_l2_deg)
        return float(position), float(rotation)

    # ------------------------------------------------------------------ obs builders
    def _build_reset_obs_str(self, item: Dict[str, Any]) -> str:
        scene_line = f"You're in the scene {item.get('scene_id')}." if item.get("scene_id") else ""

        if self.action_only_mode:
            q_text = (
                "Please study the target view <image>, the initial view <image>, "
                "and the top-down view <image>.\n"
                "You start from the initial view. Move toward the target view using actions"
            )
            available_names = None
        else:
            q_text = (
                "Now please estimate the camera pose of the target view <image>.\n"
                "You can start by selecting the initial view <image> or the top-down view <image>."
            )
            available_names = list(self._named_views.keys()) or None

        if scene_line:
            q_text = scene_line + "\n" + q_text

        parts: List[str] = [build_reset_prompt(q_text, "", available_names)]
        if "init_view" in self._named_views:
            parts += ["Initial view camera 6-DoF (c2w, Euler XYZ, DEGREES):",
                      fmt_pose6_deg(self._named_views["init_view"]["c2w_se3_deg"])]
        if "top_down_view" in self._named_views:
            parts += ["Top-down view camera 6-DoF (c2w, Euler XYZ, DEGREES):",
                      fmt_pose6_deg(self._named_views["top_down_view"]["c2w_se3_deg"])]

        pos_thr_m, ang_thr_deg = resolve_thresholds(item, self.tol_trans_l2_m, self.tol_rot_l2_deg)
        parts += [
            f"Success thresholds: position error <= {pos_thr_m}m, rotation error <= {ang_thr_deg}°",
            f"Step {self.current_step + 1}/{self.max_turns}",
        ]
        return "\n".join(parts)

    def _build_step_obs_str(self, ok: bool, error_msg: Optional[str] = None) -> str:
        lines: List[str] = []
        if ok:
            lines.append("format: ok")
            pose_block = self._current_pose_block()
            if pose_block:
                lines.append(pose_block)
        else:
            lines.append(f"format: error | {error_msg or ''}".rstrip())
        lines.append(f"Step {self.current_step + 1}/{self.max_turns}")
        return "\n".join(lines)

    def _build_answer_obs_str(self, answer_msg: str) -> str:
        lines: List[str] = [answer_msg]
        pose_block = self._current_pose_block()
        if pose_block:
            lines.append(pose_block)
        lines.append(f"Step {self.current_step + 1}/{self.max_turns}")
        return "\n".join(lines)

    @staticmethod
    def _inject_image_tag(obs_str: str, has_image: bool) -> str:
        """Insert '<image>' before the Step line if an image is present."""
        if not has_image:
            return obs_str
        return obs_str.replace("\nStep ", "\n<image>\nStep ", 1)

    # ------------------------------------------------------------------ per-sample setup
    def _apply_sample_meta(self, item: Dict[str, Any]) -> None:
        """Validate the action space and take per-sample step sizes from the row.

        The action step is a property of the SAMPLE in Habitat-GS: that corpus scales it
        per scene, from a 23 m room to a 538 m plaza. Take it from the row and reconfigure
        the camera, or the agent is told one step size, moves another, and chases a target
        built with a third -- silently, with every render looking fine. Rows from the
        other corpora carry no step fields and are unaffected.
        """
        meta = item.get("meta") or {}
        declared_mode = meta.get(MOVEMENT_FLAG_KEY)
        if declared_mode is not None and bool(declared_mode) == self.camera_local_movement:
            raise ValueError(
                "Dataset/action-space mismatch: row declares "
                f"{MOVEMENT_FLAG_KEY}={bool(declared_mode)}, but the environment "
                f"is configured with camera_local_movement={self.camera_local_movement}."
            )

        step_t = meta.get("step_translation_m")
        step_r = meta.get("step_rotation_deg")
        pitch = meta.get("pitch_limit_deg")
        if step_t is not None:
            self.step_translation = float(step_t)
        if step_r is not None:
            self.step_rotation_deg = float(step_r)
        if pitch is not None:
            self.pitch_limit_deg = float(pitch)
        if step_t is not None or step_r is not None or pitch is not None:
            self.view_engine.configure_steps(
                step_translation=None if step_t is None else float(step_t),
                step_rotation_deg=None if step_r is None else float(step_r),
                pitch_limit_deg=None if pitch is None else float(pitch),
            )
            # The prompt quotes these, and it is cached on first access.
            self._invalidate_prompt_cache()

        if self.tol_scale_with_step and step_t is not None:
            self.tol_trans_l2_m = self.tol_step_multiple * float(step_t)
            self.tol_rot_l2_deg = self.tol_step_multiple * float(
                step_r if step_r is not None else self.step_rotation_deg
            )
        elif self.tol_per_action_len:
            gt_action_seq = item.get("gt_action_seq") or meta.get("gt_action_seq_letters") or []
            self.tol_trans_l2_m, self.tol_rot_l2_deg = resolve_thresholds_per_action_len(
                self.tol_per_action_len, len(gt_action_seq)
            )

    def _load_sample_views(self, item: Dict[str, Any]) -> None:
        """Load target/init/topdown images and poses (tolerating partial schemas)."""
        details = item["image_detail"]
        stored_sizes: Dict[str, Tuple[int, int]] = {}
        for nm in ("target_view", "init_view", "top_down_view"):
            if nm in details and details[nm].get("path"):
                p = resolve_rel_image(self.jsonl_path, details[nm]["path"], self.dataset_root)
                img = safe_open_rgb(p)
                self.images.append(img)
                if img is not None:
                    stored_sizes[nm] = img.size

        for name, pack in details.items():
            if not isinstance(pack, dict) or pack.get("c2w_extrinsics") is None:
                continue
            E_c2w = np.array(pack["c2w_extrinsics"], dtype=np.float64)
            K_raw = pack.get("c2w_intrinsics")
            if K_raw is None or self.fix_intrinsics:
                K = self._default_K if self.fix_intrinsics else self._default_intrinsics()
                K_size = self._default_intrinsics_size()
            else:
                # The row's K describes the stored image of this view (or intrinsics_size).
                K = ensure_K4x4(np.array(K_raw, dtype=np.float64))
                K_size = self.intrinsics_size or stored_sizes.get(str(name)) or tuple(self.render_size)
            K = self._to_render_K(K, K_size)
            dp = {
                "c2w_extrinsic": E_c2w,
                "c2w_se3_deg": self._pose6_of(E_c2w),
                "K": K,
            }
            if name == "target_view":
                self.target_view = dp
            else:
                self._named_views[str(name)] = dp

    # ------------------------------------------------------------------ lifecycle
    async def reset(self, seed: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        assert seed is not None, "reset(seed) requires an integer seed."
        self._reset_runtime()

        idx = seed % self.total_lines
        item = read_jsonl_line_by_index(self.jsonl_path, idx)
        self.current_item = item
        self.current_index = idx

        self._apply_sample_meta(item)
        self._load_sample_views(item)

        # Camera state at reset.
        if self.action_only_mode and "init_view" in self._named_views:
            init_view = self._named_views["init_view"]
            self.view_engine.reset(init_view["c2w_extrinsic"])
            self._set_active_intrinsics(init_view["K"])
            self._has_active_camera = True
            self._record_observed_pose()   # the initial view counts for No-Submit
        else:
            self.view_engine.reset(None)

        self.renderer.set_scene(item.get("scene_id"))

        obs = self._obs(self._build_reset_obs_str(item), self.images)
        info = self._info_reset(item, idx)
        self.is_format_correct = True  # Only give format reward at the end
        return obs, info

    async def step(self, action_str: str) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        self.current_step += 1

        if self.episode_done:
            obs = self._obs(self._build_step_obs_str(ok=False, error_msg="episode_done"), [])
            return obs, 0.0, True, self._info_step(False, "episode_done")

        assert self.current_item is not None, "Call reset() before step()."
        item = self.current_item
        self._turn_format_ok = True   # this turn's verdict (info["format_correct"]); the episode's is is_format_correct

        ok, actions = self._parse_action_str(action_str, format=self.format)
        if not ok:  # no format reward if parsing failed
            return self._format_error_step("no <answer>...</answer> with a valid action list")
        turn_error, actions = self._check_turn(actions)
        if turn_error:
            return self._format_error_step(turn_error)

        total_reward = 0.0
        need_render = False
        last_render: Optional[Image.Image] = None

        for a in actions:
            if a.name == "get_view" and isinstance(a.arg, str):
                parsed = parse_get_view_arg_deg(a.arg)
                if parsed is None:
                    return self._format_error_step("get_view requires tx,ty,tz,rx,ry,rz (DEGREES)")
                a = ParsedAction(name="get_view", arg=parsed)

            err = self._validate_action(a)
            if err:
                return self._format_error_step(err)

            if a.name == "submit":
                success, metrics, msg = self._grade_answer_pose(a.arg, item)
                if not metrics:
                    return self._format_error_step(msg)
                metrics["success_submit"] = bool(success)
                if self.success_criterion == "no_submit":
                    # No-Submit: same dynamics, but the episode (and the success part of
                    # its reward) is scored on the observed poses, not the submission.
                    success = self._no_submit_hit

                closeness = float(metrics.get("pose_closeness", 0.0) or 0.0)
                answer_bonus = self.answer_reward if success else 0.0
                close_bonus = (self.answer_close_reward * closeness) if self.answer_close_reward > 0.0 else 0.0
                total_reward = total_reward + answer_bonus + close_bonus + self.give_answer_reward
                if self.is_format_correct:
                    total_reward += self.format_reward
                if len(actions) == 1 and self.single_action_reward:
                    total_reward += self.single_action_reward
                self.episode_done = True

                if need_render:
                    last_render = await self._render_current()

                obs_str = self._build_answer_obs_str(msg)
                imgs = [last_render] if last_render is not None else []
                obs_str = self._inject_image_tag(obs_str, has_image=bool(imgs))
                return self._obs(obs_str, imgs), total_reward, True, self._info_answer(success, metrics)

            result = self._execute_action(a)
            if not result["success"]:
                return self._format_error_step(str(result["result"]))
            need_render = need_render or bool(result["need_render"])

            # Side effects: activate camera intrinsics after select_view/get_view.
            if a.name == "select_view" and a.arg in self._named_views:
                self._set_active_intrinsics(self._named_views[a.arg]["K"])
                self._has_active_camera = True
            elif a.name == "get_view":
                if self.camera_intrinsics is None:
                    K = (self._override_K if self._override_K is not None
                         else self._to_render_K(self._default_intrinsics(), self._default_intrinsics_size()))
                    self._set_active_intrinsics(K)
                self._has_active_camera = True

        if need_render:
            last_render = await self._render_current()
            self._record_observed_pose()   # the agent sees this view: No-Submit counts it

        obs_str = self._build_step_obs_str(ok=True)
        imgs = [last_render] if last_render is not None else []
        obs_str = self._inject_image_tag(obs_str, has_image=bool(imgs))
        total_reward += self.per_turn_format_reward
        if len(actions) == 1 and self.single_action_reward:
            total_reward += self.single_action_reward
        done = self._out_of_turns()
        return self._obs(obs_str, imgs), total_reward, done, self._step_info(None, truncated=done)

    def _format_error_step(self, msg: str) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        self.is_format_correct = self._turn_format_ok = False
        obs = self._obs(self._build_step_obs_str(ok=False, error_msg=msg), [])
        done = self._out_of_turns()
        return obs, 0.0, done, self._step_info(msg, truncated=done)

    def _out_of_turns(self) -> bool:
        """With ``enforce_max_turns``, an unanswered episode ends after ``max_turns`` steps
        (the budget includes the answer turn). Off: the runner's turn limit decides."""
        if self.enforce_max_turns and self.current_step >= self.max_turns:
            self.episode_done = True
            return True
        return False

    def _step_info(self, error: Optional[str], *, truncated: bool) -> Dict[str, Any]:
        info = self._info_step(False, error)
        if truncated:
            info["truncated"] = True   # out of turns: truncation, not termination (see VAGEN TurnLimit)
        return info

    # ------------------------------------------------------------------ grading
    def _grade_answer_pose(self, answer_arg: Any, item: Dict[str, Any]) -> Tuple[bool, Dict[str, Any], str]:
        if isinstance(answer_arg, str):
            parsed = parse_get_view_arg_deg(answer_arg)
            if parsed is None:
                return False, {}, "answer requires tx,ty,tz,rx,ry,rz (DEGREES)"
            pred = np.array(parsed, dtype=np.float64)
        elif isinstance(answer_arg, (list, tuple, np.ndarray)) and len(answer_arg) == 6:
            try:
                pred = np.array([float(x) for x in answer_arg], dtype=np.float64)
            except Exception:
                return False, {}, "answer values must be numeric (tx,ty,tz,rx,ry,rz)"
        else:
            return False, {}, "answer requires 6 numbers (tx,ty,tz,rx,ry,rz)"

        target = self.target_view["c2w_se3_deg"] if self.target_view is not None else None
        if target is None:
            return False, {}, "No target_view in the datapoint."
        target = np.array(target, dtype=np.float64)

        pos_thr_m, ang_thr_deg = resolve_thresholds(item, self.tol_trans_l2_m, self.tol_rot_l2_deg)
        pos_err_m, ang_err_deg = self._pose_errors(pred)
        # Default strict: an error exactly at the tolerance is NOT a success (since
        # 2026-09-21; the rule was <= before, which let a pose one translation plus one
        # rotation away from the target -- 0.5 m and 30 degrees, i.e. the start pose of some
        # 2-action items -- count as solved). success_inclusive restores <=, the paper's
        # rule (Sec. 2.3: "including the threshold boundaries"). Either way a 1e-6 guard
        # keeps float noise from moving a pose that sits exactly on the boundary.
        success = self._within_thresholds(pos_err_m, ang_err_deg, pos_thr_m, ang_thr_deg)

        msg = (
            f"[answer] pred={fmt_pose6_deg(pred.tolist())} | "
            f"gt={fmt_pose6_deg(target.tolist())} | "
            f"pos_err={pos_err_m:.3f}m --> {pos_thr_m:.3f}m, "
            f"ang_err={ang_err_deg:.3f}° --> {ang_thr_deg:.3f}°"
        )
        pos_close = smooth_closeness_score(pos_err_m, pos_thr_m)
        ang_close = smooth_closeness_score(ang_err_deg, ang_thr_deg)
        pose_close = float(max(0.0, min(1.0, pos_close * ang_close)))
        msg += f", closeness={pose_close:.3f} -> success={success}"

        metrics = {
            "pos_err_m": pos_err_m,
            "ang_err_deg": ang_err_deg,
            "pos_threshold_m": float(pos_thr_m),
            "ang_threshold_deg": float(ang_thr_deg),
            "pose_closeness": pose_close,
        }
        if any(getattr(self, "success_slack", (0.0, 0.0))):
            metrics["success_slack"] = list(self.success_slack)     # only when set: default dumps are unchanged
        return success, metrics, msg


__all__ = ["ProxyToolEnv"]
