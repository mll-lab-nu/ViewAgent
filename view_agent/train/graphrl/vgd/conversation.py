"""Multi-turn IVP conversations produced by the training environment itself.

The SFT conversations must be exactly what the model sees at RL / evaluation time under the
``concat`` harness: the env's system prompt, its reset observation (target / initial /
top-down views + poses + thresholds + ``Step 1/10``), and after every turn its observation
(``format: ok`` + current pose + ``<image>`` + ``Step k/10``). Rather than re-typing those
strings, every text here comes out of an offline instance of the training env class built
from the training env config:

- a synthetic dataset row is written per sample (initial view = path start node, target =
  path end node, the scene's top-down view, ``gt_action_seq`` = the path's actions);
- ``env.reset(i)`` gives the first user message, ``env.step(<think>..</think><action>..)``
  replays the recorded actions with the env's own camera model and gives every following
  user message, and the final ``answer(...)`` is graded by the env (must succeed);
- the renderer is replaced by ``FrameServer``, which hands the env the stored node image for
  the pose the env reached (no render service is needed). A pose that does not match the
  expected node exactly (merge drift, see ``replay``) is either rendered through a fallback
  renderer or makes the sample invalid -- the policy is the caller's.

The harness turns each observation into ``{"role": "user", "content": obs_str}`` with the
images in order, and keeps every response verbatim, so the ShareGPT messages below with
``<image>`` placeholders map 1:1 onto VAGEN's messages (golden-tested in
``tests/test_prompt_golden.py``).
"""
from __future__ import annotations

import asyncio
import copy
import importlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

DEFAULT_ENV_CLASS = "view_agent.envs.scannet.scannet_ivp.env.ScanNetIVP"

# The training env config: the paper's IVP protocol in the default setting (``PAPER_PROTOCOL`` in
# ``view_agent/envs/_common/ivp_paper.py``: 10 actions (no roll), 0.5 m / 30 deg, snapping,
# pitch clamp +-60, <= 4 actions per turn, 10 turns, inclusive 0.5 m / 30 deg, 1[success] +
# 0.1 format, native 256 px). The controller passes the experiment's ``env.config`` (the same
# dict the RL yamls get) instead, so the two cannot drift.
DEFAULT_ENV_CONFIG: Dict[str, Any] = {"protocol": "paper"}


def effective_env_config(env_config: Dict[str, Any]) -> Dict[str, Any]:
    """``env_config`` with its ``protocol`` preset filled in -- what the env actually runs."""
    from view_agent.envs._common.ivp_paper import apply_protocol_preset

    return apply_protocol_preset(dict(env_config))


# Keys of a dataset row's ``meta`` that describe the PAIR rather than the scene/action space.
_PAIR_META_KEYS = {"gt_action_seq_letters", "gt_action_seq", "gt_action_seq_names", "view_distance", "pair_id", "d",
                   "band", "view_pair", "distractor_ops", "image_quality"}

ACTION_LETTER = {
    "move_forward": "w", "move_backward": "s", "move_left": "a", "move_right": "d",
    "move_up": "y", "move_down": "h", "turn_left": "q", "turn_right": "e",
    "look_up": "r", "look_down": "f", "rotate_ccw": "t", "rotate_cw": "g",
}


def env_config_from(cfg: Dict[str, Any], record: Optional[Dict[str, Any]] = None,
                    jsonl: Optional[str] = None) -> Dict[str, Any]:
    """The training env config of an experiment config: ``env.config`` + data paths + render
    service (+ ``vgd_record``). One function for the RL yamls, the collector and the tools."""
    c = copy.deepcopy((cfg.get("env") or {}).get("config") or DEFAULT_ENV_CONFIG)
    data = cfg.get("data") or {}
    c["jsonl_path"] = jsonl or data.get("train_jsonl")
    if data.get("client_url"):
        c["client_url"] = data["client_url"]
    elif data.get("client_url_file"):
        c["client_url_file_path"] = data["client_url_file"]
    if data.get("dataset_root"):
        c["dataset_root"] = data["dataset_root"]
    if record:
        c["vgd_record"] = record
    return c


def import_object(path: str):
    mod, _, attr = path.replace(":", ".").rpartition(".")
    return getattr(importlib.import_module(mod), attr)


def run_sync(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    raise RuntimeError("run_sync called inside a running event loop; await the coroutine instead")


class InexactReplay(RuntimeError):
    """The env reached a pose the sample has no stored view for."""


class FrameServer:
    """A ``Renderer`` that serves stored frames by pose.

    ``expect(frames)`` queues ``(pose6, image)`` pairs for the next renders in order; a
    render request must match the head of the queue within ``tol`` (m, deg), else
    ``fallback(scene, pose6, K, c2w, w, h)`` renders it, or ``InexactReplay`` is raised.
    """

    def __init__(self, env, fallback: Optional[Callable[..., Image.Image]] = None,
                 tol: Tuple[float, float] = (1e-4, 1e-3)):
        self.env = env
        self.fallback = fallback
        self.tol = tol
        self.scene: Optional[str] = None
        self.queue: List[Tuple[List[float], Any]] = []
        self.served: List[Dict[str, Any]] = []

    def expect(self, frames: Sequence[Tuple[Sequence[float], Any]]) -> None:
        self.queue = [(list(map(float, p)), img) for p, img in frames]
        self.served = []

    def set_scene(self, scene_id):
        self.scene = scene_id

    async def render_image_from_cam_param(self, camera_intrinsics, camera_extrinsics, width=512, height=512):
        from view_agent.train.graphrl.vgd.geometry import pos_dist, rot_dist

        pose = [float(x) for x in self.env._pose6_of(np.asarray(camera_extrinsics, dtype=np.float64))]
        if self.queue:
            want, img = self.queue[0]
            if pos_dist(pose, want) < self.tol[0] and rot_dist(pose, want) < self.tol[1]:
                self.queue.pop(0)
                pil = img if isinstance(img, Image.Image) else Image.open(img).convert("RGB")
                self.served.append({"pose": pose, "image": img if not isinstance(img, Image.Image) else None})
                return pil
        if self.fallback is not None:
            pil = self.fallback(self.scene, pose, camera_intrinsics, camera_extrinsics, width, height)
            if asyncio.iscoroutine(pil):
                pil = await pil
            if self.queue:
                self.queue.pop(0)
            self.served.append({"pose": pose, "image": None, "rendered": True})
            return pil
        raise InexactReplay(f"no stored view for pose {np.round(pose, 4).tolist()} in {self.scene}")

    async def render_tasks(self, tasks):
        raise NotImplementedError("FrameServer serves single views only")

    async def close(self):
        return None


def image_size_of(path) -> Optional[Tuple[int, int]]:
    """(w, h) of an image file (header only); None when unreadable."""
    if path is None:
        return None
    try:
        with Image.open(path) as im:
            return int(im.size[0]), int(im.size[1])
    except Exception:  # noqa: BLE001
        return None


def k_for_size(K, from_size: Optional[Sequence[int]], to_size: Optional[Sequence[int]]):
    """A row K (describing a ``from_size`` image) re-expressed for ``to_size`` (list form)."""
    if K is None or from_size is None or to_size is None or tuple(from_size) == tuple(to_size):
        return K
    from view_agent.envs._common.geometry import scale_intrinsics

    return scale_intrinsics(np.asarray(K, dtype=np.float64), from_size, to_size).tolist()


class SceneIndex:
    """Per scene: the top-down view (path, c2w, K) and a template row (meta, intrinsics)."""

    def __init__(self, jsonl_paths: Sequence[str], dataset_root: Optional[str] = None):
        from view_agent.envs._common.data import resolve_rel_image

        self.scenes: Dict[str, Dict[str, Any]] = {}
        for jp in jsonl_paths:
            jp = Path(jp)
            with open(jp, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    sid = row.get("scene_id")
                    if sid in self.scenes:
                        continue
                    det = row.get("image_detail") or {}
                    td = det.get("top_down_view") or {}
                    init = det.get("init_view") or {}
                    init_path = resolve_rel_image(jp, init["path"], dataset_root) if init.get("path") else None
                    self.scenes[sid] = {
                        "topdown_path": str(resolve_rel_image(jp, td["path"], dataset_root).resolve()) if td.get("path") else None,
                        "topdown_c2w": td.get("c2w_extrinsics"),
                        "topdown_K": td.get("c2w_intrinsics"),
                        "view_K": init.get("c2w_intrinsics"),
                        "view_K_size": image_size_of(init_path),    # the K describes the stored image
                        "meta": {k: v for k, v in (row.get("meta") or {}).items() if k not in _PAIR_META_KEYS},
                    }

    def __contains__(self, scene: str) -> bool:
        return scene in self.scenes

    def __getitem__(self, scene: str) -> Dict[str, Any]:
        return self.scenes[scene]


class EnvFactory:
    """Offline instances of the training env class (``FrameServer`` instead of a renderer)."""

    def __init__(self, env_class: str = DEFAULT_ENV_CLASS, env_config: Optional[Dict[str, Any]] = None):
        self.env_class = env_class
        cfg = copy.deepcopy(DEFAULT_ENV_CONFIG if env_config is None else env_config)
        for k in ("vgd_record", "frame_cache", "frame_cache_max_gb", "state_reward"):
            cfg.pop(k, None)
        cfg.setdefault("client_url", "http://unused.invalid")
        self.env_config = cfg

    def make(self, jsonl_path: Path, fallback=None):
        cls = import_object(self.env_class)
        cfg = dict(self.env_config)
        cfg["jsonl_path"] = str(jsonl_path)
        cfg.pop("client_url_file_path", None)
        cfg.pop("total_lines", None)
        env = cls(env_config=cfg)
        env.renderer = FrameServer(env, fallback=fallback)
        return env

    @property
    def max_turns(self) -> int:
        return int(effective_env_config(self.env_config).get("max_turns", 10))


class EnvRenderer:
    """Renders a pose exactly as the env would for an observation: its renderer, the scene
    row's K re-expressed for ``render_size`` the way ``ProxyToolEnv._load_sample_views``
    does, RGB, then its resize to the observation size. Needs the render service
    (``client_url`` / ``client_url_file_path`` of the env config)."""

    def __init__(self, env_class: str = DEFAULT_ENV_CLASS, env_config: Optional[Dict[str, Any]] = None,
                 work_dir: Optional[Path] = None, client_url: Optional[str] = None,
                 scenes: Optional["SceneIndex"] = None):
        import tempfile

        cls = import_object(env_class)
        cfg = copy.deepcopy(DEFAULT_ENV_CONFIG if env_config is None else env_config)
        for k in ("vgd_record", "frame_cache", "frame_cache_max_gb", "state_reward"):
            cfg.pop(k, None)
        if client_url:
            cfg["client_url"] = client_url
            cfg.pop("client_url_file_path", None)
        wd = Path(work_dir or tempfile.mkdtemp(prefix="vgd_render_"))
        wd.mkdir(parents=True, exist_ok=True)
        dummy = wd / "_dummy.jsonl"
        if not dummy.is_file():
            dummy.write_text(json.dumps({"scene_id": "dummy", "image_detail": {}}) + "\n")
        cfg["jsonl_path"] = str(dummy)
        self.env = cls(env_config=cfg)
        self.scenes = scenes

    def render_K(self, scene: Optional[str]) -> np.ndarray:
        """The active K the env would use for a view of ``scene``."""
        env = self.env
        sc = self.scenes[scene] if (self.scenes is not None and scene in self.scenes) else {}
        K_raw = sc.get("view_K")
        if K_raw is None or env.fix_intrinsics:
            K = env._default_K if env.fix_intrinsics else env._default_intrinsics()
            return env._to_render_K(K, env._default_intrinsics_size())
        size = env.intrinsics_size or sc.get("view_K_size") or tuple(env.render_size)
        return env._to_render_K(np.asarray(K_raw, dtype=np.float64), size)

    async def render(self, scene: str, pose6: Sequence[float]) -> Image.Image:
        env = self.env
        env.renderer.set_scene(scene)
        img = await env.render_image_from_cam_param(self.render_K(scene), env._c2w_of(np.asarray(pose6, dtype=np.float64)))
        if img.mode != "RGB":
            img = img.convert("RGB")
        return env._resize_image([img])[0]

    async def close(self) -> None:
        await self.env.close()


# ---------------------------------------------------------------------------- responses
def action_phrase(a: str) -> str:
    return a.replace("_", " ")


@dataclass
class ResponseStyle:
    """Assistant turns: ``<think>..</think><action>..</action>`` (App. C.10: the form of the
    reasoning text made no difference; a short fixed template is used)."""
    think: str = "template"            # template | none
    answer_decimals: Tuple[int, int] = (4, 2)   # as the env prints poses (fmt_pose6_deg)

    def _wrap(self, think: str, action: str) -> str:
        if self.think == "none":
            return f"<action>{action}</action>"
        return f"<think>{think}</think><action>{action}</action>"

    def move(self, actions: Sequence[str]) -> str:
        steps = ", then ".join(action_phrase(a) for a in actions)
        return self._wrap(f"The current view does not match the target view yet. To get closer, I will {steps}.",
                          "|".join(actions))

    def _answer_call(self, pose6: Sequence[float]) -> str:
        t, r = self.answer_decimals
        nums = [f"{float(x):.{t}f}" for x in pose6[:3]] + [f"{float(x):.{r}f}" for x in pose6[3:6]]
        return f"answer({', '.join(nums)})"

    def answer(self, pose6: Sequence[float]) -> str:
        return self._wrap("The current view matches the target view, so I submit the current camera pose.",
                          self._answer_call(pose6))

    def move_answer(self, actions: Sequence[str], pose6: Sequence[float]) -> str:
        """Last moves and the answer in one turn (the pose after the moves; it is not observed)."""
        steps = ", then ".join(action_phrase(a) for a in actions)
        return self._wrap(f"The target view is within reach. I will {steps}, and submit the resulting camera pose.",
                          "|".join(list(actions) + [self._answer_call(pose6)]))


# ---------------------------------------------------------------------------- planning
@dataclass
class PlanSpec:
    """One planning sample: start view, per-turn action groups, the views after each turn."""
    scene: str
    init_pose: List[float]
    init_image: str
    turns: List[Tuple[str, ...]]
    views: List[Tuple[List[float], Any]]          # expected (pose, image) after each turn
    target_pose: List[float]
    target_image: str
    sample_id: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)
    final_moves: Tuple[str, ...] = ()              # executed in the answer turn, before answer(...)
    final_image: Optional[str] = None              # the env renders after those moves (never shown)


@dataclass
class Conversation:
    messages: List[Dict[str, str]]
    images: List[Any]                              # paths (str) or PIL images, in <image> order
    meta: Dict[str, Any] = field(default_factory=dict)


def synthetic_row(spec: PlanSpec, scenes: SceneIndex, env) -> Dict[str, Any]:
    """A dataset row for ``spec``. The env reads a view's K as describing that view's stored
    image, so the scene K is re-expressed for the node image size (graph images are stored at
    the observation size; a no-op for a natively-256 corpus)."""
    sc = scenes[spec.scene]
    K = sc.get("view_K")
    if K is not None and not getattr(env, "intrinsics_size", None) and isinstance(spec.init_image, str):
        K = k_for_size(K, sc.get("view_K_size"), image_size_of(spec.init_image))
    letters = [ACTION_LETTER[a] for grp in spec.turns for a in grp]
    det = {
        "target_view": {"path": spec.target_image, "c2w_extrinsics": env._c2w_of(spec.target_pose).tolist()},
        "init_view": {"path": spec.init_image, "c2w_extrinsics": env._c2w_of(spec.init_pose).tolist()},
        "top_down_view": {"path": sc["topdown_path"], "c2w_extrinsics": sc["topdown_c2w"]},
    }
    if K is not None:
        det["target_view"]["c2w_intrinsics"] = K
        det["init_view"]["c2w_intrinsics"] = K
    if sc.get("topdown_K") is not None:
        det["top_down_view"]["c2w_intrinsics"] = sc["topdown_K"]
    return {
        "scene_id": spec.scene,
        "sample_id": spec.sample_id or f"{spec.scene}_vgd",
        "image_detail": det,
        "gt_answer": [float(x) for x in spec.target_pose],
        "gt_action_seq": letters,
        "meta": dict(sc.get("meta") or {}),
    }


class ConversationBuilder:
    """Builds planning conversations for a batch of ``PlanSpec`` with one env instance."""

    def __init__(self, factory: EnvFactory, scenes: SceneIndex, work_dir: Path,
                 style: Optional[ResponseStyle] = None, fallback=None):
        self.factory = factory
        self.scenes = scenes
        self.work_dir = Path(work_dir)
        self.style = style or ResponseStyle()
        self.fallback = fallback
        self._system: Optional[str] = None

    async def _build_batch(self, specs: Sequence[PlanSpec], tag: str) -> List[Optional[Conversation]]:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        jsonl = self.work_dir / f"rows_{tag}.jsonl"
        probe = self.factory.make(self._dummy_jsonl())
        rows = [synthetic_row(s, self.scenes, probe) for s in specs]
        with open(jsonl, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        env = self.factory.make(jsonl, fallback=self.fallback)
        system = (await env.system_prompt())["obs_str"]
        self._system = system
        out: List[Optional[Conversation]] = []
        for i, spec in enumerate(specs):
            try:
                out.append(await self._one(env, i, spec, None))
            except InexactReplay as exc:
                out.append(None)
                env.renderer.queue = []
                self._last_error = str(exc)
        await env.close()
        return out

    async def _one(self, env, i: int, spec: PlanSpec, system: Optional[str]) -> Optional[Conversation]:
        obs, _info = await env.reset(i)
        if system is None:
            # After reset, as the concat harness does: the row's meta can change what the system
            # prompt quotes (Habitat-GS: the scene's translation step).
            system = (await env.system_prompt())["obs_str"]
        reset_text = obs["obs_str"]
        if reset_text.count("<image>") != 3:
            raise RuntimeError(f"reset observation carries {reset_text.count('<image>')} images, expected 3")
        sc = self.scenes[spec.scene]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": reset_text}]
        # ProxyToolEnv._load_sample_views loads target, init, top-down in this order, and the
        # reset text names them in the same order.
        images: List[Any] = [spec.target_image, spec.init_image, sc["topdown_path"]]
        env.renderer.expect(spec.views)
        for grp in spec.turns:
            resp = self.style.move(grp)
            obs, _r, done, info = await env.step(resp)
            if done or (isinstance(info, dict) and info.get("error")):
                raise RuntimeError(f"replay turn failed: {info}")
            text = obs["obs_str"]
            served = env.renderer.served[-1] if env.renderer.served else None
            if text.count("<image>") != 1 or served is None:
                raise RuntimeError(f"turn observation without an image: {text!r}")
            messages += [{"role": "assistant", "content": resp}, {"role": "user", "content": text}]
            img = served.get("image")
            if img is None:                       # rendered by the fallback: keep the PIL image
                img = obs["multi_modal_input"]["<image>"][-1]
            images.append(img)
        final_pose = [float(x) for x in env.current_pose6()]
        if spec.final_moves:
            final_pose = [float(x) for x in self._replayer().run(final_pose, [tuple(spec.final_moves)], scene=spec.scene)[-1]]
            resp = self.style.move_answer(spec.final_moves, final_pose)
            # the env renders the view after the moves for its final observation, which no
            # message carries: any frame of that pose will do
            last_img = spec.views[-1][1] if spec.views else spec.init_image
            env.renderer.queue.append((final_pose, spec.final_image or last_img))
        else:
            resp = self.style.answer(final_pose)
        _obs, _r, done, info = await env.step(resp)
        if not (done and info.get("success")):
            raise InexactReplay(f"answer at the reached pose was not a success: {info}")
        messages.append({"role": "assistant", "content": resp})
        return Conversation(messages, images, {
            "scene": spec.scene, "n_turns": len(spec.turns), "n_actions": sum(len(g) for g in spec.turns),
            "final_pose": final_pose, **spec.meta,
        })

    def _replayer(self):
        """The env's camera model on a separate instance (the live env's camera must not move)."""
        if getattr(self, "_replay", None) is None:
            from view_agent.train.graphrl.vgd.replay import Replayer

            steps = {sid: float((sc.get("meta") or {})["step_translation_m"])
                     for sid, sc in self.scenes.scenes.items()
                     if (sc.get("meta") or {}).get("step_translation_m") is not None}
            self._replay = Replayer(self.factory.make(self._dummy_jsonl()), scene_step_t=steps)
        return self._replay

    def _dummy_jsonl(self) -> Path:
        p = self.work_dir / "_dummy.jsonl"
        if not p.is_file():
            p.write_text(json.dumps({"scene_id": "dummy", "image_detail": {}}) + "\n")
        return p

    def build(self, specs: Sequence[PlanSpec], tag: str = "batch") -> List[Optional[Conversation]]:
        return run_sync(self._build_batch(specs, tag))

    def system_prompt(self) -> str:
        if self._system is None:
            env = self.factory.make(self._dummy_jsonl())
            self._system = run_sync(env.system_prompt())["obs_str"]
        return self._system


__all__ = [
    "ACTION_LETTER", "env_config_from", "effective_env_config", "Conversation", "ConversationBuilder",
    "DEFAULT_ENV_CLASS", "DEFAULT_ENV_CONFIG", "image_size_of", "k_for_size",
    "EnvFactory", "FrameServer", "InexactReplay", "PlanSpec", "ResponseStyle", "SceneIndex",
    "import_object", "run_sync", "synthetic_row",
]
