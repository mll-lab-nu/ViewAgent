"""Single-turn multiple-choice environments: Path-to-View (P2V) and View-to-Path (V2P).

Both read pre-rendered images straight from the dataset JSONL, so they need NO render
service. The corpus subclasses are aliases that exist only so each dataset can be
registered under its own name; the behaviour is scene-agnostic.

Response contract (``answer`` format; ``free_think`` adds ``<think>...</think>`` before it)::

    <answer>x</answer>      x in {A, B, C, D}, any case

The paper formats (``action_legacy`` / ``eval_mode``) use the paper's prompt and contract
instead (App. A.6)::

    <think>...</think><action>answer(x)</action>     think optional

Reward: ``format_reward`` for a well-formed single letter, plus ``answer_reward`` when the
letter matches ``gt_answer``.

Config:
    jsonl_path: str (required)
    total_lines: Optional[int]          precomputed line count
    dataset_root: Optional[str]         base for relative image paths (default: jsonl dir)
    format_reward: float = 0.1
    answer_reward: float = 1.0
    image_size: Optional[(w, h)]        None -> no resizing
    no_image_mode: bool = False         text-only ablation
    format: str = "answer"
    is_snap_every_step: bool = True     adds the rotation-snapping note to the prompt
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from view_agent.envs._common.base import ViewEnv
from view_agent.envs._common.data import count_lines, read_jsonl_line_by_index, resolve_rel_image, safe_open_rgb
from view_agent.envs._common.parse import PAPER_MCQ_FORMATS, get_format_instruction, parse_no_tool_action_str


def build_mcq_system_prompt(format_name: str = "answer") -> str:
    """Global system prompt for the no-tool QA environments.

    The paper formats (``action_legacy`` / ``eval_mode``) ask for ``answer(x)`` inside
    ``<action>``: with ``action_legacy`` this is the paper's P2V / V2P system prompt
    (App. A.6) word for word.
    """
    if format_name in PAPER_MCQ_FORMATS:
        fmt_instr = get_format_instruction(
            format_name, action_example="answer(x)", action_description="where x is A, B, C, or D."
        )
        return (
            "You are a spatial reasoning agent. You are given a question and a set of images. "
            "You need to answer the question based on the images.\n"
            f"{fmt_instr}"
        ).strip()
    fmt_instr = get_format_instruction(
        format_name, action_example="X", action_description="where X is the letter of the option you choose (A, B, C or D)."
    )
    return (
        "You are a spatial reasoning agent. You are given a question and a set of images. "
        "You need to answer the question based on the images.\n"
        f"{fmt_instr}"
    ).strip()


class McqEnv(ViewEnv):
    """Single-turn multiple-choice environment over a JSONL of pre-rendered questions."""

    def __init__(self, env_config: Dict[str, Any]):
        super().__init__(env_config)
        self.jsonl_path = Path(self.config["jsonl_path"])
        assert self.jsonl_path.is_file(), f"jsonl not found: {self.jsonl_path}"

        self.total_lines: Optional[int] = self.config.get("total_lines", None)
        if self.total_lines is None:
            self.total_lines = count_lines(self.jsonl_path)
        assert self.total_lines and self.total_lines > 0, "empty jsonl"

        self.dataset_root: Optional[str] = self.config.get("dataset_root", None)
        self.format_reward: float = float(self.config.get("format_reward", 0.1))
        self.answer_reward: float = float(self.config.get("answer_reward", 1.0))
        self.image_size: Optional[Sequence[int]] = self.config.get("image_size", None)
        self.is_snap_every_step = bool(env_config.get("is_snap_every_step", True))
        self.no_image_mode: bool = bool(self.config.get("no_image_mode", False))
        self.format: str = self.config.get("format", "answer")

        # Per-episode state
        self.current_item: Optional[Dict[str, Any]] = None
        self.images: List[Image.Image] = []
        self.episode_done: bool = False

    # ------------------------------------------------------------------ lifecycle
    async def close(self) -> None:
        return None

    async def system_prompt(self) -> Dict[str, Any]:
        return {"obs_str": build_mcq_system_prompt(format_name=self.format)}

    async def reset(self, seed: int):
        """Pick ``idx = seed % total_lines``, read that line, load its images."""
        if seed is None:
            raise ValueError("reset(seed) requires a seed")
        idx = seed % self.total_lines

        self.episode_done = False
        self.images.clear()
        self.current_item = read_jsonl_line_by_index(self.jsonl_path, idx)
        item = self.current_item

        for rel in (item.get("image_path") or []):
            img = safe_open_rgb(resolve_rel_image(self.jsonl_path, rel, self.dataset_root))
            if img is not None:
                self.images.append(img)

        prompt_str = item["prompt"]
        if self.is_snap_every_step:
            prompt_str += (
                "\n(Note: after every rotation, the Euler angles (rx, ry, rz) are "
                "rounded to the nearest integer multiples of the rotation step along each axis.)"
            )

        obs = {"obs_str": prompt_str, "multi_modal_input": {"<image>": self._resize_image(self.images)}}
        if self.no_image_mode:
            obs["multi_modal_input"]["<image>"] = []
            obs["obs_str"] = obs["obs_str"].replace("<image>", "")
        info = {"scene_id": item["scene_id"], "sample_id": item["sample_id"], "jsonl_idx": idx}
        return obs, info

    def parse_answer(self, action_str: str) -> Tuple[bool, str]:
        """``(format ok, answer)`` of a reply under ``format`` (:func:`parse_no_tool_action_str`); a task with
        another answer contract overrides this."""
        return parse_no_tool_action_str(action_str, format=self.format)

    async def step(self, action_str: str):
        if self.episode_done:
            return ({"obs_str": "Episode done", "multi_modal_input": {"<image>": []}}, 0.0, True,
                    {"error": "episode_done"})

        assert self.current_item is not None, "reset() must be called before step()."
        item = self.current_item

        format_ok, parsed_answer = self.parse_answer(action_str)
        fmt_score = self.format_reward if format_ok else 0.0
        reward = fmt_score

        ans_correct = False
        if format_ok:
            gold = item["gt_answer"]
            ans_correct = (
                bool(parsed_answer) and bool(gold)
                and parsed_answer.strip().lower()[0] == gold.strip().lower()[0]
            )
            if ans_correct:
                reward += self.answer_reward

        self.episode_done = True
        status = ["format: ok" if format_ok else "format: error"]
        if format_ok:
            status.append("answer: correct" if ans_correct else "answer: wrong")

        obs = {"obs_str": " | ".join(status)}
        info = {
            "raw_response": action_str,
            "parsed_answer": parsed_answer,
            "answer_correct": ans_correct,
            "format_reward": fmt_score,
            "answer_reward": self.answer_reward if ans_correct else 0.0,
            "total_reward": reward,
            "success": ans_correct,
        }
        return obs, reward, True, info

class Path2View(McqEnv):
    """P2V ("forward dynamics"): initial view + action sequence -> pick the resulting view."""


class View2Path(McqEnv):
    """V2P ("inverse dynamics"): initial + top-down + target view -> pick the action sequence."""


# ---------------------------------------------------------------------------
# Interactive demo shared by every corpus's p2v / v2p entry point
# ---------------------------------------------------------------------------
def play_mcq(env_cls, *, default_jsonl: str, tag: str) -> None:
    """Play a P2V / V2P task yourself: images are saved to disk, you type A/B/C/D.

    Neither task needs a render service. ``default_jsonl`` is relative to
    ``$VIEWAGENT_ROOT`` (default: the current directory).
    """
    import fire

    async def _play(jsonl_path: str = "", save_dir: str = "", seed: int = 0,
                    format: str = "answer") -> None:
        root = os.environ.get("VIEWAGENT_ROOT", ".")
        jsonl_path = jsonl_path or os.path.join(root, default_jsonl)
        save_dir = os.path.abspath(save_dir or os.path.join(root, f"tests/{tag}_play"))
        os.makedirs(save_dir, exist_ok=True)
        env = env_cls({"jsonl_path": jsonl_path, "format": format})

        print(f"[{tag} demo] jsonl={jsonl_path}")
        print(f"[{tag} demo] question images are saved under: {save_dir}/")
        print(f"[{tag} demo] answer with A / B / C / D  (or 'quit' to exit)\n")

        while True:
            obs, _ = await env.reset(seed=seed)
            imgs = (obs.get("multi_modal_input") or {}).get("<image>", [])
            for i, img in enumerate(imgs):
                img.save(os.path.join(save_dir, f"q{seed}_img{i}.png"))
            print("=" * 64)
            print(obs["obs_str"])
            print(f"[{len(imgs)} image(s) saved: {save_dir}/q{seed}_img*.png]")
            try:
                ans = input("Your answer [A/B/C/D, or quit]: ").strip()
            except EOFError:
                print()
                break
            if ans.lower() in {"quit", "exit"}:
                break
            letter = ans.upper()[:1]
            if letter not in {"A", "B", "C", "D"}:
                print(f"  '{ans}' is invalid -- only A, B, C or D is allowed.\n")
                continue
            obs, reward, done, info = await env.step(f"<answer>{letter}</answer>")
            verdict = "CORRECT" if info.get("success") else "WRONG"
            print(f"  -> you answered {letter}: {verdict}  (reward={reward})\n")
            seed += 1

        await env.close()
        print(f"[{tag} demo] bye.")

    fire.Fire(lambda **kw: asyncio.run(_play(**kw)))


__all__ = ["McqEnv", "Path2View", "View2Path", "build_mcq_system_prompt", "play_mcq"]
