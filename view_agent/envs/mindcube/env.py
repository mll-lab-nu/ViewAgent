"""MindCube (Wang et al., 2025): single-turn spatial QA over 2-4 views of a scene.

The downstream task of the paper's Table 7 / App. D.2. The public data (the ``data.zip`` of the
MindCube dataset release) unpacks to::

    <root>/raw/MindCube_train.jsonl        10,000 questions (training)
    <root>/raw/MindCube_tinybench.jsonl    1,050 questions (MindCube-Tiny, the test split)
    <root>/other_all_image/<setting>/<group>/<view>.{jpg,png}

One row: ``{"id", "question" (options included), "images": [paths relative to <root>], "gt_answer"
(a letter), "type", "category", "meta_info"}``. The two files share no image group.

Prompts and scoring follow the paper's environment (MindCube's FF_RSN templates):

- system prompt: ``[Task]`` + the scene-analysis instruction + ``[Answer Instruction]`` + the format
  instruction of ``format`` (default ``eval_mode``: ``<think>..</think><action>answer(x)</action>``, think
  optional);
- user prompt: ``[Question]``, one ``<image>`` per view, then the question text;
- reward ``format_reward`` (default 0.2) for a valid answer in the first ``<action>`` block, plus
  ``answer_reward`` (default 0.8) when its letter matches ``gt_answer`` case-insensitively (the answer is only
  checked when the format is valid);
- images resized to ``image_size`` (default 512 x 512, as the paper).

Valid answer (:func:`parse_mindcube_answer`): the paper's ``answer(x)`` (first character of x), a bare option
letter ``x``, or ``x.`` / ``x)`` / ``x:`` followed by the option text -- x in A-D, case-insensitive. The paper's
parser takes ``answer(x)`` only, but the untrained Qwen2.5-VL-7B writes the letter alone on MindCube (on the
test split none of its replies uses answer(x)), so under that rule its GRPO run would get zero reward in every
group and could not start; the paper's Base before-training accuracy (33.0) is the level of a letter reply.
P2V / V2P keep the paper's rule (the base model writes answer(x) there).

Config (besides :class:`McqEnv`'s ``format_reward`` / ``answer_reward`` / ``image_size`` / ``format``):
    jsonl_path: str               explicit question file (overrides data_path + split)
    data_path: str                the MindCube root (with raw/ and other_all_image/)
    split: str = "train"          train | test (= tinybench; "dev" is the paper code's name for it)
    dataset_root: str             base of the image paths (default: data_path, else the jsonl's grandparent)
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Tuple

from PIL import Image

from view_agent.envs._common.data import read_jsonl_line_by_index, resolve_rel_image
from view_agent.envs._common.mcq_env import McqEnv
from view_agent.envs._common.parse import FormatRegistry, get_format_instruction, parse_paper_mcq

SPLIT_FILES = {"train": "raw/MindCube_train.jsonl", "test": "raw/MindCube_tinybench.jsonl",
               "dev": "raw/MindCube_tinybench.jsonl"}

TASK_HEADER = (
    "[Task]\n"
    "Your task is to analyze the spatial arrangement of objects in the scene "
    "by examining the provided images, which show the scene from different viewpoints.\n"
    "[Answer Instruction]\n"
)


_LETTER_REPLY = re.compile(r"\s*([A-Da-d])\s*(?:[.):]\s*[^<]*)?\|?\s*")


def parse_mindcube_answer(action_str: str, format: str = "eval_mode") -> Tuple[bool, str]:
    """``(format ok, LETTER)``: the first ``<action>`` block holds ``answer(x)``, a bare letter ``x``, or ``x.`` /
    ``x)`` / ``x:`` + option text, x in A-D (case-insensitive)."""
    ok, arg = parse_paper_mcq(action_str, format)
    if ok:
        return ok, arg
    ft = FormatRegistry.parse(format, action_str)
    m = _LETTER_REPLY.fullmatch(ft["answer"]) if ft["ok"] else None
    return (True, m.group(1).upper()) if m else (False, "")


def build_system_prompt(format_name: str = "eval_mode") -> str:
    """The paper's MindCube system prompt (view_suite/envs/mindcube/prompt.py, no few-shot examples)."""
    return TASK_HEADER + get_format_instruction(format_name, action_example="answer(x)",
                                                action_description="where x is A, B, C, or D.")


def build_question_prompt(question: str, num_images: int) -> str:
    """``[Question]``, the image placeholders, the question (options included)."""
    parts = ["[Question]"]
    if num_images > 0:
        parts.append(" ".join(["<image>"] * num_images))
    parts.append((question or "").strip())
    return "\n".join(parts)


class MindCube(McqEnv):
    """Single-turn MindCube question; scoring is :class:`McqEnv`'s (the paper's MCQ rule)."""

    def __init__(self, env_config: Dict[str, Any]):
        cfg = dict(env_config)
        cfg.setdefault("format", "eval_mode")
        cfg.setdefault("format_reward", 0.2)
        cfg.setdefault("answer_reward", 0.8)
        cfg.setdefault("image_size", [512, 512])
        data_path = cfg.get("data_path") or ""
        if not cfg.get("jsonl_path"):
            split = cfg.get("split", "train")
            if split not in SPLIT_FILES:
                raise ValueError(f"unknown MindCube split {split!r}: one of {sorted(SPLIT_FILES)}")
            if not data_path:
                raise ValueError("MindCube needs jsonl_path or data_path")
            cfg["jsonl_path"] = str(Path(data_path) / SPLIT_FILES[split])
        if not cfg.get("dataset_root"):
            cfg["dataset_root"] = data_path or str(Path(cfg["jsonl_path"]).resolve().parent.parent)
        super().__init__(cfg)

    async def system_prompt(self) -> Dict[str, Any]:
        return {"obs_str": build_system_prompt(self.format)}

    def parse_answer(self, action_str: str) -> Tuple[bool, str]:
        return parse_mindcube_answer(action_str, self.format)

    async def reset(self, seed: int):
        if seed is None:
            raise ValueError("reset(seed) requires a seed")
        idx = seed % self.total_lines
        self.episode_done = False
        self.images.clear()
        self.current_item = item = read_jsonl_line_by_index(self.jsonl_path, idx)
        for rel in item.get("images") or []:
            path = resolve_rel_image(self.jsonl_path, rel, self.dataset_root)
            with Image.open(path) as im:       # a missing view would silently change the question: fail instead
                self.images.append(im.convert("RGB"))
        obs = {"obs_str": build_question_prompt(item.get("question", ""), len(self.images)),
               "multi_modal_input": {"<image>": self._resize_image(self.images)}}
        if self.no_image_mode:
            obs["multi_modal_input"]["<image>"] = []
            obs["obs_str"] = obs["obs_str"].replace("<image>", "")
        info = {"id": item.get("id"), "type": item.get("type"), "jsonl_idx": idx,
                "setting": str(item.get("id", "")).split("_")[0]}
        return obs, info


__all__ = ["MindCube", "SPLIT_FILES", "build_question_prompt", "build_system_prompt", "parse_mindcube_answer"]
