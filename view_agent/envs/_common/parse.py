"""Response formats and action parsing.

The shape of a model response is repository-wide protocol, built on VAGEN's canonical
tags (``vagen.envs._common.response_format``) so ViewAgent environments read the same
sections the rest of VAGEN does. Two formats:

``answer``      ``<answer>...</answer>``. Evaluation. Text before the tag (a model's own
                visible reasoning) is tolerated; only the answer section is read.
``graphrl``     ``<perception>..</perception><reasoning>..</reasoning><answer>..</answer>``.
                The training knob (``format: graphrl`` in the IVP env config, 2026-09-21):
                perception = what is directly observable in the current view, reasoning =
                the judgement and action plan from the observation and the history. Format
                credit only for the complete structure; a stray ``<answer>`` still runs.
``grail``       ``<reasoning>..</reasoning><perception>..</perception><belief>..</belief><answer>..</answer>``
                (GRAIL, 2026-09-25): model-owned reasoning, then structured supervision targets --
                perception = ``target_encounter=yes|no`` + ``relative_pose=(..)`` of the target camera
                relative to the current one, belief = ``target_pose=(..)``. Opt-in (``format: grail``).
``free_think``  ``<think>...</think><answer>...</answer>``. Training. Strict: the whole
                response must be those two sections in that order to be format-correct; a
                stray ``<answer>`` is still salvaged so the episode can continue without
                format credit. VAGEN's own free-think parser, so a native-thinking chat
                template that opened ``<think>`` in the prompt is handled too.

Every parser returns ``{"ok", "answer", "reasoning", "format_correct"}``; ``ok`` means an
answer section was found, ``format_correct`` that the whole response matched the format.
``answer`` holds the ``|``-separated action list.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

from vagen.envs._common.response_format import parse_answer_sections, parse_free_think_sections


class ParsedAction(NamedTuple):
    name: str
    arg: Optional[str]


# --------------- Format registry ---------------

class FormatRegistry:
    """Maps a format name to a parser returning the response sections."""

    _registry: Dict[str, Callable[[str], Dict[str, Any]]] = {}

    @classmethod
    def register(cls, name: str):
        def decorator(fn: Callable[[str], Dict[str, Any]]):
            cls._registry[name] = fn
            return fn
        return decorator

    @classmethod
    def parse(cls, fmt: str, response: str) -> Dict[str, Any]:
        if fmt not in cls._registry:
            raise ValueError(f"Unknown format {fmt!r}. Registered formats: {sorted(cls._registry)}")
        return cls._registry[fmt](response)

    @classmethod
    def valid_formats(cls) -> set:
        return set(cls._registry)


def _result(sections, *, ok: Optional[bool] = None) -> Dict[str, Any]:
    answer = (sections.answer or "").strip()
    return {
        "ok": bool(answer) if ok is None else ok,
        "answer": answer,
        "reasoning": (sections.reasoning or "").strip(),
        "format_correct": bool(sections.format_correct),
    }


@FormatRegistry.register("answer")
def parse_answer(response: str) -> Dict[str, Any]:
    """``<answer>...</answer>``; anything before the tag is ignored."""
    return _result(parse_answer_sections(response, lenient=True))


@FormatRegistry.register("free_think")
def parse_free_think(response: str) -> Dict[str, Any]:
    """``<think>...</think><answer>...</answer>``, strict, with ``<answer>`` salvage."""
    return _result(parse_free_think_sections(response))


_PR_TAG = {n: re.compile(rf"<{n}>(.*?)</{n}>", re.DOTALL) for n in ("perception", "current", "goal", "reasoning", "answer")}
_PR_STRICT = re.compile(r"^\s*<perception>.*?</perception>\s*<reasoning>.*?</reasoning>\s*<answer>.*?</answer>\s*$", re.DOTALL)


@FormatRegistry.register("graphrl")
def parse_graphrl(response: str) -> Dict[str, Any]:
    """``<perception>..</perception><reasoning>..</reasoning><answer>..</answer>``.

    Training format: perception = what is directly observable in the current view,
    reasoning = the judgement and plan from the observation and the history.
    ``format_correct`` needs the whole response in that shape; a stray ``<answer>`` is
    still salvaged. (2026-09-21 first cut had <current>/<goal> inside perception; that
    text is accepted by this parser and normalised to the current-only form by the
    trajectory pool.)
    """
    text = response or ""
    def last(name: str) -> str:
        m = _PR_TAG[name].findall(text)
        return m[-1].strip() if m else ""
    perception = last("perception")
    inner_current = _PR_TAG["current"].search(perception)
    return {
        "ok": bool(last("answer")),
        "answer": last("answer"),
        "reasoning": last("reasoning"),
        "perception": inner_current.group(1).strip() if inner_current else perception,
        "format_correct": bool(_PR_STRICT.match(text)),
    }


_GR_TAG = {n: re.compile(rf"<{n}>(.*?)</{n}>", re.DOTALL) for n in ("reasoning", "perception", "belief", "answer")}
_GR_STRICT = re.compile(r"^\s*<reasoning>.*?</reasoning>\s*<perception>.*?</perception>\s*<belief>.*?</belief>\s*<answer>.*?</answer>\s*$",
                        re.DOTALL)


# --- ViewAgent (paper-era) formats: <think>..</think><action>..</action>, think optional ---
# The interface the released ViewAgent checkpoints were trained on (public repo
# view_suite/envs/utils/parse_utils.py, ``eval_mode``): the FIRST <action> block is read,
# case-insensitively; format_correct = the reply is exactly an optional <think> plus <action>.
_PAPER_ACTION_RE = re.compile(r"<action>(?P<action>[\s\S]*?)</action>", re.IGNORECASE)
_PAPER_THINK_RE = re.compile(r"<think>(?P<think>[\s\S]*?)</think>", re.IGNORECASE)
_PAPER_STRICT_RE = re.compile(r"\s*(<think>[\s\S]*?</think>)?\s*<action>[\s\S]*?</action>\s*", re.IGNORECASE)


def _parse_paper(response: str) -> Dict[str, Any]:
    text = response or ""
    act = _PAPER_ACTION_RE.search(text)
    think = _PAPER_THINK_RE.search(text)
    answer = act.group("action").strip() if act else ""
    return {
        "ok": bool(answer),
        "answer": answer,
        "reasoning": think.group("think").strip() if think else "",
        "format_correct": _PAPER_STRICT_RE.fullmatch(text) is not None,
    }


@FormatRegistry.register("action_legacy")
def parse_action_legacy(response: str) -> Dict[str, Any]:
    """``<think>...</think><action>...</action>`` (think optional): the released transcripts' format."""
    return _parse_paper(response)


@FormatRegistry.register("eval_mode")
def parse_eval_mode(response: str) -> Dict[str, Any]:
    """Same parse as ``action_legacy``; only the instruction text differs (public repo eval)."""
    return _parse_paper(response)


@FormatRegistry.register("grail")
def parse_grail(response: str) -> Dict[str, Any]:
    """``<reasoning>..</reasoning><perception>..</perception><belief>..</belief><answer>..</answer>`` (GRAIL).
    Only <answer> is executed; ``format_correct`` needs all four sections in that order."""
    text = response or ""
    def last(name: str) -> str:
        m = _GR_TAG[name].findall(text)
        return m[-1].strip() if m else ""
    return {"ok": bool(last("answer")), "answer": last("answer"), "reasoning": last("reasoning"),
            "perception": last("perception"), "belief": last("belief"), "format_correct": bool(_GR_STRICT.match(text))}


# --------------- Format instructions ---------------

# One wording for every format: the model is always asked for <think> + <answer>, and the
# format only decides how strictly the reply is scored (``answer``: a missing think is not
# penalised; the evaluation prompt states only the shape, nothing about optionality -- told
# "optional", reasoning models skip the think (GPT-6 6.7% of turns, Gemini-3.8-flash 1.2%,
# 2026-09-19 runs); ``free_think``: think required for format credit).
_INSTRUCTION = (
    "Please answer in this format:\n"
    "<think>...</think><answer>{action_example}</answer>\n"
    "{action_description}"
)
# ``free_think`` is the training format: an instruct model told "optional" never thinks
# (0 of 78 turns in the 2026-09-21 D0 smoke), and the hindsight builders need a think to
# keep, so there the think is asked for outright. The evaluation format is unchanged.
_INSTRUCTION_THINK_REQUIRED = (
    "Please answer in this format:\n"
    "<think>...</think><answer>{action_example}</answer>\n"
    "{action_description}"
    "<think>...</think> is required: reason briefly about where the target view is relative "
    "to what you have seen before you act; <answer>...</answer> is required and is the only "
    "part that is read."
)
_INSTRUCTION_PERCEPTION_REASONING = (
    "Please answer in this format:\n"
    "<perception>what is directly observable in the CURRENT VIEW</perception>\n"
    "<reasoning>your judgement from the observation and the trajectory history, and the action plan</reasoning>\n"
    "<answer>{action_example}</answer>\n"
    "{action_description}"
    "All three sections are required, in that order; <answer>...</answer> is the only part that is executed."
)
# The 2026-09-21 first cut (perception split into <current>/<goal>), kept so a system
# prompt recorded in an old rollout can be rewritten to the current wording.
LEGACY_GRAPHRL_INSTRUCTION = (
    "Please answer in this format:\n"
    "<perception>\n"
    "  <current>what is directly observable in the CURRENT VIEW</current>\n"
    "  <goal>what is directly observable in the TARGET VIEW</goal>\n"
    "</perception>\n"
    "<reasoning>your judgement from the observations and the trajectory history, and the action plan</reasoning>\n"
    "<answer>{action_example}</answer>\n"
    "{action_description}"
    "All sections are required, in that order; <answer>...</answer> is the only part that is executed."
)
# GRAIL (2026-09-25): reasoning is the model's own; perception / belief are structured estimates of where the target is.
# relative_pose components follow the action semantics: forward / right / up in metres along the current horizontal
# heading, then the rx / ry / rz differences (target - current) in degrees (+rx = tilted up, +rz = turned left).
_INSTRUCTION_GRAIL = (
    "Please answer in this format:\n"
    "<reasoning>your own reasoning</reasoning>\n"
    "<perception>\n"
    "target_encounter=yes or no (yes if one of the views you have stood at so far shows the target view)\n"
    "relative_pose=(forward,right,up,drx,dry,drz) of the target camera relative to your CURRENT camera: metres along your "
    "horizontal heading, and the rotation differences in degrees (+drx = tilted up, +drz = turned left)\n"
    "</perception>\n"
    "<belief>\n"
    "target_pose=(tx,ty,tz,rx,ry,rz): your current estimate of the target camera pose\n"
    "</belief>\n"
    "<answer>{action_example}</answer>\n"
    "{action_description}"
    "All four sections are required, in that order; <answer>...</answer> is the only part that is executed."
)
# Instruction text of the released ViewAgent transcripts (VAGEN's think-optional prompt).
_INSTRUCTION_ACTION_LEGACY = (
    "You can think first, which is optional, then answer, respond in this format:\n"
    "<think>...</think><action>{action_example}</action>\n"
    "{action_description}"
)
# The public repo's evaluation text (``eval_mode`` in view_suite/envs/utils/parse_utils.py).
_INSTRUCTION_EVAL_MODE = (
    "You can think first (optional), then answer. Respond in EXACTLY this format:\n"
    "<think>your reasoning here</think><action>{action_example}</action>\n"
    "The <think>...</think> block is optional, but the <action>...</action> "
    "block is REQUIRED and must use angle-bracket tags exactly as shown "
    "(do not use square brackets or any other tags).\n"
    "{action_description}"
)
_FORMAT_TEMPLATES: Dict[str, str] = {
    "action_legacy": _INSTRUCTION_ACTION_LEGACY,
    "eval_mode": _INSTRUCTION_EVAL_MODE,
    "answer": _INSTRUCTION,
    "free_think": _INSTRUCTION_THINK_REQUIRED,
    "graphrl": _INSTRUCTION_PERCEPTION_REASONING,
    "grail": _INSTRUCTION_GRAIL,
}

# Names from before the tag change, so an old config fails with a pointer, not a KeyError.
_RENAMED_FORMATS = {
    "no_think": "answer",
    "grounding": "free_think",
}


def get_format_instruction(
    format_name: str,
    action_example: str = "action_1|action_2|...",
    action_description: str = "",
) -> str:
    """Human-readable instruction telling the model which tags to use."""
    if format_name in _RENAMED_FORMATS:
        raise ValueError(
            f"format {format_name!r} was renamed to {_RENAMED_FORMATS[format_name]!r} "
            "(responses are <answer>...</answer>, training adds one <think>...</think> before it)"
        )
    if format_name not in _FORMAT_TEMPLATES:
        raise ValueError(f"Unknown format {format_name!r}. Available: {sorted(_FORMAT_TEMPLATES)}")
    desc = (action_description.strip() + "\n") if action_description.strip() else ""
    return _FORMAT_TEMPLATES[format_name].format(action_example=action_example, action_description=desc)


# --------------- Action parsing helpers ---------------

def _normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def parse_actions(
    actions_blob: str,
    sep: str = "|",
    allow_trailing_empty: bool = True,
) -> Tuple[bool, List[ParsedAction]]:
    r"""Parse ``"foo|bar(arg)|baz"`` into actions.

    Each token is ``name(arg)`` (arg without parentheses) or ``name``.
    Returns ``(ok, actions)``; ``ok`` is False if any token is malformed.
    """
    normalized = re.sub(r"\s+", "", actions_blob) if sep == "|" else actions_blob
    parts = normalized.split(sep)
    tokens = [t for t in (x.strip() for x in parts) if t or not allow_trailing_empty]
    actions: List[ParsedAction] = []
    for tok in tokens:
        m = re.fullmatch(r"([A-Za-z_]\w*)\s*\(\s*([^()]*)\s*\)", tok)
        if m:
            actions.append(ParsedAction(name=m.group(1).lower(), arg=_normalize_ws(m.group(2))))
            continue
        m = re.fullmatch(r"([A-Za-z_]\w*)", tok)
        if m:
            actions.append(ParsedAction(name=m.group(1).lower(), arg=None))
            continue
        return False, []
    return True, actions


_MCQ_LETTER_RE = re.compile(r"^\s*(?:answer\(\s*)?([A-Za-z])\s*\)?\s*\|?\s*$")


#: Formats of the ViewAgent (paper-era) interface, ``<think>..</think><action>..</action>``.
PAPER_MCQ_FORMATS = ("action_legacy", "eval_mode")


def parse_paper_mcq(action_str: str, format: str = "action_legacy") -> Tuple[bool, str]:
    """The paper's P2V / V2P reply: ``<think>...</think><action>answer(x)</action>``.

    The public ViewAgent rule (``view_suite/envs/utils/parse_utils.py``): the first
    ``<action>`` block is read (think optional, surrounding text tolerated), it must hold
    exactly one action, ``answer`` with a non-empty argument (a trailing ``|`` is fine).
    Returns ``(True, ARG)`` upper-cased; the caller compares its first letter to the key.
    """
    ft = FormatRegistry.parse(format, action_str)
    if not ft["ok"]:
        return False, ""
    actions_ok, actions = parse_actions(ft["answer"])
    if not actions_ok or len(actions) != 1:
        return False, ""
    a = actions[0]
    if a.name != "answer" or not a.arg or not a.arg.strip():
        return False, ""
    return True, a.arg.strip().upper()


def parse_no_tool_action_str(action_str: str, format: str = "answer") -> Tuple[bool, str]:
    """Parse a single-choice reply: ``<answer>C</answer>`` -> ``(True, "C")``.

    The letter is case-insensitive and returned upper-case. ``ok`` requires the format
    to be correct and the answer section to hold exactly one letter; the pre-2026-09
    spelling ``answer(C)`` is still accepted. The paper formats (``action_legacy``,
    ``eval_mode``) use :func:`parse_paper_mcq` instead.
    """
    if format in PAPER_MCQ_FORMATS:
        return parse_paper_mcq(action_str, format)
    ft = FormatRegistry.parse(format, action_str)
    if not ft["ok"] or not ft["format_correct"]:
        return False, ""
    m = _MCQ_LETTER_RE.match(ft["answer"])
    if not m:
        return False, ""
    return True, m.group(1).upper()


__all__ = [
    "FormatRegistry",
    "PAPER_MCQ_FORMATS",
    "ParsedAction",
    "get_format_instruction",
    "parse_actions",
    "parse_no_tool_action_str",
    "parse_paper_mcq",
]
