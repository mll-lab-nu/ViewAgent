"""Helpers for VAGEN chat messages that carry images.

VAGEN's gym adapter renders an observation as::

    {"role": "user", "content": [{"type": "text", "text": ...}, {"type": "image"}, ...],
     "images": [PIL.Image, ...]}

with one ``{"type": "image"}`` part per entry of ``images``, in order. The helpers here
build and take apart that shape so a harness never touches ``<image>`` placeholders.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, List, Sequence, Tuple

_ACTION_BLOCK_RE = re.compile(r"<answer>([\s\S]*?)</answer>", re.IGNORECASE)

Message = dict


def text_of(message: Message) -> str:
    """The message text with ``<image>`` standing in for each image part."""
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    parts: List[str] = []
    for part in content:
        if isinstance(part, dict) and part.get("type") == "image":
            parts.append("<image>")
        elif isinstance(part, dict):
            parts.append(str(part.get("text", "")))
        else:
            parts.append(str(part))
    return "".join(parts)


def images_of(message: Message) -> list:
    return list(message.get("images") or [])


def image_parts(content: Sequence[Any]) -> List[int]:
    """Indices of the image parts in a content list."""
    return [i for i, part in enumerate(content) if isinstance(part, dict) and part.get("type") == "image"]


def make_message(role: str, parts: Iterable[Tuple[str, Any]]) -> Message:
    """Build a message from ``("text", str)`` and ``("image", PIL)`` items.

    Consecutive text items are merged so the content list stays compact.
    """
    content: List[dict] = []
    images: list = []
    for kind, value in parts:
        if kind == "image":
            content.append({"type": "image"})
            images.append(value)
        elif kind == "text":
            if content and content[-1].get("type") == "text":
                content[-1]["text"] += value
            else:
                content.append({"type": "text", "text": value})
        else:
            raise ValueError(f"unknown part kind {kind!r}")
    return {"role": role, "content": content, "images": images}


def split_last_image(message: Message) -> Tuple[Any, str]:
    """The last image of a message and the text that follows it (``"" `` if none).

    In the IVP observation the last image is the CURRENT VIEW and the text after it
    starts with its camera pose, so this is how a harness recovers what the model was
    looking at when it acted.
    """
    content = message.get("content", [])
    images = images_of(message)
    if isinstance(content, str) or not images:
        return None, ""
    idx = image_parts(content)
    if not idx:
        return None, ""
    tail = content[idx[-1] + 1:]
    text = "".join(str(p.get("text", "")) for p in tail if isinstance(p, dict) and p.get("type") == "text")
    return images[-1], text


#: What the history records for a turn whose reply had no ``<answer>`` section.
NO_ANSWER = "(no <answer> in the reply)"
#: Longest action text the history keeps; a real action list is a few dozen characters.
MAX_ACTION_CHARS = 200


def action_of(response_text: str) -> str:
    """The ``<answer>`` section of a model response, for the episode history.

    A reply without an ``<answer>`` section is recorded as :data:`NO_ANSWER`, never as the
    reply itself: a model whose thinking runs into the token cap produced 20k+ characters
    per turn, the history re-sent all of it on every later turn, and a 10-turn episode
    outgrew a 32k context. An over-long answer section is truncated for the same reason.
    """
    m = _ACTION_BLOCK_RE.search(response_text or "")
    if not m:
        return NO_ANSWER
    blob = " ".join(m.group(1).split())
    return blob if len(blob) <= MAX_ACTION_CHARS else blob[:MAX_ACTION_CHARS] + " ..."


__all__ = ["MAX_ACTION_CHARS", "Message", "NO_ANSWER", "action_of", "image_parts", "images_of", "make_message", "split_last_image", "text_of"]
