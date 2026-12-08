"""JSONL and image IO shared by every dataset-backed environment."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image


def count_lines(jsonl_path: Path) -> int:
    """Count lines once. For huge files this is still a single sequential pass."""
    with open(jsonl_path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def read_jsonl_line_by_index(jsonl_path: Path, idx: int) -> Dict[str, Any]:
    """Sequentially scan until the idx-th (0-based) line and return the parsed JSON."""
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i == idx:
                return json.loads(line)
    raise IndexError(f"Index {idx} out of range for {jsonl_path}")


def load_jsonl_items(jsonl_path: Path) -> List[Dict[str, Any]]:
    with open(jsonl_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def resolve_rel_image(jsonl_path: Path, rel: str, data_set_root: Optional[str] = None) -> Path:
    """Resolve an image path stored relative to the JSONL (or to an explicit dataset root)."""
    base = Path(data_set_root) if data_set_root is not None else Path(jsonl_path).parent
    if rel.startswith("./"):
        rel = rel[2:]
    return base / rel


def safe_open_rgb(path: Path) -> Optional[Image.Image]:
    """Open an image as RGB, returning None (and logging) instead of raising."""
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        print(f"Error opening image {path}")
        return None


__all__ = [
    "count_lines",
    "load_jsonl_items",
    "read_jsonl_line_by_index",
    "resolve_rel_image",
    "safe_open_rgb",
]
