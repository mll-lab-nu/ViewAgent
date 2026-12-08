"""The root of every ViewAgent environment.

``ViewEnv`` is VAGEN's ``GymImageEnv`` plus the two conveniences every task here uses:
a resize policy for outgoing images and a helper that assembles the observation dict.
Inheriting VAGEN's class rather than duck-typing it is deliberate: evaluation and
training both go through VAGEN, and its adapter checks the contract.

Observation contract (from VAGEN)::

    obs = {"obs_str": "... <image> ...", "multi_modal_input": {"<image>": [PIL, ...]}}

The number of ``<image>`` placeholders in ``obs_str`` must equal the number of images.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from PIL import Image
from vagen.envs import GymImageEnv


class ViewEnv(GymImageEnv):
    """Base for all ViewAgent environments (single-turn MCQ and multi-turn tool use)."""

    def __init__(self, env_config: Dict[str, Any]):
        super().__init__(env_config)
        # (width, height) or None. None means images are returned at native size.
        self.image_size: Optional[Sequence[int]] = env_config.get("image_size", None)

    # ------------------------------------------------------------------ helpers
    def _resize_image(self, imgs: List[Image.Image]) -> List[Image.Image]:
        """Return resized copies when ``image_size`` is set, otherwise the originals."""
        image_size = getattr(self, "image_size", None)
        if image_size is None:
            return list(imgs)
        w, h = int(image_size[0]), int(image_size[1])
        out: List[Image.Image] = []
        for im in imgs:
            if im is None:
                continue
            out.append(im if im.size == (w, h) else im.resize((w, h), resample=Image.Resampling.LANCZOS))
        return out

    def _obs(self, text: str, imgs: Optional[List[Image.Image]] = None) -> Dict[str, Any]:
        """Assemble an observation dict; images go through the resize policy."""
        return {
            "obs_str": text.strip(),
            "multi_modal_input": {"<image>": self._resize_image(imgs or [])},
        }

    # ------------------------------------------------------------------ contract
    async def close(self) -> None:
        """Default teardown: nothing to release."""
        return None


__all__ = ["ViewEnv"]
