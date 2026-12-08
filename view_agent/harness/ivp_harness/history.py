"""IVP harness: no concat, but the user prompt carries the episode's history.

Every turn the model receives a fresh two-message conversation, laid out for prefix
caching (constant parts first, history append-only; see ``envs/_common/ivp_layout``)::

    system: env.system_prompt()                               (unchanged)
    user:   TARGET VIEW <image>                               (constant in the episode)
            TOP-DOWN REFERENCE <image> camera pose: [...]     (constant in the episode)
            EPISODE SETTINGS ...                              (constant in the episode)
            TRAJECTORY HISTORY
            turn 1 view <image> camera pose: [...]            (inserted by this harness)
            turn 1 action: move_forward|turn_left
            turn 2 view <image> camera pose: [...]
            turn 2 action: look_up
            CURRENT VIEW (after: look_up) <image> camera pose: [...]   (the environment)
            turns used: 2/10, next turn: 3/10

On the first turn the history is the environment's "(no earlier turns)" line. Nothing is
concatenated across turns, so each turn is one training row
(``splits_episode_across_rows``) and the prompt length is bounded by ``history_window``
rather than by the conversation.

Config (from VAGEN's ``build_harness`` kwargs)::

    response_len     VERL response region; None means "no accounting" (closed APIs)
    floor            smallest generation worth making
    history_window   keep at most this many previous turns (None = all)
    empty_retries    re-ask this many times when the endpoint returns nothing (default 2)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional

from vagen.harness.no_concat import NoConcatHarness

from view_agent.envs._common.ivp_layout import HISTORY_HEADER, NO_HISTORY
from view_agent.harness._common.messages import action_of, images_of, make_message, split_last_image


@dataclass(frozen=True)
class HistoryEntry:
    """What the model saw and did on one earlier turn."""

    turn: int
    image: Any  # PIL.Image of the view the model was looking at
    pose_text: str  # "camera pose: [...]" as the environment printed it, or ""
    action: str  # the action block the model emitted


class IVPHistoryHarness(NoConcatHarness):
    """Fresh ``[system, user]`` each turn; the user message ends with the history.

    Subclasses ``NoConcatHarness`` so VAGEN's ``budget_mode`` accounts for it as no-concat:
    one generation per response region, the observation (with its history) in the prompt
    region. Bound the prompt with ``history_window`` when ``prompt_length`` is tight.
    """

    splits_episode_across_rows = True

    def __init__(
        self,
        response_len: int | None = None,
        floor: int = 1,
        history_window: Optional[int] = None,
        empty_retries: int = 1,
        **_cfg,
    ):
        super().__init__(response_len=response_len, floor=floor)
        self.history_window = None if history_window is None else max(0, int(history_window))
        # A hosted endpoint under load sometimes answers 200 with empty content, and one
        # re-ask covers that. Not two: the prompt is byte-identical each time, so a re-ask
        # only helps when the endpoint was the problem. When the cause is the model
        # spending its whole output budget on hidden reasoning -- 60% of glm-5.3-flash's
        # calls at effort `high` -- every attempt burns another 25k tokens and four
        # minutes to arrive at the same empty reply.
        self.empty_retries = max(0, int(empty_retries))

    # ------------------------------------------------------------------ prompt assembly
    def compose(self, observation: dict, history: List[HistoryEntry]) -> dict:
        """The user message for this turn: the observation with the finished turns spliced
        in under the TRAJECTORY HISTORY header (replacing its placeholder line), and a
        cache breakpoint after them, before the current view."""
        parts: list = []
        content = observation.get("content", "")
        images = images_of(observation)
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        shown = history if self.history_window is None else history[-self.history_window:] if self.history_window else []
        marker = HISTORY_HEADER + "\n"
        it = iter(images)
        inserted = False
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image":
                parts.append(("image", next(it)))
                continue
            text = str(part.get("text", "")) if isinstance(part, dict) else str(part)
            if not inserted and marker in text:
                head, tail = text.split(marker, 1)
                parts.append(("text", head + marker))
                if shown:
                    if tail.startswith(NO_HISTORY + "\n"):
                        tail = tail[len(NO_HISTORY) + 1:]
                    for entry in shown:
                        parts.append(("text", f"turn {entry.turn} view\n"))
                        parts.append(("image", entry.image))
                        parts.append(("text", f"\n{entry.pose_text.strip()}\nturn {entry.turn} action: {entry.action or '(none)'}\n"))
                parts.append(("text", tail))
                inserted = True
            else:
                parts.append(("text", text))
        if not inserted and shown:   # an observation without the header: history at the end
            parts.append(("text", f"\n\n{HISTORY_HEADER}\n"))
            for entry in shown:
                parts.append(("text", f"turn {entry.turn} view\n"))
                parts.append(("image", entry.image))
                parts.append(("text", f"\n{entry.pose_text.strip()}\nturn {entry.turn} action: {entry.action or '(none)'}\n"))
        return make_message(observation.get("role", "user"), parts)

    @staticmethod
    def remember(observation: dict, response_text: str, turn: int) -> HistoryEntry:
        """Record the view the model acted from and the action it chose."""
        image, tail = split_last_image(observation)
        pose_line = "camera pose: (unknown)"
        for line in tail.splitlines():
            if line.strip().lower().startswith("camera pose"):
                pose_line = line.strip()
                break
        return HistoryEntry(turn=turn, image=image, pose_text=pose_line, action=action_of(response_text))

    # ------------------------------------------------------------------ episode loop
    async def run_episode(self, client, env) -> None:
        observation, _info = await env.reset()
        system = await env.system_prompt()
        history: List[HistoryEntry] = []
        turn = 0

        while True:
            limit = self.generation_limit(self.response_len, self.floor, 0)
            if limit == 0:
                env.truncate("no_room")
                return
            user = self.compose(observation, history)
            response = await client.create([system, user], **self.sampling(limit))
            for _ in range(self.empty_retries):
                if not self.empty(response):
                    break
                response = await client.create([system, user], **self.sampling(limit))
            if self.empty(response):
                env.truncate("empty_generation")
                return
            turn += 1
            history.append(self.remember(observation, response.text, turn))
            observation, _reward, terminated, truncated, _info = await env.step(response)
            if terminated or truncated:
                return


__all__ = ["HistoryEntry", "IVPHistoryHarness"]
