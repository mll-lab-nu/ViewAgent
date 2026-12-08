"""IVPHistoryHarness: fresh [system, user] each turn, history appended to the user turn."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from PIL import Image

from view_agent.harness.ivp_harness import IVPHistoryHarness


def _reply(text: str, token_ids):
    """A client reply as the harness sees it: VAGEN's Response exposes ``is_empty``."""
    return SimpleNamespace(text=text, token_ids=token_ids, is_empty=token_ids is not None and not token_ids)


def _obs(turn: int) -> dict:
    colour = (turn * 40 % 255, 0, 0)
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": "TARGET VIEW (camera pose unknown)\n"},
            {"type": "image"},
            {"type": "text", "text": "\nTOP-DOWN REFERENCE\n"},
            {"type": "image"},
            {"type": "text", "text": f"\ncamera pose: [top]\n\nEPISODE SETTINGS\nturn limit: 5\n\nTRAJECTORY HISTORY\n(no earlier turns)\n\nCURRENT VIEW (initial)\n"},
            {"type": "image"},
            {"type": "text", "text": f"\ncamera pose: [pose {turn}]\n\nturns used: {turn}/5"},
        ],
        "images": [Image.new("RGB", (4, 4), (0, 255, 0)), Image.new("RGB", (4, 4), (0, 0, 255)), Image.new("RGB", (4, 4), colour)],
    }


class FakeEnv:
    def __init__(self, turns: int):
        self.turns = turns
        self.step_calls = 0
        self.truncated_with = None

    async def reset(self):
        return _obs(0), {}

    async def system_prompt(self):
        return {"role": "system", "content": [{"type": "text", "text": "SYSTEM"}], "images": []}

    async def step(self, response):
        self.step_calls += 1
        done = self.step_calls >= self.turns
        return _obs(self.step_calls), 0.0, done, False, {}

    def truncate(self, reason):
        self.truncated_with = reason


class FakeClient:
    def __init__(self):
        self.calls: list[list[dict]] = []

    async def create(self, messages, **kwargs):
        self.calls.append(messages)
        n = len(self.calls)
        return _reply(text=f"<think>t</think><answer>move_forward|turn_left</answer>" if n % 2 else "<answer>look_up</answer>",
                               token_ids=[1, 2, 3])


def _count_images(message):
    return sum(1 for p in message["content"] if p.get("type") == "image")


def test_history_grows_by_one_view_and_action_per_turn():
    env, client = FakeEnv(turns=3), FakeClient()
    asyncio.run(IVPHistoryHarness(response_len=None).run_episode(client, env))

    assert env.step_calls == 3 and len(client.calls) == 3
    for k, messages in enumerate(client.calls):
        assert [m["role"] for m in messages] == ["system", "user"]  # never concatenated
        user = messages[1]
        assert _count_images(user) == 3 + k == len(user["images"])
        text = "".join(p.get("text", "") for p in user["content"] if p.get("type") == "text")
        assert "TRAJECTORY HISTORY" in text
        if k == 0:
            assert "(no earlier turns)" in text
        else:
            assert "(no earlier turns)" not in text
            assert f"turn {k} action: " in text
            assert "turn 1 action: move_forward|turn_left" in text
            assert "camera pose: [pose 0]" in text  # the pose the model acted from
            # append-only: the finished turns sit between the header and the current view
            assert text.index("TRAJECTORY HISTORY") < text.index("turn 1 action") < text.index("CURRENT VIEW")
    # the view recorded for turn 1 is the CURRENT VIEW of the reset observation, placed before the new current view
    assert client.calls[1][1]["images"][2].getpixel((0, 0)) == (0, 0, 0)


def test_next_prompt_extends_previous_prompt_through_the_history():
    """Prefix caching: turn k+1's user text starts with turn k's text through its history."""
    env, client = FakeEnv(turns=3), FakeClient()
    asyncio.run(IVPHistoryHarness(response_len=None).run_episode(client, env))
    def flat(p):
        return p.get("text", "") if p.get("type") == "text" else ("<image>" if p.get("type") == "image" else "")
    texts = ["".join(flat(p) for p in call[1]["content"]) for call in client.calls]
    for prev, nxt in zip(texts, texts[1:]):
        # shared: everything through the last finished turn (turn 1: through the history header)
        prefix = prev[: prev.index("(no earlier turns)")] if "(no earlier turns)" in prev else prev[: prev.index("\nCURRENT VIEW")]
        assert nxt.startswith(prefix), (prefix, nxt)


def test_history_window_keeps_only_the_latest_turns():
    env, client = FakeEnv(turns=4), FakeClient()
    asyncio.run(IVPHistoryHarness(history_window=2).run_episode(client, env))

    last_user = client.calls[-1][1]
    assert _count_images(last_user) == 3 + 2
    text = "".join(p.get("text", "") for p in last_user["content"] if p.get("type") == "text")
    assert "turn 1 action" not in text and "turn 2 action" in text and "turn 3 action" in text


def test_registered_with_vagen():
    import view_agent.harness  # noqa: F401  (registers on import)
    from vagen.harness import budget_mode, resolve_harness

    assert resolve_harness("ivp_history") is IVPHistoryHarness
    assert resolve_harness("view_agent.harness.ivp_harness:IVPHistoryHarness") is IVPHistoryHarness
    assert budget_mode("ivp_history") == "no_concat"  # one generation per row; history lives in the prompt


def test_empty_reply_is_retried_before_truncating():
    class FlakyClient(FakeClient):
        async def create(self, messages, **kwargs):
            self.calls.append(messages)
            if len(self.calls) == 1:
                return _reply(text="", token_ids=[])  # empty reply once
            return _reply(text="<answer>move_forward</answer>", token_ids=[1])

    env, client = FakeEnv(turns=2), FlakyClient()
    asyncio.run(IVPHistoryHarness(empty_retries=2).run_episode(client, env))
    assert env.truncated_with is None and env.step_calls == 2 and len(client.calls) == 3


def test_history_never_carries_a_raw_reply_without_an_answer_tag():
    from view_agent.harness._common.messages import MAX_ACTION_CHARS, NO_ANSWER, action_of

    rambling = "<think>" + "let me think about the camera " * 1000     # cut off by the token cap
    assert action_of(rambling) == NO_ANSWER
    assert action_of("<think>x</think><answer> turn_left | move_forward </answer>") == "turn_left | move_forward"
    long_answer = action_of("<answer>" + "move_forward|" * 100 + "</answer>")
    assert len(long_answer) <= MAX_ACTION_CHARS + 4 and long_answer.endswith("...")

    class RamblingClient(FakeClient):
        async def create(self, messages, **kwargs):
            self.calls.append(messages)
            return _reply(rambling, [1, 2, 3])

    env, client = FakeEnv(turns=3), RamblingClient()
    asyncio.run(IVPHistoryHarness().run_episode(client, env))
    last_user_text = "".join(p.get("text", "") for p in client.calls[-1][1]["content"] if p.get("type") == "text")
    assert NO_ANSWER in last_user_text and "let me think" not in last_user_text
