"""An episode of the default (ViewAgent-interface) IVP: concat-style observations, <action>, answer(...)."""
from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from view_agent.envs.habitat_gs.habitat_gs_ivp.env import HabitatGSIVP
from view_agent.envs.habitat_gs.tests.test_interactive_view_planning import HabitatGSInteractiveViewPlanningTest as _Fixture


class PaperIVPEpisodeTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.jsonl_path = _Fixture._write_datapoint(Path(self._tmp.name))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _env(self, **overrides):
        config = {"jsonl_path": str(self.jsonl_path), "client_url": "http://127.0.0.1:1",
                  "image_size": (32, 32), "render_size": (32, 32), "max_turns": 3}
        config.update(overrides)
        env = HabitatGSIVP(config)
        self.renders = []

        async def fake_render(width=None, height=None):
            self.renders.append((width, height))
            return Image.new("RGB", (32, 32), (1, 2, 3))

        env._render_current = fake_render
        return env

    def test_reset_then_delta_turns_then_answer(self):
        env = self._env()
        self.assertEqual(env.format, "action_legacy")
        self.assertTrue(env.action_only_mode)

        async def scenario():
            obs, _ = await env.reset(seed=0)
            text = obs["obs_str"]
            # Reset turn: target, initial and top-down views once, with the known poses.
            self.assertEqual(text.count("<image>"), 3)
            self.assertEqual(len(obs["multi_modal_input"]["<image>"]), 3)
            self.assertIn("You start from the initial view. Move toward the target view using actions", text)
            self.assertIn("Initial view camera 6-DoF (c2w, Euler XYZ, DEGREES):", text)
            self.assertIn("Step 1/3", text)

            obs, reward, done, info = await env.step("<think>go</think><action>move_forward|turn_left</action>")
            self.assertFalse(done)
            self.assertEqual(len(self.renders), 1)          # one render per turn
            self.assertTrue(obs["obs_str"].startswith("format: ok\nCurrent camera 6-DoF (c2w, Euler XYZ, DEGREES):"))
            self.assertTrue(obs["obs_str"].endswith("<image>\nStep 2/3"))
            self.assertEqual(len(obs["multi_modal_input"]["<image>"]), 1)   # only the new view

            obs, reward, done, info = await env.step("<answer>move_up</answer>")
            self.assertFalse(done)
            self.assertEqual(obs["obs_str"], "format: error | free_think/actions parse error\nStep 3/3")

            obs, reward, done, info = await env.step("<action>answer(0,0,0,0,0,0)</action>")
            self.assertTrue(done)
            self.assertIn("pred=", obs["obs_str"])
            self.assertIn("success", info)

        asyncio.run(scenario())


if __name__ == "__main__":
    unittest.main()
