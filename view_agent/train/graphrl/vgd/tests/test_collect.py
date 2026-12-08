"""Random-policy collector (random_graph variant): episodes, records, one env per worker."""
import asyncio
from collections import Counter

from PIL import Image

from view_agent.train.graphrl.vgd.conversation import DEFAULT_ENV_CONFIG, FrameServer
from view_agent.train.graphrl.vgd.random_collect import collect
from view_agent.train.graphrl.vgd.record_env import RecordingScanNetIVP
from view_agent.train.graphrl.vgd.trajectories import iter_records, observations

NAV_ACTIONS = {"move_forward", "move_backward", "move_left", "move_right", "move_up", "move_down",
                  "turn_left", "turn_right", "look_up", "look_down"}


class OfflineRecording(RecordingScanNetIVP):
    """The recording env with a stub renderer; counts instances (= render clients)."""
    instances = 0

    def __init__(self, env_config):
        super().__init__(env_config)
        type(self).instances += 1
        self.renderer = FrameServer(self, fallback=lambda *a: Image.new("RGB", (256, 256), (30, 60, 90)))


def test_random_collect(world, tmp_path):
    OfflineRecording.instances = 0
    cfg = {"data": {"train_jsonl": str(world.jsonl)}, "env": {"config": dict(DEFAULT_ENV_CONFIG)}}
    out = tmp_path / "trajectories" / "random_iter0"
    out.mkdir(parents=True)
    summary = asyncio.run(collect(cfg, out, "random_iter0", n_episodes=14, seed=3, concurrency=4,
                                  record_class=f"{__name__}.OfflineRecording"))
    assert summary["episodes"] == 14 and summary["failed"] == 0
    assert OfflineRecording.instances == 4                      # one env per worker, reused
    recs = list(iter_records(out))
    assert len(recs) == 14 and len({r["episode_uid"] for r in recs}) == 14
    n_rows = sum(1 for _ in open(world.jsonl))                  # whole shuffled passes over the rows
    counts = Counter(r["jsonl_idx"] for r in recs)
    assert set(counts) == set(range(n_rows)) and max(counts.values()) - min(counts.values()) <= 1
    for r in recs:
        assert r["policy"] == "random" and r["tag"] == "random_iter0" and r["submitted"]
        assert len(r["turns"]) == 10                            # 9 random turns + answer = the 10-turn budget
        for t in r["turns"][:-1]:
            assert t["ok"] and 1 <= len(t["actions"]) <= 4 and set(t["actions"]) <= NAV_ACTIONS
            assert t["image"] is not None
        assert "answer(" in r["turns"][-1]["response"]
        _obs, trans = observations(r)
        assert len(trans) == 9
