"""CPU-only checks of the gsplat service's GPU-sharing logic (idle release, OOM retry, budget eviction).

A fake scene stands in for ``SplatScene`` (no CUDA, no gsplat): it records where its tensors are and renders
a constant image, so the tests exercise only the handler's bookkeeping.
"""
from __future__ import annotations

import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")
svc = pytest.importorskip("view_agent.envs.habitat_gs._common.service.splat_service")


class FakeScene:
    loads = 0
    fail_next_render = 0

    def __init__(self, scene_id, root=None, device="cuda:0", **_):
        FakeScene.loads += 1
        self.scene_id = scene_id
        self.device = device
        self.num_gaussians = 10
        self.host_copies = 0

    def gpu_bytes(self):
        return 100

    def to(self, device):
        if device == "cpu":
            self.host_copies += 1
        self.device = device
        return self

    def render_batch(self, Ks, c2ws, w, h):
        assert self.device != "cpu", "rendered a parked scene"
        if FakeScene.fail_next_render:
            FakeScene.fail_next_render -= 1
            raise torch.cuda.OutOfMemoryError("fake OOM")
        return np.zeros((len(Ks), h, w, 3), dtype=np.uint8)

    def close(self):
        pass


@pytest.fixture(autouse=True)
def fake_scene(monkeypatch):
    import view_agent.envs.habitat_gs._common.splat as splat

    monkeypatch.setattr(splat, "SplatScene", FakeScene)
    FakeScene.loads = 0
    FakeScene.fail_next_render = 0


TASK = {"mode": "cam_param", "size": [8, 8], "intrinsics": np.eye(3).tolist(), "extrinsics": np.eye(4).tolist()}


def test_budget_eviction_parks_in_host_tier():
    h = svc.SplatHandler("/nonexistent", mem_budget_gb=250 / 2**30)   # room for 2 fake scenes
    for sid in ("a", "b", "c"):
        h._render(sid, [TASK])
    assert list(h._scenes) == ["b", "c"] and list(h._host) == ["a"]
    h._render("a", [TASK])                                             # comes back from the host tier
    assert FakeScene.loads == 3 and h.counters["scene_uploads"] == 1


def test_idle_release_parks_everything_then_uploads_again():
    h = svc.SplatHandler("/nonexistent", idle_release_s=1.0)
    h._render("a", [TASK])
    h._render("b", [TASK])
    assert len(h._scenes) == 2
    deadline = time.time() + 10
    while h._scenes and time.time() < deadline:
        time.sleep(0.2)
    assert not h._scenes and set(h._host) == {"a", "b"} and h.counters["idle_releases"] >= 1
    out = h._render("a", [TASK])
    assert out[0].shape == (8, 8, 3) and "a" in h._scenes and FakeScene.loads == 2
    h._stop.set()


def test_no_idle_release_while_busy():
    h = svc.SplatHandler("/nonexistent", idle_release_s=1.5)
    t_end = time.time() + 3.0
    while time.time() < t_end:
        h._render("a", [TASK])
        time.sleep(0.1)
    assert "a" in h._scenes and h.counters["idle_releases"] == 0
    h._stop.set()


def test_oom_retries_once_after_parking():
    h = svc.SplatHandler("/nonexistent")
    h._render("a", [TASK])
    FakeScene.fail_next_render = 1
    out = h._render("b", [TASK])
    assert out[0].shape == (8, 8, 3) and h.counters["oom_retries"] == 1
    assert "a" in h._host and "b" in h._scenes
    FakeScene.fail_next_render = 2                                     # fails again on the retry: the error surfaces
    with pytest.raises(torch.cuda.OutOfMemoryError):
        h._render("a", [TASK])


def test_failed_upload_keeps_the_scene_parked(monkeypatch):
    h = svc.SplatHandler("/nonexistent", mem_budget_gb=150 / 2**30)   # 1 resident scene
    h._render("a", [TASK])
    h._render("b", [TASK])                                             # a -> host
    real_to = FakeScene.to

    def to_fails(self, device):
        if device != "cpu":
            raise torch.cuda.OutOfMemoryError("upload OOM")
        return real_to(self, device)

    monkeypatch.setattr(FakeScene, "to", to_fails)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        h._get_scene("a")
    assert "a" in h._host and h._host["a"].device == "cpu"
