"""Synthetic scenes and episodes for the VGD tests (no render service, no GPU).

Episodes are generated with the training env's own camera model (``Replayer`` over an
offline ``ScanNetIVP``), so their poses are exactly what the env would produce; each
observed pose gets a deterministic noise image (passes the quality filters) unless the
test asks for a void / flat frame.
"""
from __future__ import annotations

import hashlib
import json
import random
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from view_agent.envs._common.frame_cache import frame_key
from view_agent.train.graphrl.vgd.replay import Replayer, make_replayer

NAV10 = ["move_forward", "move_backward", "move_right", "move_left", "move_up", "move_down",
         "turn_left", "turn_right", "look_up", "look_down"]


def lattice_c2w(t, yaw_deg: float, pitch_deg: float = -30.0) -> List[List[float]]:
    """A Z-up OpenCV camera at ``t`` looking along yaw, tilted by pitch (rotation snapped)."""
    from scipy.spatial.transform import Rotation as R

    # columns: camera right = world -Y, image down = world -Z, forward = world +X
    base = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    Rm = R.from_euler("z", yaw_deg, degrees=True).as_matrix() @ base @ R.from_euler("x", pitch_deg, degrees=True).as_matrix()
    M = np.eye(4)
    M[:3, :3] = Rm
    M[:3, 3] = t
    return M.tolist()


def noise_image(seed_str: str, size=(256, 256), kind: str = "ok") -> Image.Image:
    if kind == "void":
        return Image.new("RGB", size, (255, 255, 255))
    if kind == "flat":
        return Image.new("RGB", size, (90, 90, 90))
    rs = np.random.RandomState(int(hashlib.md5(seed_str.encode()).hexdigest()[:8], 16))
    return Image.fromarray(rs.randint(0, 200, size=(size[1], size[0], 3), dtype=np.uint8))


class SynthWorld:
    def __init__(self, root: Path, scenes: Sequence[str] = ("scene0001_00", "scene0002_00"), rows_per_scene: int = 3,
                 seed: int = 0):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.rng = random.Random(seed)
        self.scenes = list(scenes)
        self.frames = self.root / "frames"
        self.jsonl = self.root / "data" / "interactive_view_planning_train.jsonl"
        self.jsonl.parent.mkdir(parents=True, exist_ok=True)
        self.replayer: Replayer = make_replayer(work_dir=self.root / "_replay")
        self.rows: List[dict] = []
        K = [[231.0, 0.0, 128.0], [0.0, 231.0, 128.0], [0.0, 0.0, 1.0]]
        for si, sid in enumerate(self.scenes):
            sdir = self.jsonl.parent / sid
            sdir.mkdir(parents=True, exist_ok=True)
            noise_image(f"{sid}/td").save(sdir / "top_down_view.png")
            for k in range(rows_per_scene):
                t = [1.0 + 0.37 * k + si, 2.0 + 0.11 * k, 1.4]
                yaw = 30.0 * ((k * 5 + si) % 12)
                init_c2w = lattice_c2w(t, yaw)
                init_pose = self.replayer.env._pose6_of(np.array(init_c2w))
                tgt_pose = self.replayer.end_pose(init_pose, [("turn_left", "move_forward")])
                tdir = sdir / f"sample_{k:03d}"
                tdir.mkdir(exist_ok=True)
                noise_image(f"{sid}/{k}/init").save(tdir / "initial_view.png")
                noise_image(f"{sid}/{k}/tgt").save(tdir / "option_000.png")
                self.rows.append({
                    "scene_id": sid, "sample_id": f"{sid}_sample_{k:03d}",
                    "image_detail": {
                        "init_view": {"path": f"{sid}/sample_{k:03d}/initial_view.png", "c2w_extrinsics": init_c2w, "c2w_intrinsics": K},
                        "top_down_view": {"path": f"{sid}/sample_{k:03d}/../top_down_view.png",
                                          "c2w_extrinsics": [[1, 0, 0, 2.0], [0, -1, 0, 2.0], [0, 0, -1, 9.0], [0, 0, 0, 1]],
                                          "c2w_intrinsics": K},
                        "target_view": {"path": f"{sid}/sample_{k:03d}/option_000.png",
                                        "c2w_extrinsics": self.replayer.env._c2w_of(tgt_pose).tolist(), "c2w_intrinsics": K},
                    },
                    "gt_answer": [float(x) for x in tgt_pose],
                    "meta": {"step_translation_m": 0.5, "step_rotation_deg": 30.0},
                    "gt_action_seq": ["q", "w"],
                })
        with open(self.jsonl, "w") as fh:
            for r in self.rows:
                fh.write(json.dumps(r) + "\n")

    # ------------------------------------------------------------------ episodes
    def init_pose(self, idx: int) -> List[float]:
        return [float(x) for x in self.replayer.env._pose6_of(np.array(self.rows[idx]["image_detail"]["init_view"]["c2w_extrinsics"]))]

    def frame(self, scene: str, pose, kind: str = "ok") -> str:
        p = self.frames / scene / f"{frame_key(pose)}.png"
        if not p.is_file():
            p.parent.mkdir(parents=True, exist_ok=True)
            noise_image(f"{scene}/{frame_key(pose)}", kind=kind).save(p)
        return str(p)

    def episode(self, idx: int, groups: Sequence[Sequence[str]], tag: str = "iter0", success: bool = False,
                start_pose: Optional[List[float]] = None, bad_turns: Dict[int, str] = None,
                responses: Optional[List[str]] = None) -> dict:
        """A record for row ``idx`` executing ``groups`` (one per turn) from the row's init
        pose (or ``start_pose``); ``bad_turns`` maps turn -> 'void' | 'flat' frame kinds."""
        row = self.rows[idx]
        scene = row["scene_id"]
        start = list(start_pose) if start_pose is not None else self.init_pose(idx)
        poses = self.replayer.run(start, groups) if groups else []
        bad_turns = bad_turns or {}
        turns = []
        prev = start
        for t, (grp, q) in enumerate(zip(groups, poses), start=1):
            img = self.frame(scene, q, bad_turns.get(t, "ok"))
            turns.append({"t": t, "response": (responses[t - 1] if responses else f"<action>{'|'.join(grp)}</action>"),
                          "ok": True, "actions": list(grp), "error": None, "pose_before": prev, "pose_after": q,
                          "image": img, "obs": "format: ok\n<image>\nStep x/10", "submit": None, "done": False})
            prev = q
        base = self.jsonl.parent
        return {
            "v": 1, "episode_uid": uuid.uuid4().hex, "tag": tag, "policy": "rl", "scene_id": scene,
            "sample_id": row["sample_id"], "jsonl_idx": idx, "jsonl_path": str(self.jsonl), "max_turns": 10,
            "init": {"pose": start, "image": self.frame(scene, start)},
            "target": {"pose": row["gt_answer"], "image": str(base / row["image_detail"]["target_view"]["path"])},
            "topdown": {"pose": None, "image": str(base / row["image_detail"]["top_down_view"]["path"])},
            "system_prompt": "SYS", "reset_obs": "a <image> b <image> c <image>", "turns": turns,
            "submitted": success, "success": success, "pos_err_m": None, "ang_err_deg": None, "reward": float(success),
            "finish": "answer" if success else "open",
        }

    def random_groups(self, n_turns: int, rng: Optional[random.Random] = None) -> List[Tuple[str, ...]]:
        rng = rng or self.rng
        return [tuple(rng.choice(NAV10) for _ in range(rng.randint(1, 4))) for _ in range(n_turns)]


__all__ = ["NAV10", "SynthWorld", "lattice_c2w", "noise_image"]
