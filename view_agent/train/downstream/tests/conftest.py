"""Synthetic corpora for the downstream tests: a ScanNet-like P2V / V2P train split and a MindCube-like root."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image


def _png(path: Path, color) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (300, 200), color).save(path)


def make_scannet(root: Path, scenes=("scene0000_00", "scene0001_00", "scene0002_00", "scene0003_00"), per_scene=5):
    """P2V (6 images) and V2P (3 images) train files, parallel row by row, keys cycling A-D."""
    p2v, v2p = [], []
    for s in scenes:
        for j in range(per_scene):
            sid = f"{s}_sample_{j:03d}"
            imgs = [f"{s}/sample_{j:03d}/v{k}.png" for k in range(6)]
            for k, rel in enumerate(imgs):
                _png(root / rel, (k * 40, j * 10, 0))
            key = "ABCD"[(len(p2v)) % 4]
            p2v.append({"scene_id": s, "sample_id": sid, "gt_answer": key, "image_path": imgs,
                        "prompt": "Given the initial view <image> and a top-down reference <image>, after [move_forward] "
                                  "which image?\nA. <image>\nB. <image>\nC. <image>\nD. <image>\n"})
            v2p.append({"scene_id": s, "sample_id": sid, "gt_answer": key, "image_path": imgs[:3],
                        "prompt": "Given the initial view <image> and a top-down reference <image>, which action "
                                  "sequence will reach the target view <image>?\nA. [a]\nB. [b]\nC. [c]\nD. [d]\n"})
    for name, rows in (("path_to_view_train.jsonl", p2v), ("view_to_path_train.jsonl", v2p)):
        (root / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    return root


def make_mindcube(root: Path, groups=None):
    """raw/MindCube_train.jsonl + raw/MindCube_tinybench.jsonl over other_all_image/<setting>/<group>/ views."""
    groups = groups or {"among": [f"obj_{i}" for i in range(8)], "around": [f"g{i}" for i in range(4)],
                        "rotation": [f"r{i}" for i in range(3)]}
    train, test = [], []
    for setting, names in sorted(groups.items()):
        for gi, g in enumerate(names):
            n_views = {"among": 4, "around": 3, "rotation": 2}[setting]
            imgs = [f"other_all_image/{setting}/{g}/view_{k}.jpg" for k in range(n_views)]
            for k, rel in enumerate(imgs):
                _png(root / rel, (k * 50, gi * 20, 100))
            for q in range(3 if setting == "among" else 2):
                train.append({"id": f"{setting}_{g}_q{q}", "type": "x", "category": [], "meta_info": [],
                              "question": f"Based on these images of {g}: what is left of it? A. sofa B. lamp C. tv D. wall",
                              "images": imgs, "gt_answer": "ABCD"[q % 4]})
    t_imgs = ["other_all_image/among/test0/view_0.jpg", "other_all_image/among/test0/view_1.jpg"]
    for k, rel in enumerate(t_imgs):
        _png(root / rel, (0, 0, k * 90))
    test.append({"id": "among_test0_q0", "type": "x", "category": [], "meta_info": [],
                 "question": "Will I get closer? A. Yes B. No", "images": t_imgs, "gt_answer": "B"})
    (root / "raw").mkdir(parents=True, exist_ok=True)
    (root / "raw" / "MindCube_train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train))
    (root / "raw" / "MindCube_tinybench.jsonl").write_text("".join(json.dumps(r) + "\n" for r in test))
    return root


@pytest.fixture
def scannet(tmp_path):
    return make_scannet(tmp_path / "scannet")


@pytest.fixture
def mindcube(tmp_path):
    return make_mindcube(tmp_path / "mindcube")
