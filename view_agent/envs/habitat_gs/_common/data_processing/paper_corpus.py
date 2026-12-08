"""Habitat-GS corpus in the paper's recipe (App. F.2), rebuilt for the default setting.

The sampler is the one behind the paper's Table 32 data: the paper-era generator
(``view_suite/envs/habitat_gs_proxy_task/data_gen/generate_data.py`` as of commit c0bda36,
2026-08-20), ported to the current code and setting:

- per-scene translation step = clamp(navmesh xz-diagonal / 46, 0.25, 8) m, rounded to 2 decimals,
  quoted in every prompt and stored as ``meta.step_translation_m``; rotation step 30 deg;
- initial camera at a navmesh point, eye height 1.5 m, yaw a multiple of 30 deg, pitch 0;
- ground truth = a random sequence of 3..10 actions over {move_forward, move_backward, move_left,
  move_right, turn_left, turn_right, look_up, look_down} (no up/down, no roll), executed by
  ``HabitatGSViewManipulator`` in the default action space -- for these eight actions identical to
  the paper-era camera (body yaw, sensor pitch clamped to +-60, 30-deg snapping);
- gates: camera floor point within max(1 m, 2 steps) of the navmesh (horizontal); target not
  within (2 steps AND 30 deg + 1e-6) of the start; image std >= 8, mean >= 12, dominant colour
  bucket <= 0.8; then a VLM recognisability judge per view (stage ``judge``);
- the env scores success within 1 step and 30 deg, inclusive (``tol_scale_with_step``).

What changes: 256x256 renders with K = (512 K) x 0.5 (90 deg FOV), rasterized by gsplat in the
fork's antialiased mode (``_common/splat.py``), navmesh via a CPU ``habitat_sim.PathFinder``.

P2V / V2P options. In the paper the three distractors are random sequences that only have to be
far from the ground truth; the ground truth alone must also be far from the START, so "the option
that moves the camera most" can find it. ``--options exchangeable`` (default) draws every option
from the same distribution with the same gates (length 3..10, pose gate, not within 2 steps / 30
deg of the start, image gates) and requires all four to be pairwise distinct (no two within 2
steps / 30 deg of each other), so answer and distractors are exchangeable by construction.
(ScanNet's canonical-plan fix does not transfer: a random-sequence target is generally not
reachable by a rotations-first canonical plan.) ``--options paper`` keeps the paper's rule.

Stages (all resumable; scene shards are written once):

``scenes``   per scene: navmesh, step, top-down, ``--samples_per_scene`` sample slots. Images
             under ``<out>/<scene>/``; records in ``<out>/_shards/scenes/<scene>.json``.
``judge``    (``paper_judge``) VLM judge, verdict cache ``<out>/_judge/<model>.jsonl``:
             ``--views ivp`` initial + target of every sample; ``distractors`` the three
             distractors of every sample whose initial + target are KEEP; ``repair`` the
             replacement pool (below), lazily; ``all`` every view of every sample.
``repair``   (GPU) for every sample with KEEP initial + target and n FILTER distractors: a pool of
             2n+1 replacement candidates, drawn with the same rule as the options (gated like the
             ground truth, not near the start, pairwise distinct from the ground truth, the KEEP
             distractors and each other), rendered to ``<sample>/repl_NN.png``; records in
             ``<out>/_shards/repair/<scene>.json``. A FILTER distractor is replaced by the first
             KEEP candidate in pool order (slot order), so every view a sample shows passed the judge
             and answer and distractors stay exchangeable (both are draws conditioned on KEEP).
``select``   verdicts + split file -> ``<task>_<split>.jsonl``, ``dataset_manifest.json``.
             ``--views`` per split: ``repair`` (above), ``all`` (the paper's literal rule: drop a
             sample on any FILTER view), ``ivp`` (initial + target only).
             ``--per_scene_slots`` keeps only the first N generation slots of a scene (the paper
             generated 24 per scene: 129 x 24 = 3,096).

    CUDA_VISIBLE_DEVICES=0 python -m \
        view_agent.envs.habitat_gs._common.data_processing.paper_corpus scenes \
        --out_root <out> --scenes interior_0007_840137,scene01 --samples_per_scene 48
"""
from __future__ import annotations

import argparse
import collections
import copy
import dataclasses
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from view_agent.envs._common.corpus_schema import ACTION_SPACE_VERSION_KEY, DEFAULT_ACTION_SPACE_VERSION, MOVEMENT_FLAG_KEY
from view_agent.envs.habitat_gs._common.manipulator import ACTION_LETTERS, ACTION_NAMES, HabitatGSViewManipulator
from view_agent.envs.habitat_gs._common.pose_utils import pose_distance, top_down_c2w
from view_agent.envs.habitat_gs._common.scene_list import default_root

OPTION_LETTERS = ["A", "B", "C", "D"]
GENERATOR_TAG = "habitat_gs_paper"
TASK_FILES = {"p2v": "path_to_view", "v2p": "view_to_path", "ivp": "interactive_view_planning"}


@dataclass
class Config:
    out_root: str
    gs_root: str = field(default_factory=default_root)   # $HABITAT_GS_ROOT or <repo>/data/gs_scenes
    samples_per_scene: int = 24
    width: int = 256
    height: int = 256
    fov_deg: float = 90.0
    eye_height_m: float = 1.5
    pitch_limit_deg: float = 60.0
    step_rotation_deg: float = 30.0
    step_scene_divisor: float = 46.0
    step_min_m: float = 0.25
    step_max_m: float = 8.0
    gt_seq_min: int = 3
    gt_seq_max: int = 10
    num_distractors: int = 3
    max_resample_tries: int = 30
    min_image_std: float = 8.0
    min_image_mean: float = 12.0
    max_dominant_pixel_frac: float = 0.8
    degen_pos_steps: float = 2.0
    degen_ang_deg: float = 30.0
    degen_ang_eps: float = 1e-6
    options: str = "exchangeable"      # exchangeable | paper
    # round2: the released corpus's height-clipped top-down (topdown_splat.py) from the paper-era
    # camera; paper: the raw overhead render from that camera (ceiling / smear indoors)
    top_down: str = "round2"
    seed: int = 0
    generator_tag: str = GENERATOR_TAG


# ----------------------------------------------------------------------------- helpers
def scene_step(lo: np.ndarray, hi: np.ndarray, cfg: Config) -> Tuple[float, float]:
    ext = np.asarray(hi, dtype=np.float64) - np.asarray(lo, dtype=np.float64)
    diag = float(np.hypot(ext[0], ext[2]))
    step = round(float(np.clip(diag / cfg.step_scene_divisor, cfg.step_min_m, cfg.step_max_m)), 2)
    return step, diag


def dominant_pixel_fraction(img: np.ndarray, bits: int = 3) -> float:
    q = (np.asarray(img)[:, :, :3] >> (8 - bits)).astype(np.uint32)
    keys = (q[:, :, 0] << (2 * bits)) | (q[:, :, 1] << bits) | q[:, :, 2]
    return float(np.bincount(keys.ravel()).max()) / float(keys.size)


def image_check(img: np.ndarray, cfg: Config) -> Tuple[bool, str, Dict[str, float]]:
    a = np.asarray(img)
    st = {"std": round(float(a.std()), 2), "mean": round(float(a.mean()), 2),
          "dominant": round(dominant_pixel_fraction(a), 4)}
    if st["std"] < cfg.min_image_std:
        return False, "flat", st
    if st["mean"] < cfg.min_image_mean:
        return False, "dark", st
    if st["dominant"] > cfg.max_dominant_pixel_frac:
        return False, "dominant_colour", st
    return True, "", st


def make_vm(cfg: Config, step_t: float, position=(0.0, 0.0, 0.0), yaw: float = 0.0, pitch: float = 0.0
            ) -> HabitatGSViewManipulator:
    return HabitatGSViewManipulator(position=tuple(float(x) for x in position), yaw_deg=float(yaw),
                                    pitch_deg=float(pitch), step_translation=step_t,
                                    step_rotation_deg=cfg.step_rotation_deg, pitch_limit_deg=cfg.pitch_limit_deg,
                                    discrete=True, is_snap_every_step=True)


def replay(cfg: Config, step_t: float, init: HabitatGSViewManipulator, seq: Sequence[str]) -> HabitatGSViewManipulator:
    vm = make_vm(cfg, step_t, init.pos, init.yaw, init.pitch)
    for a in seq:
        vm.step(a)
    return vm


def too_close(c2w_a, c2w_b, step_t: float, cfg: Config) -> bool:
    dp, da = pose_distance(c2w_a, c2w_b)
    return dp <= cfg.degen_pos_steps * step_t and da <= cfg.degen_ang_deg + cfg.degen_ang_eps


def _save_png(img: np.ndarray, path: Path) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.png")
    Image.fromarray(np.asarray(img)[..., :3].astype(np.uint8)).save(tmp)
    os.replace(tmp, path)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def _names(seq: Sequence[str]) -> List[str]:
    return [ACTION_NAMES[a] for a in seq]


# ----------------------------------------------------------------------------- one scene
class SceneGen:
    def __init__(self, scene_id: str, cfg: Config):
        from view_agent.envs.habitat_gs._common.splat import K_for_fov, SplatScene

        self.scene_id = scene_id
        self.cfg = cfg
        self.scene = SplatScene(scene_id, root=cfg.gs_root, load_navmesh=True)
        self.lo, self.hi = self.scene.navmesh_bounds()
        self.step_t, self.diag = scene_step(self.lo, self.hi, cfg)
        self.K = K_for_fov(cfg.width, cfg.height, cfg.fov_deg)
        self.rng = random.Random(f"{cfg.seed}:{scene_id}")
        self.scene.pathfinder.seed(self.rng.randrange(2**31))
        self.counts: Dict[str, int] = collections.Counter()

    def render(self, vm: HabitatGSViewManipulator) -> np.ndarray:
        self.counts["renders"] += 1
        return self.scene.render(self.K, vm.get_c2w(), self.cfg.width, self.cfg.height)

    def pose_ok(self, vm: HabitatGSViewManipulator) -> bool:
        ground = np.array([vm.pos[0], vm.pos[1] - self.cfg.eye_height_m, vm.pos[2]])
        snapped = self.scene.snap_to_navmesh(ground)
        if snapped is None:
            return False
        tol = max(1.0, 2.0 * self.step_t)
        return float(np.hypot(snapped[0] - ground[0], snapped[2] - ground[2])) <= tol

    def sample_init(self) -> HabitatGSViewManipulator:
        p = np.asarray(self.scene.pathfinder.get_random_navigable_point(), dtype=np.float64)
        yaw = float(self.rng.choice(range(0, 360, int(self.cfg.step_rotation_deg))))
        return make_vm(self.cfg, self.step_t, (p[0], p[1] + self.cfg.eye_height_m, p[2]), yaw, 0.0)

    def sample_seq(self) -> List[str]:
        n = self.rng.randint(self.cfg.gt_seq_min, self.cfg.gt_seq_max)
        return [self.rng.choice(ACTION_LETTERS) for _ in range(n)]

    def top_down(self, view_positions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        """(c2w, image, K of the image, lineage). Camera: the paper-era one (centre of the navmesh
        bounds, 0.75 x the larger horizontal extent above it, straight down)."""
        centre = (self.lo + self.hi) / 2.0
        extent = float(max(self.hi[0] - self.lo[0], self.hi[2] - self.lo[2]))
        c2w = top_down_c2w(centre, height_y=0.75 * extent)
        if self.cfg.top_down == "paper":
            return c2w, self.scene.render(self.K, c2w, self.cfg.width, self.cfg.height), self.K, {"method": "raw_overhead"}
        from view_agent.envs.habitat_gs._common.data_processing.topdown_splat import render_top_down

        img, K, lineage = render_top_down(self.scene, c2w, view_positions, output_size=self.cfg.width,
                                          fov_deg=self.cfg.fov_deg)
        return c2w, img, K, lineage

    def candidate_option(self, init, gt_c2w_list: List[np.ndarray], seqs: List[List[str]]):
        """One more option (exchangeable: gated like the ground truth) or None with a reason."""
        cand = self.sample_seq()
        if any(cand == s for s in seqs):
            return None, "dup_seq"
        vm = replay(self.cfg, self.step_t, init, cand)
        if not self.pose_ok(vm):
            return None, "pose"
        c2w = vm.get_c2w()
        if self.cfg.options == "exchangeable" and too_close(init.get_c2w(), c2w, self.step_t, self.cfg):
            return None, "near_init"
        others = gt_c2w_list if self.cfg.options == "exchangeable" else gt_c2w_list[:1]
        if any(too_close(o, c2w, self.step_t, self.cfg) for o in others):
            return None, "near_option"
        img = self.render(vm)
        ok, why, st = image_check(img, self.cfg)
        if not ok:
            return None, f"image_{why}"
        return (cand, vm, img, st), ""

    def build_sample(self, idx: int) -> Optional[Dict[str, Any]]:
        cfg, out = self.cfg, Path(self.cfg.out_root)
        for _ in range(cfg.max_resample_tries):
            self.counts["attempts"] += 1
            init = self.sample_init()
            init_img = self.render(init)
            ok, why, init_st = image_check(init_img, cfg)
            if not ok:
                self.counts[f"init_image_{why}"] += 1
                continue
            gt = self.sample_seq()
            gt_vm = replay(cfg, self.step_t, init, gt)
            if not self.pose_ok(gt_vm):
                self.counts["gt_pose"] += 1
                continue
            if too_close(init.get_c2w(), gt_vm.get_c2w(), self.step_t, cfg):
                self.counts["gt_near_init"] += 1
                continue
            gt_img = self.render(gt_vm)
            ok, why, gt_st = image_check(gt_img, cfg)
            if not ok:
                self.counts[f"gt_image_{why}"] += 1
                continue
            seqs, vms, imgs, stats = [gt], [gt_vm], [gt_img], [gt_st]
            tries = 0
            while len(seqs) < 1 + cfg.num_distractors and tries < cfg.max_resample_tries:
                tries += 1
                res, why = self.candidate_option(init, [v.get_c2w() for v in vms], seqs)
                if res is None:
                    self.counts[f"distractor_{why}"] += 1
                    continue
                seqs.append(res[0]); vms.append(res[1]); imgs.append(res[2]); stats.append(res[3])
            if len(seqs) < 1 + cfg.num_distractors:
                self.counts["distractors_exhausted"] += 1
                continue
            order = list(range(len(seqs)))
            self.rng.shuffle(order)
            gt_slot = order.index(0)
            sdir = f"{self.scene_id}/sample_{idx:03d}"
            _save_png(init_img, out / sdir / "init.png")
            opts = []
            for slot, src in enumerate(order):
                rel = f"{sdir}/option_{slot:03d}.png"
                _save_png(imgs[src], out / rel)
                opts.append({"letter": OPTION_LETTERS[slot], "path": rel, "seq": seqs[src],
                             "c2w": vms[src].get_c2w().tolist(), "state": vms[src].get_state(),
                             "image_stats": stats[src], "is_gt": src == 0})
            dp, da = pose_distance(init.get_c2w(), gt_vm.get_c2w())
            self.counts["kept"] += 1
            return {"sample_idx": idx, "sample_id": f"{self.scene_id}_sample_{idx}",
                    "init": {"path": f"{sdir}/init.png", "c2w": init.get_c2w().tolist(),
                             "state": init.get_state(), "image_stats": init_st},
                    "gt_letter": OPTION_LETTERS[gt_slot], "gt_seq": gt, "options": opts,
                    "gt_offset": {"pos_m": round(dp, 4), "pos_steps": round(dp / self.step_t, 3),
                                  "rot_deg": round(da, 3)}}
        self.counts["slot_failed"] += 1
        return None

    def run(self) -> Dict[str, Any]:
        cfg, out = self.cfg, Path(self.cfg.out_root)
        t0 = time.time()
        samples = []
        for i in range(cfg.samples_per_scene):
            s = self.build_sample(i)
            if s is not None:
                samples.append(s)
        # The top-down is built from where the task cameras are (round-2 recipe), so it comes last.
        positions = np.array([np.asarray(x["c2w"])[:3, 3] for s in samples
                              for x in (s["init"], next(o for o in s["options"] if o["is_gt"]))]).reshape(-1, 3)
        td_c2w, td_img, td_K, td_lineage = self.top_down(positions)
        td_rel = f"{self.scene_id}/top_down.png"
        _save_png(td_img, out / td_rel)
        rec = {"scene_id": self.scene_id, "step_translation_m": self.step_t, "navmesh_diag_xz_m": round(self.diag, 3),
               "navmesh_lo": self.lo.tolist(), "navmesh_hi": self.hi.tolist(),
               "num_gaussians": self.scene.num_gaussians, "sh_degree": self.scene.sh_degree,
               "K": self.K.tolist(), "size": [cfg.width, cfg.height],
               "top_down": {"path": td_rel, "c2w": td_c2w.tolist(), "K": np.asarray(td_K).tolist(),
                            "lineage": td_lineage},
               "samples": samples, "counts": dict(self.counts), "seconds": round(time.time() - t0, 1),
               "config": asdict(cfg)}
        return rec

    def close(self):
        self.scene.close()


def stage_scenes(cfg: Config, scenes: Sequence[str], force: bool = False) -> None:
    out = Path(cfg.out_root)
    for sid in scenes:
        shard = out / "_shards" / "scenes" / f"{sid}.json"
        if shard.exists() and not force:
            print(f"[scenes] {sid}: shard exists, skip", flush=True)
            continue
        t0 = time.time()
        g = SceneGen(sid, cfg)
        try:
            rec = g.run()
        finally:
            g.close()
        _write_json(shard, rec)
        print(f"[scenes] {sid}: step {rec['step_translation_m']} m, {len(rec['samples'])}/{cfg.samples_per_scene} "
              f"samples, {rec['counts'].get('renders', 0)} renders, {time.time() - t0:.1f}s", flush=True)


# ----------------------------------------------------------------------------- rows
def _prompt_p2v(step_t: float, step_r: float, names: List[str]) -> str:
    # Paper-era text (view_suite/envs/habitat_gs_proxy_task/data_gen/generate_data.py, c0bda36).
    return (f"Given the initial view <image> and a top-down reference <image>, "
            f"after you execute the following action sequence "
            f"(translation step = {step_t} m; rotation step = {step_r} degrees per step):\n"
            f"[{', '.join(names)}]\n"
            f"which of the following images corresponds to the result?\n"
            f"A. <image>\nB. <image>\nC. <image>\nD. <image>\n")


def _prompt_v2p(step_t: float, step_r: float, names: Dict[str, List[str]]) -> str:
    lines = ["Given the initial view <image> and a top-down reference <image>, "
             "which action sequence will reach the target view <image>?",
             f"(Action semantics: translation step = {step_t} m; rotation step = {step_r} degrees per step.)"]
    lines += [f"{L}. [{', '.join(names[L])}]" for L in OPTION_LETTERS]
    return "\n".join(lines) + "\n"


def _prompt_ivp() -> str:
    return ("Given the initial view <image> and a top-down reference <image>, "
            "estimate the target view's 6-DoF pose relative to the world.")


def rows_for_sample(shard: Dict[str, Any], s: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """P2V / V2P / IVP rows in the paper-era schema (plus the action-space fields of ``corpus_schema``)."""
    step_t = float(shard["step_translation_m"])
    cfg = shard["config"]
    step_r = float(cfg["step_rotation_deg"])
    K = shard["K"]
    scene_id = shard["scene_id"]
    opts = {o["letter"]: o for o in s["options"]}
    gt = s["gt_letter"]
    td = {"path": shard["top_down"]["path"], "c2w_extrinsics": shard["top_down"]["c2w"],
          "c2w_intrinsics": shard["top_down"].get("K", K)}

    def det(path, c2w):
        return {"path": path, "c2w_extrinsics": c2w, "c2w_intrinsics": K}

    names = {L: _names(opts[L]["seq"]) for L in OPTION_LETTERS}
    letters = {L: list(opts[L]["seq"]) for L in OPTION_LETTERS}
    meta = {
        "step_translation_m": step_t, "step_rotation_deg": step_r, "pitch_limit_deg": float(cfg["pitch_limit_deg"]),
        MOVEMENT_FLAG_KEY: True, ACTION_SPACE_VERSION_KEY: DEFAULT_ACTION_SPACE_VERSION, "world_up_axis": "Y",
        "gt_label": gt, "gt_action_seq_letters": list(s["gt_seq"]), "gt_action_seq_names": _names(s["gt_seq"]),
        "option_action_seq_letters": letters, "option_action_seq_names": names,
        "options_rule": cfg["options"], "generator": cfg["generator_tag"], "renderer": "gsplat_antialiased",
        "image_size": shard["size"],
        # distractors whose first draw the judge filtered and that were redrawn (stage ``repair``)
        "repaired_letters": [o["letter"] for o in s["options"] if "repaired_from" in o],
    }
    init = det(s["init"]["path"], s["init"]["c2w"])
    target = det(opts[gt]["path"], opts[gt]["c2w"])
    p2v = {"scene_id": scene_id, "sample_id": s["sample_id"],
           "prompt": _prompt_p2v(step_t, step_r, names[gt]),
           "image_path": [s["init"]["path"], td["path"]] + [opts[L]["path"] for L in OPTION_LETTERS],
           "image_detail": {"init_view": init, "top_down_view": td,
                            **{f"view_{i}": det(opts[L]["path"], opts[L]["c2w"]) for i, L in enumerate(OPTION_LETTERS)}},
           "gt_answer": gt, "meta": dict(meta)}
    v2p = {"scene_id": scene_id, "sample_id": s["sample_id"],
           "prompt": _prompt_v2p(step_t, step_r, names),
           "image_path": [s["init"]["path"], td["path"], opts[gt]["path"]],
           "image_detail": {"init_view": init, "top_down_view": td, "target_view": target},
           "gt_answer": gt, "meta": {"used_only_gt": True, **meta}}
    ivp_meta = {k: meta[k] for k in ("step_translation_m", "step_rotation_deg", "pitch_limit_deg",
                                    MOVEMENT_FLAG_KEY, ACTION_SPACE_VERSION_KEY, "world_up_axis",
                                    "gt_action_seq_letters", "gt_action_seq_names", "generator", "renderer",
                                    "image_size")}
    ivp = {"scene_id": scene_id, "sample_id": s["sample_id"], "prompt": _prompt_ivp(),
           "image_path": [s["init"]["path"], td["path"], opts[gt]["path"]],
           "image_detail": {"init_view": init, "top_down_view": td, "target_view": target},
           "gt_answer": {"pose_c2w": opts[gt]["c2w"], "gs_pose": opts[gt]["state"]},
           "meta": ivp_meta}
    return {"p2v": p2v, "v2p": v2p, "ivp": ivp}


def sample_views(s: Dict[str, Any], views: str) -> List[str]:
    """Image paths a sample shows: ``ivp`` = initial + target; ``all`` = + the distractors."""
    gt = next(o for o in s["options"] if o["is_gt"])
    paths = [s["init"]["path"], gt["path"]]
    if views == "all":
        paths += [o["path"] for o in s["options"] if not o["is_gt"]]
    return paths


def load_shards(out_root: str) -> Dict[str, Dict[str, Any]]:
    d = Path(out_root) / "_shards" / "scenes"
    return {p.stem: json.loads(p.read_text()) for p in sorted(d.glob("*.json"))}


# ----------------------------------------------------------------------------- repair
def repair_path(out_root: str, scene_id: str) -> Path:
    return Path(out_root) / "_shards" / "repair" / f"{scene_id}.json"


def load_repairs(out_root: str) -> Dict[str, Dict[str, Any]]:
    d = Path(out_root) / "_shards" / "repair"
    return {p.stem: json.loads(p.read_text()) for p in sorted(d.glob("*.json"))} if d.is_dir() else {}


def repair_record(repairs: Dict[str, Dict[str, Any]], scene_id: str, s: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return ((repairs.get(scene_id) or {}).get("samples") or {}).get(str(s["sample_idx"]))


def ivp_verdict(s: Dict[str, Any], verdicts: Dict[str, str]) -> Optional[str]:
    """KEEP / FILTER for the initial + target views; None while one of them has no verdict."""
    vs = [verdicts.get(p) for p in sample_views(s, "ivp")]
    if "FILTER" in vs:
        return "FILTER"
    return "KEEP" if all(v == "KEEP" for v in vs) else None


def filtered_slots(s: Dict[str, Any], verdicts: Dict[str, str]) -> Optional[List[int]]:
    """Option slots (0..3) of the distractors judged FILTER; None while one has no verdict."""
    out = []
    for i, o in enumerate(s["options"]):
        if o["is_gt"]:
            continue
        v = verdicts.get(o["path"])
        if v not in ("KEEP", "FILTER"):
            return None
        if v == "FILTER":
            out.append(i)
    return out


def pool_to_judge(rec: Dict[str, Any], verdicts: Dict[str, str]) -> List[str]:
    """Pool candidates that still need a verdict, lazily: walking the pool in order, an unjudged
    candidate is counted as if it were KEEP, so only as many are asked for as could be needed."""
    need = len(rec["filtered_slots"])
    out = []
    for c in rec["pool"]:
        if need <= 0:
            break
        v = verdicts.get(c["path"])
        if v == "FILTER":
            continue
        if v != "KEEP":
            out.append(c["path"])
        need -= 1
    return out


def resolve_sample(s: Dict[str, Any], rec: Optional[Dict[str, Any]], verdicts: Dict[str, str]
                   ) -> Tuple[Optional[Dict[str, Any]], str]:
    """(sample with every FILTER distractor replaced by the first KEEP pool candidate, slot order;
    status) -- status ``clean`` / ``repaired``, or (None, ``unjudged`` / ``no_repair_record`` /
    ``unrepaired``) when it cannot be completed."""
    slots = filtered_slots(s, verdicts)
    if slots is None:
        return None, "unjudged"
    if not slots:
        return s, "clean"
    if rec is None:
        return None, "no_repair_record"
    if list(rec["filtered_slots"]) != slots:
        raise RuntimeError(f"{s['sample_id']}: repair record was made for slots {rec['filtered_slots']}, "
                           f"verdicts now give {slots}; rerun `repair --force` for this scene")
    chosen = []
    for c in rec["pool"]:
        if len(chosen) == len(slots):
            break
        v = verdicts.get(c["path"])
        if v == "KEEP":
            chosen.append(c)
        elif v != "FILTER":
            return None, "unjudged"
    if len(chosen) < len(slots):
        return None, "unrepaired"
    new = copy.deepcopy(s)
    for slot, c in zip(slots, chosen):
        new["options"][slot].update({k: copy.deepcopy(c[k]) for k in ("path", "seq", "c2w", "state", "image_stats")})
        new["options"][slot]["repaired_from"] = s["options"][slot]["path"]
    return new, "repaired"


def config_from_shard(shard: Dict[str, Any], out_root: str, gs_root: str) -> Config:
    names = {f.name for f in dataclasses.fields(Config)}
    kw = {k: v for k, v in shard["config"].items() if k in names}
    kw.update(out_root=out_root, gs_root=gs_root)
    return Config(**kw)


def stage_repair(out_root: str, scenes: Sequence[str], judge_model: str, gs_root: str, force: bool = False,
                 pool_factor: int = 2, pool_extra: int = 1, tries_per_candidate: int = 20) -> None:
    """Replacement pools for the FILTER distractors of samples whose initial + target are KEEP."""
    out = Path(out_root)
    shards = load_shards(out_root)
    verdicts = load_verdicts(out_root, [judge_model])[judge_model]
    for sid in scenes:
        path = repair_path(out_root, sid)
        if path.exists() and not force:
            print(f"[repair] {sid}: record exists, skip", flush=True)
            continue
        shard = shards.get(sid)
        if shard is None:
            raise FileNotFoundError(f"no shard for scene {sid}")
        t0 = time.time()
        todo, stats = [], collections.Counter()
        for s in shard["samples"]:
            iv = ivp_verdict(s, verdicts)
            if iv is None:
                raise RuntimeError(f"{s['sample_id']}: initial/target not judged by {judge_model}; run the judge first")
            if iv == "FILTER":
                stats["ivp_filtered"] += 1
                continue
            slots = filtered_slots(s, verdicts)
            if slots is None:
                raise RuntimeError(f"{s['sample_id']}: distractors not judged by {judge_model} "
                                   f"(paper_judge --views distractors)")
            stats["kept_clean" if not slots else "to_repair"] += 1
            stats["slots_to_repair"] += len(slots)
            if slots:
                todo.append((s, slots))
        recs: Dict[str, Any] = {}
        if todo:
            cfg = config_from_shard(shard, out_root, gs_root)
            g = SceneGen(sid, cfg)
            try:
                if abs(g.step_t - float(shard["step_translation_m"])) > 1e-9:
                    raise RuntimeError(f"{sid}: step {g.step_t} != shard step {shard['step_translation_m']}")
                for s, slots in todo:
                    idx = int(s["sample_idx"])
                    g.rng = random.Random(f"{cfg.seed}:{sid}:repair:{idx}")
                    st = s["init"]["state"]
                    p = st["position"]
                    init = make_vm(cfg, g.step_t, (p["x"], p["y"], p["z"]), st["yaw"], st["pitch"])
                    if np.abs(init.get_c2w() - np.asarray(s["init"]["c2w"])).max() > 1e-6:
                        raise RuntimeError(f"{s['sample_id']}: initial state does not reproduce the stored pose")
                    # the final set = ground truth + KEEP distractors + whichever candidates get chosen,
                    # so every candidate is kept apart from all of those and from the earlier candidates
                    # (ground truth first: the ``paper`` options rule checks only against it)
                    others = [np.asarray(o["c2w"]) for o in s["options"] if o["is_gt"]] + \
                        [np.asarray(o["c2w"]) for i, o in enumerate(s["options"]) if i not in slots and not o["is_gt"]]
                    seqs = [list(o["seq"]) for o in s["options"]]
                    n_pool = pool_factor * len(slots) + pool_extra
                    pool, tries, why_counts = [], 0, collections.Counter()
                    while len(pool) < n_pool and tries < tries_per_candidate * n_pool:
                        tries += 1
                        res, why = g.candidate_option(init, others, seqs)
                        if res is None:
                            why_counts[why] += 1
                            continue
                        cand, vm, img, ist = res
                        rel = f"{sid}/sample_{idx:03d}/repl_{len(pool):02d}.png"
                        _save_png(img, out / rel)
                        pool.append({"path": rel, "seq": cand, "c2w": vm.get_c2w().tolist(), "state": vm.get_state(),
                                     "image_stats": ist})
                        others.append(vm.get_c2w())
                        seqs.append(cand)
                    stats["candidates"] += len(pool)
                    stats["short_pools"] += len(pool) < n_pool
                    recs[str(idx)] = {"filtered_slots": slots, "pool": pool, "tries": tries,
                                      "rejections": dict(why_counts)}
            finally:
                g.close()
        _write_json(path, {"scene_id": sid, "judge_model": judge_model, "pool_rule": f"{pool_factor}n+{pool_extra}",
                           "seed_rule": "{seed}:{scene}:repair:{sample_idx}", "samples": recs,
                           "stats": dict(stats), "seconds": round(time.time() - t0, 1)})
        print(f"[repair] {sid}: {dict(stats)} {time.time() - t0:.1f}s", flush=True)


# ----------------------------------------------------------------------------- select
def load_verdicts(out_root: str, models: Sequence[str]) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    for m in models:
        path = Path(out_root) / "_judge" / f"{m}.jsonl"
        d: Dict[str, str] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r["verdict"] != "ERROR" or r["path"] not in d:
                        d[r["path"]] = r["verdict"]
        out[m] = d
    return out


def stage_select(out_root: str, split_scenes: Dict[str, List[str]], judge_models: Sequence[str],
                 views: Dict[str, str], per_scene_cap: Optional[Dict[str, int]] = None,
                 allow_unjudged: bool = False, per_scene_slots: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    """Rows of every kept sample -> ``<task>_<split>.jsonl`` + ``dataset_manifest.json``.

    ``views[split]``: ``ivp`` keeps a sample when its initial + target views are KEEP under every
    model in ``judge_models``; ``all`` when every view it shows is (the paper's rule); ``repair``
    (one judge model) when initial + target are KEEP and every FILTER distractor has a KEEP
    replacement (``stage_repair``). An empty ``judge_models`` keeps every generated sample.
    ``per_scene_slots`` keeps only generation slots < N; ``per_scene_cap`` then trims each scene to
    its first N kept samples in slot order (both deterministic).
    """
    shards = load_shards(out_root)
    verdicts = load_verdicts(out_root, judge_models)
    repairs = load_repairs(out_root)
    manifest: Dict[str, Any] = {"generator": GENERATOR_TAG, "judge_models": list(judge_models), "views": views,
                                "per_scene_slots": per_scene_slots or {}, "per_scene_cap": per_scene_cap or {},
                                "splits": {}, "scenes": {}}
    for split, scenes in split_scenes.items():
        rows = {k: [] for k in TASK_FILES}
        stats = collections.Counter()
        mode = views.get(split, "all")
        if mode not in ("ivp", "all", "repair"):
            raise ValueError(f"{split}: views must be ivp / all / repair, not {mode!r}")
        if mode == "repair" and len(judge_models) != 1:
            raise ValueError(f"{split}: views=repair takes exactly one judge model")
        slots_cap = (per_scene_slots or {}).get(split)
        for sid in scenes:
            shard = shards.get(sid)
            if shard is None:
                raise FileNotFoundError(f"{split}: no shard for scene {sid}")
            kept_here, gen_here, repaired_here = 0, 0, 0
            for smp in shard["samples"]:
                if slots_cap is not None and int(smp["sample_idx"]) >= slots_cap:
                    continue
                gen_here += 1
                stats["generated"] += 1
                vs = sample_views(smp, "ivp" if mode == "repair" else mode)
                ok = True
                for m in judge_models:
                    vm = verdicts[m]
                    missing = [p for p in vs if vm.get(p) in (None, "ERROR")]
                    if missing and not allow_unjudged:
                        raise RuntimeError(f"{split}/{sid}: {len(missing)} views without a {m} verdict, e.g. {missing[0]}")
                    if any(vm.get(p) == "FILTER" for p in vs):
                        ok = False
                if not ok:
                    stats["judge_filtered"] += 1
                    continue
                final = smp
                if mode == "repair":
                    final, why = resolve_sample(smp, repair_record(repairs, sid, smp), verdicts[judge_models[0]])
                    if final is None:
                        if why in ("unjudged", "no_repair_record") and not allow_unjudged:
                            raise RuntimeError(f"{split}/{smp['sample_id']}: {why} (judge --views distractors / "
                                               f"repair / judge --views repair)")
                        stats[f"distractor_{why}"] += 1
                        continue
                    if why == "repaired":
                        n_rep = sum(1 for o in final["options"] if "repaired_from" in o)
                        stats["repaired_samples"] += 1
                        stats["repaired_slots"] += n_rep
                cap = (per_scene_cap or {}).get(split)
                if cap is not None and kept_here >= cap:
                    stats["over_cap"] += 1
                    continue
                kept_here += 1
                repaired_here += final is not smp
                stats["kept"] += 1
                r = rows_for_sample(shard, final)
                for k in TASK_FILES:
                    rows[k].append(r[k])
            manifest["scenes"][sid] = {"split": split, "step_translation_m": shard["step_translation_m"],
                                       "generated": gen_here, "kept": kept_here, "repaired": repaired_here,
                                       "slots": shard["config"]["samples_per_scene"] if slots_cap is None
                                       else min(slots_cap, shard["config"]["samples_per_scene"]),
                                       "counts": shard["counts"]}
        for k, base in TASK_FILES.items():
            path = Path(out_root) / f"{base}_{split}.jsonl"
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text("".join(json.dumps(r) + "\n" for r in rows[k]))
            os.replace(tmp, path)
        lens = collections.Counter(len(r["meta"]["gt_action_seq_letters"]) for r in rows["ivp"])
        steps = [r["meta"]["step_translation_m"] for r in rows["ivp"]]
        manifest["splits"][split] = {
            "scenes": len(scenes), "pairs": len(rows["ivp"]), **dict(stats),
            "gt_len_hist": {str(k): lens[k] for k in sorted(lens)},
            "short_le5": sum(v for k, v in lens.items() if k <= 5), "long_ge6": sum(v for k, v in lens.items() if k >= 6),
            "step_min": min(steps) if steps else None, "step_max": max(steps) if steps else None,
            "gt_letter_hist": dict(collections.Counter(r["gt_answer"] for r in rows["p2v"])),
        }
    _write_json(Path(out_root) / "dataset_manifest.json", manifest)
    return manifest


# ----------------------------------------------------------------------------- CLI
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="stage", required=True)
    sp = sub.add_parser("scenes")
    sp.add_argument("--out_root", required=True)
    sp.add_argument("--scenes", required=True, help="comma list or a file with one scene id per line")
    sp.add_argument("--samples_per_scene", type=int, default=24)
    sp.add_argument("--options", default="exchangeable", choices=["exchangeable", "paper"])
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--gs_root", default=default_root())
    sp.add_argument("--force", action="store_true")
    sl = sub.add_parser("select")
    sl.add_argument("--out_root", required=True)
    sl.add_argument("--splits", required=True, help='JSON file {"train": [scenes], "dev": [...], "test": [...]}')
    sl.add_argument("--judge_models", default="", help="comma list; empty = keep all generated samples")
    sl.add_argument("--views", default='{"train": "all", "dev": "all", "test": "all"}')
    sl.add_argument("--per_scene_cap", default="{}")
    sl.add_argument("--per_scene_slots", default="{}", help='JSON {"test": 24}: only generation slots < N')
    sl.add_argument("--allow_unjudged", action="store_true")
    rp = sub.add_parser("repair")
    rp.add_argument("--out_root", required=True)
    rp.add_argument("--scenes", default="", help="comma list or file; empty = every scene with a shard")
    rp.add_argument("--judge_model", default="gpt-5.1")
    rp.add_argument("--gs_root", default=default_root())
    rp.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    if args.stage == "select":
        m = stage_select(args.out_root, json.loads(Path(args.splits).read_text()),
                         [x for x in args.judge_models.split(",") if x], json.loads(args.views),
                         json.loads(args.per_scene_cap), args.allow_unjudged, json.loads(args.per_scene_slots))
        print(json.dumps(m["splits"], indent=1))
        return 0

    def scene_list(arg: str) -> List[str]:
        if os.path.isfile(arg):
            return [ln.split("#", 1)[0].strip() for ln in open(arg) if ln.split("#", 1)[0].strip()]
        return [s.strip() for s in arg.split(",") if s.strip()]

    if args.stage == "repair":
        scenes = scene_list(args.scenes) if args.scenes else sorted(load_shards(args.out_root))
        stage_repair(args.out_root, scenes, args.judge_model, args.gs_root, force=args.force)
        return 0
    if args.stage == "scenes":
        cfg = Config(out_root=args.out_root, gs_root=args.gs_root, samples_per_scene=args.samples_per_scene,
                     options=args.options, seed=args.seed)
        stage_scenes(cfg, scene_list(args.scenes), force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
