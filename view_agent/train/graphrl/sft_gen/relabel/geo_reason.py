"""Replace the reasoning of an existing relabel dataset with a pose-derived geometric rationale.

    python -m view_agent.train.graphrl.sft_gen.relabel.geo_reason \
        --src exps/sft/her_nemi_graph_343_sft_e3_k1536 --out exps/sft/her_nemi_graph_343_geo_sft_e3_k1536 \
        --name her_nemi_graph_343_geo_sft_e3 [--style geo|none]

Everything else of every row stays byte-identical (demos, images, perception, actions, submit answers); only the
text inside <reasoning>...</reasoning> changes. The rationale is computed from the exact poses (current view and the
demo's goal), i.e. it is what an agent that reads the relative pose off the two images correctly would say:

* navigation turn: where the goal camera is relative to the current camera (metres ahead / to the side / up, heading
  and pitch difference), and where it will be after this turn's actions -- a statement about the executed actions
  (always true), not a planner's plan.
* reach submit (goal inside the threshold): the views match -> submit the current pose.
* near-miss submit: the remaining offset in steps and the resulting pose, i.e. the arithmetic of the submit.

``--style none`` writes an empty-content rationale ("") to test whether reasoning text matters at all.
``--style geo_td`` prefixes the geo rationale with where both cameras stand on the TOP-DOWN REFERENCE (percent from the left /
top of that image, and the facing direction on it), projected with the top-down camera's pose and intrinsics (``--jsonl``).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import List, Sequence

from view_agent.train.graphrl.sft_gen._common.nav import apply_actions, within_threshold

POSE_RE = re.compile(r"CURRENT VIEW[^\n]*\n<image>\ncamera pose: \[tx=([-\d.]+), ty=([-\d.]+), tz=([-\d.]+), "
                     r"rx=([-\d.]+)°, ry=([-\d.]+)°, rz=([-\d.]+)°\]")
ANS_RE = re.compile(r"<answer>(.*?)</answer>", re.S)
TD_RE = re.compile(r"TOP-DOWN REFERENCE\n<image>\ncamera pose: \[tx=([-\d.]+), ty=([-\d.]+), tz=([-\d.]+),")
DIRS = ["right", "up-right", "up", "up-left", "left", "down-left", "down", "down-right"]
REASON_RE = re.compile(r"<reasoning>.*?</reasoning>", re.S)
STEP_T, STEP_R = 0.5, 30.0


def _wrap(a: float) -> float:
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if abs(a + 180.0) < 1e-6 else a


def offset(cur: Sequence[float], tgt: Sequence[float]):
    """Goal camera relative to the current camera: (ahead, right, up) in metres in the current heading frame
    (forward = (-sin rz, cos rz), right = (cos rz, sin rz), up = +z), yaw to the left and pitch up in degrees."""
    dx, dy, dz = tgt[0] - cur[0], tgt[1] - cur[1], tgt[2] - cur[2]
    rz = math.radians(cur[5])
    ahead = -math.sin(rz) * dx + math.cos(rz) * dy
    right = math.cos(rz) * dx + math.sin(rz) * dy
    return ahead, right, dz, _wrap(tgt[5] - cur[5]), _wrap(tgt[3] - cur[3])


def _m(x: float) -> str:
    return f"{abs(x):.1f} m"


def yaw_class(yaw: float) -> str:
    if abs(yaw) < 1:
        return "yaw0"
    if abs(abs(yaw) - 180) < 1:
        return "yaw180"
    return "yaw_left" if yaw > 0 else "yaw_right"


def trans_class(off) -> str:
    """Dominant translation of the goal in the current heading frame."""
    a, r, u = off[0], off[1], off[2]
    if max(abs(a), abs(r), abs(u)) < 0.05:
        return "none"
    return max((abs(a), "ahead" if a > 0 else "behind"), (abs(r), "right" if r > 0 else "left"), (abs(u), "up" if u > 0 else "down"))[1]


def direction_class(cur: Sequence[float], tgt: Sequence[float]):
    off = offset(cur, tgt)
    return yaw_class(off[3]), trans_class(off)


def describe(off) -> str:
    ahead, right, up, yaw, pitch = off
    pos = []
    if abs(ahead) >= 0.05:
        pos.append(f"{_m(ahead)} {'ahead' if ahead > 0 else 'behind'}")
    if abs(right) >= 0.05:
        pos.append(f"{_m(right)} to my {'right' if right > 0 else 'left'}")
    if abs(up) >= 0.05:
        pos.append(f"{_m(up)} {'higher' if up > 0 else 'lower'}")
    p = ", ".join(pos) if pos else "at my position"
    rot = []
    if abs(yaw) >= 1:
        rot.append(f"turned {abs(yaw):.0f}° to my {'left' if yaw > 0 else 'right'}")
    if abs(pitch) >= 1:
        rot.append(f"tilted {abs(pitch):.0f}° {'up' if pitch > 0 else 'down'}")
    r = " and ".join(rot) if rot else "facing the same way"
    return f"{p}, {r}"


def steps_text(off) -> str:
    """The offset in action units (not a plan: just the components divided by the step sizes)."""
    ahead, right, up, yaw, pitch = off
    parts = []
    for v, pos, neg, unit in ((ahead, "forward", "back", STEP_T), (right, "right", "left", STEP_T), (up, "up", "down", STEP_T)):
        n = round(v / unit)
        if n:
            parts.append(f"{abs(n)} step{'s' if abs(n) > 1 else ''} {pos if n > 0 else neg}")
    for v, pos, neg, verb in ((yaw, "left", "right", "turn"), (pitch, "up", "down", "look")):
        n = round(v / STEP_R)
        if n:
            parts.append(f"{abs(n)} {verb}{'s' if abs(n) > 1 else ''} {pos if n > 0 else neg}")
    return ", ".join(parts) if parts else "no step"


def fmt_pose(p: Sequence[float]) -> str:
    return "[" + ", ".join(f"{x:.4f}" for x in p[:3]) + ", " + ", ".join(f"{_wrap(x) if abs(x) > 1e-6 else 0.0:.2f}" for x in p[3:]) + "]"


def topdown_text(cur: Sequence[float], tgt: Sequence[float], td: Sequence[float], K) -> str:
    """Both cameras on the top-down image (a nadir camera: image right = world +x, image up = world +y)."""
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    W, H = 2 * cx, 2 * cy

    def where(p):
        depth = td[2] - p[2]
        u, v = cx + fx * (p[0] - td[0]) / depth, cy - fy * (p[1] - td[1]) / depth
        rz = math.radians(p[5])
        ang = math.degrees(math.atan2(math.cos(rz), -math.sin(rz)))          # facing on the image, 0 = right, 90 = up
        return f"about {100 * u / W:.0f}% from the left and {100 * v / H:.0f}% from the top, facing {DIRS[round(ang / 45) % 8]}"
    return f"On the top-down reference I am {where(cur)}; the target camera is {where(tgt)}. "


def rationale(cur: List[float], tgt: List[float], answer: str, td_prefix: str = "") -> str:
    off = offset(cur, tgt)
    head = f"{td_prefix}Comparing the target view with my current view, the target camera is {describe(off)}"
    if answer.startswith("submit"):
        if within_threshold(cur, tgt):
            return f"{head}: the two views match, so I am at the target and submit my current pose."
        return (f"{head}, i.e. {steps_text(off)} from here. Applying that offset to my pose gives the target pose "
                f"{fmt_pose(tgt)}, which I submit.")
    acts = [a.strip() for a in answer.split("|") if a.strip()]
    after = apply_actions(cur, acts)
    return (f"{head} ({steps_text(off)}). After {' | '.join(acts)} it will be {describe(offset(after, tgt))}.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--style", choices=["geo", "geo_td", "none"], default="geo")
    ap.add_argument("--jsonl", default="data/viewagent15k_scannet/interactive_view_planning_train.jsonl", help="for geo_td: top-down intrinsics")
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads((src / "dataset_info.json").read_text())
    old_name = next(iter(info))
    records = json.loads((src / info[old_name]["file_name"]).read_text())
    sft = json.loads((src / "sft.json").read_text())
    demos = {d["demo_id"]: d for d in json.loads((src / "demos.json").read_text())}
    assert len(records) == len(sft), (len(records), len(sft))
    c = Counter()
    rows_j = [json.loads(l) for l in open(args.jsonl, encoding="utf-8")] if args.style == "geo_td" else []
    for rec, row in zip(records, sft):
        assert rec["messages"][1]["content"] == row["messages"][1]["content"]
        user = row["messages"][1]["content"]
        cur = [float(x) for x in POSE_RE.search(user).groups()]
        tgt = list(demos[row["meta"]["demo_id"]]["target_pose"])
        a = row["messages"][2]["content"]
        ans = ANS_RE.search(a).group(1).strip()
        td = ""
        if args.style == "geo_td":
            tdp = [float(x) for x in TD_RE.search(user).groups()]
            td = topdown_text(cur, tgt, tdp, rows_j[row["meta"]["jsonl_idx"]]["image_detail"]["top_down_view"]["c2w_intrinsics"])
        text = rationale(cur, tgt, ans, td) if args.style != "none" else ""
        new = REASON_RE.sub(lambda _m: f"<reasoning>{text}</reasoning>", a, count=1)
        assert new != a or args.style == "none"
        rec["messages"][2]["content"] = new
        row["messages"][2]["content"] = new
        c["submit" if ans.startswith("submit") else "nav"] += 1
    (out / f"{args.name}.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    info_new = {args.name: {**info[old_name], "file_name": f"{args.name}.json"}}
    (out / "dataset_info.json").write_text(json.dumps(info_new, indent=2), encoding="utf-8")
    (out / "sft.json").write_text(json.dumps(sft, ensure_ascii=False), encoding="utf-8")
    for f in ("demos.json", "images.txt"):
        shutil.copy(src / f, out / f)
    stats = json.loads((src / "stats.json").read_text()) if (src / "stats.json").is_file() else {}
    stats.update({"name": args.name, "derived_from": str(src), "reasoning_style": args.style, "rows_by_kind": dict(c)})
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"{out}: {len(records)} rows {dict(c)} style={args.style}")


if __name__ == "__main__":
    main()
