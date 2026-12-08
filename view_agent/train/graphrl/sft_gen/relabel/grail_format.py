"""Rewrite an existing relabel dataset into the GRAIL response format (``format: grail`` in the IVP env).

    python -m view_agent.train.graphrl.sft_gen.relabel.grail_format \
        --src exps/sft/her_nemi_graph_343_sft_e3_k1536 --out exps/sft/grail_v1_343_sft_e3_k1536 --name grail_v1_343_sft_e3 \
        [--reasoning empty|keep|file:<jsonl id->text>]

Per row (same demos, images, history and executed answer as the source):

    <reasoning>{reasoning}</reasoning>
    <perception>
    target_encounter=yes|no            # some pose seen so far (history views + current) is inside the target's threshold
    relative_pose=(+F.FF,+R.RR,+U.UU,+DRX,+DRY,+DRZ)   # target camera vs current camera: forward/right/up in metres along
    </perception>                                     #   the current heading, rotation differences in degrees
    <belief>
    target_pose=(+X.XX,+Y.YY,+Z.ZZ,+RX,+RY,+RZ)
    </belief>
    <answer>{same answer as the source}</answer>

and the system prompt's OUTPUT FORMAT block is swapped for the grail instruction, exactly as the env renders it.
``--reasoning empty`` (default) leaves the reasoning section empty (train with or without ``mask_reasoning_span``);
``keep`` keeps the source row's reasoning text; ``file:`` takes model-generated reasoning (see grail_selfreason.py).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter
from pathlib import Path

from view_agent.envs._common.parse import get_format_instruction
from view_agent.train.graphrl.sft_gen._common.nav import within_threshold
from view_agent.train.graphrl.sft_gen.relabel.geo_reason import ANS_RE, POSE_RE, _wrap, offset

HIST_RE = re.compile(r"turn \d+ view\n<image>\ncamera pose: \[tx=([-\d.]+), ty=([-\d.]+), tz=([-\d.]+), rx=([-\d.]+)°, "
                     r"ry=([-\d.]+)°, rz=([-\d.]+)°\]")
REASON_RE = re.compile(r"<reasoning>(.*?)</reasoning>", re.S)
ACTION_DESC = ("where each action_i is one of the navigation actions listed above (at most {n} per turn), or the single action "
               "submit(tx,ty,tz,rx,ry,rz) on its own to end the episode.")


def _s(x: float, w: int, d: int) -> str:
    x = round(float(x), d)
    return f"{(0.0 if x == 0 else x):+0{w}.{d}f}"          # no "-00.00"


def fmt_rel(off) -> str:
    a, r, u, yaw, pitch = off
    return f"({_s(a, 6, 2)},{_s(r, 6, 2)},{_s(u, 6, 2)},{_s(round(pitch), 4, 0)},{_s(0, 4, 0)},{_s(round(yaw), 4, 0)})"


def fmt_abs(p) -> str:
    ang = [0.0 if abs(_wrap(x)) < 1e-6 else _wrap(x) for x in p[3:]]
    return f"({_s(p[0], 6, 2)},{_s(p[1], 6, 2)},{_s(p[2], 6, 2)}," + ",".join(_s(round(a), 4, 0) for a in ang) + ")"


def grail_reply(user: str, target, answer: str, reasoning: str) -> str:
    cur = [float(x) for x in POSE_RE.search(user).groups()]
    seen = [[float(x) for x in m.groups()] for m in HIST_RE.finditer(user)] + [cur]
    enc = any(within_threshold(p, target) for p in seen)
    return (f"<reasoning>{reasoning}</reasoning>\n<perception>\ntarget_encounter={'yes' if enc else 'no'}\n"
            f"relative_pose={fmt_rel(offset(cur, target))}\n</perception>\n<belief>\ntarget_pose={fmt_abs(target)}\n</belief>\n"
            f"<answer>{answer}</answer>")


def swap_format(system: str, max_actions: int = 4) -> str:
    kw = dict(action_example="action_1|action_2|...", action_description=ACTION_DESC.format(n=max_actions))
    old, new = get_format_instruction("graphrl", **kw), get_format_instruction("grail", **kw)
    assert old in system, "source system prompt does not carry the graphrl OUTPUT FORMAT block"
    return system.replace(old, new)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--reasoning", default="empty", help="empty | keep | file:<jsonl with {row, text}>")
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads((src / "dataset_info.json").read_text())
    old_name = next(iter(info))
    records = json.loads((src / info[old_name]["file_name"]).read_text())
    sft = json.loads((src / "sft.json").read_text())
    demos = {d["demo_id"]: d for d in json.loads((src / "demos.json").read_text())}
    gen = {}
    if args.reasoning.startswith("file:"):
        for l in open(args.reasoning[5:], encoding="utf-8"):
            d = json.loads(l)
            gen[int(d["row"])] = d["text"]
    c = Counter()
    for i, (rec, row) in enumerate(zip(records, sft)):
        user = row["messages"][1]["content"]
        a = row["messages"][2]["content"]
        ans = ANS_RE.search(a).group(1).strip()
        if args.reasoning == "keep":
            m = REASON_RE.search(a); reasoning = m.group(1).strip() if m else ""
        elif gen:
            reasoning = gen.get(i, "")
            c["reasoning_missing"] += i not in gen
        else:
            reasoning = ""
        new = grail_reply(user, demos[row["meta"]["demo_id"]]["target_pose"], ans, reasoning)
        sysm = swap_format(row["messages"][0]["content"])
        for msgs in (rec["messages"], row["messages"]):
            msgs[0]["content"] = sysm
            msgs[2]["content"] = new
        c["encounter_yes" if "target_encounter=yes" in new else "encounter_no"] += 1
        c["submit" if ans.startswith("submit") else "nav"] += 1
    (out / f"{args.name}.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    (out / "dataset_info.json").write_text(json.dumps({args.name: {**info[old_name], "file_name": f"{args.name}.json"}}, indent=2),
                                           encoding="utf-8")
    (out / "sft.json").write_text(json.dumps(sft, ensure_ascii=False), encoding="utf-8")
    for f in ("demos.json", "images.txt"):
        shutil.copy(src / f, out / f)
    stats = json.loads((src / "stats.json").read_text()) if (src / "stats.json").is_file() else {}
    stats.update({"name": args.name, "derived_from": str(src), "format": "grail", "reasoning": args.reasoning, "rows_by_kind": dict(c)})
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"{out}: {len(records)} rows {dict(c)}")


if __name__ == "__main__":
    main()
