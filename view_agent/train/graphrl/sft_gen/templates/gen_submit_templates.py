"""Generate the submit-turn reasoning templates with Qwen3-VL-8B-Instruct (text only).

    python -m view_agent.train.graphrl.sft_gen.templates.gen_submit_templates \
        --model <local snapshot of Qwen/Qwen3-VL-8B-Instruct> --n 30

Writes ``submit_reasoning.json`` next to this file: {"model": ..., "templates": [...]}.
Each template is one to three sentences in the voice of the agent: the view seen on the
previous turn matches the target view, so the agent submits that view's camera pose
(which the trajectory history lists) without moving further.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

PROMPT = """You write short first-person sentences for a camera-navigation agent.

Situation: the agent controls a camera in a 3D room and must submit the camera pose of a
TARGET VIEW. Each turn it sees its current view; a TRAJECTORY HISTORY lists every earlier
turn's view and camera pose. On this turn the agent realises that the view it saw on the
PREVIOUS turn already matches the target view (same objects, same layout, same viewpoint),
so it should stop and submit the camera pose recorded for that previous view.

Write {n} different ways the agent could state this reasoning, one per line, numbered
"1." to "{n}.". Each: one to three sentences, first person, present tense, concrete but
generic (do not name specific objects or numbers), varied wording. Mention that the pose
comes from the history entry of the previous turn and that no further movement is needed."""


PROMPT_HERE = """You write short first-person sentences for a camera-navigation agent.

Situation: the agent controls a camera in a 3D room and must submit the camera pose of a
TARGET VIEW. Each turn it sees its current view and knows its current camera pose. On this
turn the agent realises that its CURRENT view is the target view (same objects, same layout,
same viewpoint), so it should stop and submit its current camera pose.

Write {n} different ways the agent could state this reasoning, one per line, numbered
"1." to "{n}.". Each: one to three sentences, first person, present tense, concrete but
generic (do not name specific objects or numbers), varied wording. Mention that the current
view matches the target and that no further movement is needed."""

PROMPT_NEAR = """You write short first-person sentences for a camera-navigation agent.

Situation: the agent controls a camera in a 3D room and must submit the camera pose of a
TARGET VIEW. Each turn it sees its current view and knows its current camera pose; moving
is done with fixed steps (translate one step, rotate one step). On this turn the agent
realises that the target view is only one or two steps away from where it stands now: it can
tell from the current view and the target view how the target viewpoint sits relative to
its own pose, so instead of walking there it works out the target's camera pose from its
current pose and submits it directly.

Write {n} different ways the agent could state this reasoning, one per line, numbered
"1." to "{n}.". Each: one to three sentences, first person, present tense, concrete but
generic (do not name specific objects; you may say "a step" or "one or two steps" but no
other numbers), varied wording. Mention that the target is close, that its pose can be read
off from the current pose, and that walking there is unnecessary."""

PROMPT_EXPLORE = """You write short first-person sentences for a camera-navigation agent.

Situation: the agent controls a camera in a 3D room and must find a TARGET VIEW and submit
its camera pose. Each turn it sees its current view and a top-down reference. On this turn the
target view is NOT in sight yet: the agent decides to keep moving to explore and get a better
look at the room before it can locate the target.

Write {n} different ways the agent could state this reasoning, one per line, numbered
"1." to "{n}.". Each: one to three sentences, first person, present tense, concrete but
generic (do not name specific objects, directions or numbers, and do not describe the target),
varied wording. Mention that the target is not reached yet and that the next moves are meant to
explore or reposition."""

PROMPTS = {"prev": PROMPT, "here": PROMPT_HERE, "near": PROMPT_NEAR, "explore": PROMPT_EXPLORE}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--kind", choices=sorted(PROMPTS), default="prev",
                    help="prev: the previous turn's view is the target (HER-final); here: the current view is the "
                         "target; near: the target is 1-2 steps away and is submitted without moving; explore: the "
                         "target is not in sight, the agent keeps moving (target-agnostic prefix reasoning)")
    ap.add_argument("--out", default=None, help="default submit_reasoning[_<kind>].json next to this file")
    args = ap.parse_args()
    if args.out is None:
        args.out = str(Path(__file__).with_name("submit_reasoning.json" if args.kind == "prev" else f"submit_reasoning_{args.kind}.json"))
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda")
    templates: list[str] = []
    rounds = 0
    while len(templates) < args.n and rounds < 4:
        rounds += 1
        msgs = [{"role": "user", "content": [{"type": "text", "text": PROMPTS[args.kind].format(n=args.n)}]}]
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], return_tensors="pt").to(model.device)
        out = model.generate(**inputs, max_new_tokens=2048, do_sample=True, temperature=0.9, top_p=0.95)
        reply = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        for line in reply.splitlines():
            m = re.match(r"^\s*\d+[.)]\s*(.+?)\s*$", line)
            if m:
                t = m.group(1).strip().strip('"')
                if 40 <= len(t) <= 400 and t not in templates:
                    templates.append(t)
    templates = templates[: args.n]
    Path(args.out).write_text(json.dumps({"model": args.model, "kind": args.kind, "templates": templates}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{args.out}: {len(templates)} templates")
    for t in templates[:5]:
        print(" -", t)


if __name__ == "__main__":
    main()
