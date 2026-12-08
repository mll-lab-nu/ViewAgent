"""Rewrite the reach prefix reasoning of an already-built relabel dataset, in place.

    python -m view_agent.train.graphrl.sft_gen.relabel.rewrite_apply --dataset exps/sft/<name>_k2048 \
        --rewrite-url http://127.0.0.1:8311/v1 --rewrite-model base

``build.py`` writes ``rewrite_jobs.jsonl`` (one job per reach prefix turn: goal / current description,
action, old reasoning) so a dataset built without a rewrite server (the GPUs were training) can be
rewritten later. Replies go through the same validation; rows whose reply fails keep the old text.
``sft.json`` and the sharegpt file are patched row by row; ``rewrites.jsonl`` is the cache/record.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from view_agent.train.graphrl.sft_gen.relabel.build import rewrite_reasonings

_REASONING = re.compile(r"<reasoning>.*?</reasoning>", re.DOTALL)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--rewrite-url", required=True)
    ap.add_argument("--rewrite-model", default="base")
    ap.add_argument("--workers", type=int, default=64)
    args = ap.parse_args()
    d = Path(args.dataset)
    jobs = [json.loads(l) for l in open(d / "rewrite_jobs.jsonl", encoding="utf-8") if l.strip()]
    new = rewrite_reasonings(jobs, args.rewrite_url, args.rewrite_model, workers=args.workers, cache=d / "rewrites.jsonl")
    old_of = {j["id"]: j["old"] for j in jobs}
    rows = json.loads((d / "sft.json").read_text(encoding="utf-8"))
    info = json.loads((d / "dataset_info.json").read_text(encoding="utf-8"))
    name = next(iter(info))
    recs = json.loads((d / info[name]["file_name"]).read_text(encoding="utf-8"))
    assert len(rows) == len(recs)
    changed = 0
    for r, rec in zip(rows, recs):
        m = r["meta"]
        if not m["demo_id"].startswith("reach:") or m["turn"] > m["T"]:
            continue
        jid = f"{m['demo_id'][len('reach:'):]}:{m['turn']}"
        text = new.get(jid)
        if not text or text == old_of.get(jid):
            continue
        for msgs in (r["messages"], rec["messages"]):
            a = msgs[2]["content"]
            msgs[2]["content"] = _REASONING.sub(lambda _m: f"<reasoning>{text}</reasoning>", a, count=1)
        changed += 1
    (d / "sft.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    (d / info[name]["file_name"]).write_text(json.dumps(recs, ensure_ascii=False), encoding="utf-8")
    st = json.loads((d / "stats.json").read_text(encoding="utf-8"))
    st["reach"]["rewritten_turns"] = sum(1 for j in jobs if new.get(j["id"], j["old"]) != j["old"])
    st["settings"]["rewrite"] = True
    (d / "stats.json").write_text(json.dumps(st, indent=2), encoding="utf-8")
    print(f"{d}: {changed} prefix rows rewritten of {len(jobs)} jobs")


if __name__ == "__main__":
    main()
