#!/usr/bin/env python3
"""Per-call statistics of an evaluation dump (raw_responses.json of every episode), per task and overall.

    python openweight/response_stats.py DUMP_DIR [--json OUT.json]
        DUMP_DIR holds tag_*/<episode>/raw_responses.json (eval_data_parallel.sh: $OUT/rollouts). Reports calls, finish reasons,
        prompt / completion tokens (sum, mean, p50, p95, max), replies whose thinking came back separately
        (reasoning_content / reasoning), and replies with empty content.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter


def responses(obj):
    """Every chat-completion dict in a (nested) raw_responses.json."""
    if isinstance(obj, dict):
        if "choices" in obj:
            yield obj
    elif isinstance(obj, list):
        for x in obj:
            yield from responses(x)


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def stats(files):
    fin, comp, prompt, reas_tok = Counter(), [], [], []
    with_reasoning = empty = n = 0
    for f in files:
        try:
            data = json.load(open(f))
        except Exception:
            continue
        for r in responses(data):
            n += 1
            ch = (r.get("choices") or [{}])[0] or {}
            fin[str(ch.get("finish_reason"))] += 1
            m = ch.get("message") or {}
            with_reasoning += bool((m.get("reasoning_content") or m.get("reasoning") or "").strip())
            empty += not (m.get("content") or "").strip()
            u = r.get("usage") or {}
            if u.get("completion_tokens") is not None:
                comp.append(int(u["completion_tokens"]))
            if u.get("prompt_tokens") is not None:
                prompt.append(int(u["prompt_tokens"]))
            rt = ((u.get("completion_tokens_details") or {}).get("reasoning_tokens"))
            if rt is not None:
                reas_tok.append(int(rt))
    def agg(xs):
        return {"sum": sum(xs), "mean": round(sum(xs) / len(xs), 1) if xs else None, "p50": pct(xs, .5),
                "p95": pct(xs, .95), "max": max(xs) if xs else None}
    return {"calls": n, "finish_reason": dict(fin), "completion_tokens": agg(comp), "prompt_tokens": agg(prompt),
            "reasoning_tokens": agg(reas_tok) if reas_tok else None, "replies_with_separate_reasoning": with_reasoning,
            "replies_with_empty_content": empty}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump")
    ap.add_argument("--json")
    a = ap.parse_args()
    out = {}
    allf = []
    for tag in sorted(glob.glob(os.path.join(a.dump, "tag_*"))):
        files = glob.glob(os.path.join(tag, "*", "raw_responses.json"))
        allf += files
        out[os.path.basename(tag)] = stats(files)
    out["all"] = stats(allf)
    for k, v in out.items():
        c = v["completion_tokens"]
        print(f"[response_stats] {k}: calls {v['calls']}, finish {v['finish_reason']}, completion tokens "
              f"sum {c['sum']} mean {c['mean']} p95 {c['p95']} max {c['max']}, separate reasoning "
              f"{v['replies_with_separate_reasoning']}, empty content {v['replies_with_empty_content']}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
