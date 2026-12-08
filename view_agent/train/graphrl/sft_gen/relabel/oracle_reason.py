"""Oracle-plan SFT with model-written reasoning (dataset B): a served VLM rationalises each oracle answer.

    python -m view_agent.train.graphrl.sft_gen.relabel.oracle_reason --src exps/sft/oracle_answer_sft_e3_k4573 \
        --url http://127.0.0.1:8311/v1 --model <served name> --out exps/sft/oracle_reason_sft_e3_k4573 --name oracle_reason_sft_e3

For every row of an ``oracle_plan`` dataset the model sees the row's system + user messages (images inlined) plus a note with
that turn's oracle answer, and an assistant turn prefilled with "<think>"; it continues until "</think>". The new dataset's
reply is ``<think>{generated}</think><answer>{oracle answer}</answer>`` (evaluated with ``format: answer``, which reads only
the answer). Generations are cached in <out>/reasoning.jsonl, so a rerun resumes.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import urllib.request
from pathlib import Path

from view_agent.train.graphrl.sft_gen.relabel.grail_selfreason import messages_of

ANS_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
HINT = ("\n\n(For writing your reasoning only: the correct answer for this turn is <answer>{a}</answer>. Write your real "
        "reasoning inside <think>, 2-4 concrete sentences -- never a placeholder like '...': what the current view shows versus "
        "the target view and the top-down reference, where the target camera is relative to you (ahead / behind, left / right, "
        "up / down, turned left / right), and why these actions, or submitting now, are right. Reason as if you worked it out "
        "yourself; do not mention this note.)")
MIN_TOKENS = 40         # the system prompt's format example is "<think>...</think>": without a floor the model copies "..."


def one(i: int, rec: dict, root: Path, url: str, model: str, max_tokens: int, temperature: float) -> dict:
    answer = ANS_RE.search(rec["messages"][-1]["content"]).group(1)
    msgs = messages_of(rec, root)                   # system, user (images inlined), assistant prefill "<reasoning>"
    user = msgs[1]["content"]
    if isinstance(user, list):
        user.append({"type": "text", "text": HINT.format(a=answer)})
    else:
        msgs[1]["content"] = user + HINT.format(a=answer)
    msgs[-1] = {"role": "assistant", "content": "<think>"}
    body = {"model": model, "messages": msgs, "continue_final_message": True, "add_generation_prompt": False,
            "stop": ["</think>"], "max_tokens": max_tokens, "min_tokens": MIN_TOKENS, "temperature": temperature}
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            text = json.loads(r.read())["choices"][0]["message"]["content"] or ""
    except Exception as ex:                        # noqa: BLE001
        return {"row": i, "text": "", "error": str(ex)[:200]}
    text = text.split("</think>")[0].replace("<think>", "")
    text = re.split(r"</?answer>", text)[0].strip()          # the model sometimes closes with a stray </answer>
    if len(text) < 40 or text.strip(". ") == "":
        return {"row": i, "text": "", "error": f"degenerate reasoning: {text[:40]!r}"}
    return {"row": i, "text": text}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--workers", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--limit", type=int, default=0, help="generate only this many rows (a prompt check); no dataset is written")
    a = ap.parse_args()
    src, root, out = Path(a.src), Path(a.root), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    info = json.loads((src / "dataset_info.json").read_text()); sname = next(iter(info))
    recs = json.loads((src / info[sname]["file_name"]).read_text())
    cache = out / "reasoning.jsonl"
    done = {}
    if cache.is_file():
        for l in open(cache):
            try:
                d = json.loads(l)
            except json.JSONDecodeError:          # a line cut off by a crash / full disk
                continue
            if not d.get("error") and d.get("text"):
                done[d["row"]] = d["text"]
    todo = [(i, r) for i, r in enumerate(recs) if i not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(todo)} rows to generate ({len(done)} cached)", flush=True)
    with open(cache, "a", encoding="utf-8") as fh, concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(one, i, r, root, a.url, a.model, a.max_tokens, a.temperature) for i, r in todo]
        for k, f in enumerate(concurrent.futures.as_completed(futs)):
            d = f.result(); fh.write(json.dumps(d, ensure_ascii=False) + "\n")
            if not d.get("error") and d.get("text"):
                done[d["row"]] = d["text"]
            if k % 500 == 0:
                print(k, (d.get("text") or d.get("error", ""))[:160].replace("\n", " "), flush=True)
    if a.limit:
        print("limit run: no dataset written"); return
    missing = [i for i in range(len(recs)) if i not in done]
    if missing:
        raise SystemExit(f"{len(missing)} rows without reasoning; rerun to resume")
    new = []
    for i, r in enumerate(recs):
        answer = ANS_RE.search(r["messages"][-1]["content"]).group(1)
        msgs = [dict(m) for m in r["messages"]]
        msgs[-1]["content"] = f"<think>{done[i]}</think><answer>{answer}</answer>"
        new.append({"messages": msgs, "images": r["images"]})
    (out / f"{a.name}.json").write_text(json.dumps(new, ensure_ascii=False))
    di = {a.name: dict(info[sname], file_name=f"{a.name}.json")}
    (out / "dataset_info.json").write_text(json.dumps(di, indent=1))
    (out / "images.txt").write_text((src / "images.txt").read_text())
    (out / "stats.json").write_text(json.dumps({"name": a.name, "rows": len(new), "src": str(src), "model": a.model,
                                                "temperature": a.temperature, "format": "answer (think + answer)"}, indent=1))
    print(f"{out}: {len(new)} rows", flush=True)


if __name__ == "__main__":
    main()
