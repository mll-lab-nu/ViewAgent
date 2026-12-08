"""GRAIL: model-owned reasoning for a grail-format dataset (the reasoning is later masked from the loss).

    python -m view_agent.train.graphrl.sft_gen.relabel.grail_selfreason --src exps/sft/grail_v1_343_sft_e3_k1536 \
        --url http://127.0.0.1:8311/v1 --model <served name> --out exps/sft/grail_v1_343_sft_e3_k1536/selfreason.jsonl

For every row the served model (normally the SFT start model) sees exactly the row's system + user messages (images
inlined) and an assistant turn prefilled with "<reasoning>"; it continues until "</reasoning>" (SGLang
``continue_final_message``). Output: jsonl {"row": i, "text": reasoning}; feed it back with
``grail_format --reasoning file:<that jsonl>`` and train with ``mask_reasoning_span: true``.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import urllib.request
from pathlib import Path


def _img(path: Path) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()}}


def messages_of(rec: dict, root: Path) -> list:
    sysm, user = rec["messages"][0]["content"], rec["messages"][1]["content"]
    parts, imgs = user.split("<image>"), list(rec["images"])
    assert len(parts) == len(imgs) + 1, (len(parts), len(imgs))
    content = []
    for k, txt in enumerate(parts):
        if txt:
            content.append({"type": "text", "text": txt})
        if k < len(imgs):
            content.append(_img(root / imgs[k]))
    return [{"role": "system", "content": sysm}, {"role": "user", "content": content}, {"role": "assistant", "content": "<reasoning>"}]


def one(i: int, rec: dict, root: Path, url: str, model: str, max_tokens: int, temperature: float) -> dict:
    body = {"model": model, "messages": messages_of(rec, root), "continue_final_message": True, "add_generation_prompt": False,
            "stop": ["</reasoning>"], "max_tokens": max_tokens, "temperature": temperature}
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            text = json.loads(r.read())["choices"][0]["message"]["content"] or ""
    except Exception as ex:                        # noqa: BLE001
        return {"row": i, "text": "", "error": str(ex)[:200]}
    text = text.split("</reasoning>")[0].replace("<reasoning>", "").strip()
    return {"row": i, "text": text}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--workers", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    src, root, out = Path(a.src), Path(a.root), Path(a.out)
    info = json.loads((src / "dataset_info.json").read_text())
    recs = json.loads((src / info[next(iter(info))]["file_name"]).read_text())
    if a.limit:
        recs = recs[: a.limit]
    done = set()
    if out.is_file():
        done = {json.loads(l)["row"] for l in open(out) if not json.loads(l).get("error")}
    todo = [(i, r) for i, r in enumerate(recs) if i not in done]
    print(f"{len(todo)} rows to generate ({len(done)} done)")
    n_err = 0
    with open(out, "a", encoding="utf-8") as fh, concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(one, i, r, root, a.url, a.model, a.max_tokens, a.temperature) for i, r in todo]
        for k, f in enumerate(concurrent.futures.as_completed(futs)):
            d = f.result()
            n_err += bool(d.get("error"))
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
            if k % 500 == 0:
                print(k, "errors", n_err, (d.get("text") or d.get("error", ""))[:120], flush=True)
    print("done, errors", n_err)


if __name__ == "__main__":
    main()
