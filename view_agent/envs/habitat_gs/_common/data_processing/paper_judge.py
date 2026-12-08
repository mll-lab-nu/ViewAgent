"""VLM recognisability judge for the Habitat-GS corpus, through an OpenAI-compatible gateway.

Paper App. F.2: "every sampled view is screened by a VLM judge for recognisability (3,096 generated
samples, 1,874 kept)". The rubric is the paper-era one, unchanged
(``filter_low_semantic.GS_FILTER_PROMPT``): one image, answer KEEP or FILTER.

``--views``: ``ivp`` the initial + target view of every sample; ``distractors`` the three
distractors of every sample whose initial + target are KEEP; ``repair`` the replacement pools of
``paper_corpus repair``, lazily and in rounds (a candidate is judged only while it could still be
needed); ``all`` every view of every sample (the paper's rule drops a sample on any FILTER).

Verdicts are cached per (model, image path) in ``<out>/_judge/<model>.jsonl`` (append-only,
resumable). Spend is tracked from the reported usage at public list prices and the run stops
once ``--max_usd`` is reached (in-flight calls finish). The endpoint is ``OPENAI_BASE_URL`` (default the
OpenAI API), the key is read from ``OPENAI_API_KEY`` and never printed or stored.

    set -a; source <repo>/.env; set +a
    python -m view_agent.envs.habitat_gs._common.data_processing.paper_judge \
        --out_root <corpus> --model gpt-5.1 --reasoning_effort none --views ivp --max_usd 40
"""
from __future__ import annotations

import argparse
import base64
import collections
import concurrent.futures
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from view_agent.envs.habitat_gs._common.data_processing.filter_low_semantic import GS_FILTER_PROMPT
from view_agent.envs.habitat_gs._common.data_processing.paper_corpus import (
    ivp_verdict, load_repairs, load_shards, pool_to_judge, repair_record, sample_views,
)

#: OpenAI-compatible endpoint (any gateway that serves the judge model); the key is OPENAI_API_KEY.
GATEWAY = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
#: (input, output) USD per million tokens, public list prices (same proxy as the frontier evals).
PRICES = {"gemini-3.1-pro-preview": (2.0, 12.0), "gpt-5.1": (1.25, 10.0)}


def parse_verdict(text: str) -> str:
    lines = [ln.strip().upper() for ln in (text or "").splitlines() if ln.strip()]
    for ln in reversed(lines):
        if "FILTER" in ln:
            return "FILTER"
        if "KEEP" in ln:
            return "KEEP"
    return "ERROR"


def usage_cost(model: str, usage: Dict[str, Any]) -> float:
    pin, pout = PRICES.get(model, (2.0, 12.0))
    p = usage.get("prompt_tokens") or 0
    c = usage.get("completion_tokens") or 0
    r = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    out = max(c, r if r > c else c, (usage.get("total_tokens") or 0) - p)
    return (p * pin + out * pout) / 1e6


class Judge:
    def __init__(self, model: str, reasoning_effort: Optional[str], max_retries: int = 6, timeout: float = 120.0):
        from openai import OpenAI

        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_retries = max_retries
        self.client = OpenAI(base_url=GATEWAY, api_key=os.environ["OPENAI_API_KEY"], timeout=timeout,
                             max_retries=0)

    def __call__(self, image_path: str) -> Dict[str, Any]:
        b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
        msg = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": GS_FILTER_PROMPT}]}]
        extra = {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}
        err = ""
        for attempt in range(self.max_retries):
            try:
                r = self.client.chat.completions.create(model=self.model, messages=msg,
                                                        max_completion_tokens=4096, **extra)
                text = r.choices[0].message.content or ""
                usage = r.usage.model_dump() if r.usage else {}
                v = parse_verdict(text)
                if v != "ERROR":
                    return {"verdict": v, "raw": text.strip()[-80:], "usage": usage,
                            "usd": usage_cost(self.model, usage)}
                err = f"unparsed: {text.strip()[-80:]!r}"
            except Exception as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {str(exc)[:160]}"
            time.sleep(min(60.0, 2.0 * 2 ** attempt))
        return {"verdict": "ERROR", "raw": err, "usage": {}, "usd": 0.0}


def load_cache(path: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                if d["verdict"] != "ERROR" or d["path"] not in out:
                    out[d["path"]] = d
    return out


def wanted_views(shards: Dict[str, Dict[str, Any]], views: str, verdicts: Dict[str, str],
                 repairs: Dict[str, Dict[str, Any]]) -> List[str]:
    """The image paths ``--views`` asks for, given the verdicts so far (see the module docstring)."""
    out: List[str] = []
    for sid, shard in shards.items():
        for s in shard["samples"]:
            if views in ("ivp", "all"):
                out += sample_views(s, views)
            elif ivp_verdict(s, verdicts) == "KEEP":
                if views == "distractors":
                    out += [o["path"] for o in s["options"] if not o["is_gt"]]
                else:
                    rec = repair_record(repairs, sid, s)
                    if rec is not None:
                        out += pool_to_judge(rec, verdicts)
    return sorted(set(out))


def judge_paths(judge: "Judge", root: Path, todo: Sequence[str], cache_path: Path, workers: int, spent: float,
                max_usd: float) -> Tuple[float, collections.Counter, bool]:
    """Judge ``todo`` in a thread pool, appending to the cache; (spent, verdict counts, cap hit)."""
    lock = threading.Lock()
    counts: collections.Counter = collections.Counter()
    t0 = time.time()
    stop = threading.Event()

    def work(rel: str):
        if stop.is_set():
            return None
        return rel, judge(str(root / rel))

    with open(cache_path, "a") as fh, concurrent.futures.ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(work, p) for p in todo]
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            out = f.result()
            if out is None:
                continue
            rel, res = out
            with lock:
                spent += res["usd"]
                counts[res["verdict"]] += 1
                fh.write(json.dumps({"path": rel, "model": judge.model, "reasoning_effort": judge.reasoning_effort,
                                     **res}) + "\n")
                if i % 100 == 0:
                    fh.flush()
                    rate = i / max(1e-6, time.time() - t0)
                    print(f"[judge] {i}/{len(todo)} {dict(counts)} ${spent:.2f} {rate:.1f}/s", flush=True)
                if spent >= max_usd and not stop.is_set():
                    stop.set()
                    print(f"[judge] COST CAP reached (${spent:.2f} >= ${max_usd:.2f}); stopping", flush=True)
    return spent, counts, stop.is_set()


def run(out_root: str, model: str, reasoning_effort: Optional[str], views: str, workers: int, max_usd: float,
        scenes: Optional[Sequence[str]] = None, dry_run: bool = False, max_rounds: int = 8) -> Dict[str, Any]:
    """Judge what ``views`` asks for, in rounds until nothing is left (``repair`` needs several; the
    others need one, plus one per retry of ERROR verdicts). ``max_usd`` caps the cumulative spend
    recorded in this model's cache, earlier runs included."""
    root = Path(out_root)
    shards = load_shards(out_root)
    if scenes:
        shards = {k: v for k, v in shards.items() if k in set(scenes)}
    repairs = load_repairs(out_root) if views == "repair" else {}
    cache_path = root / "_judge" / f"{model}.jsonl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    judge = None
    asked: set = set()
    capped = False
    for rnd in range(1, max_rounds + 1):
        cache = load_cache(cache_path)
        verdicts = {p: d["verdict"] for p, d in cache.items()}
        uniq = wanted_views(shards, views, verdicts, repairs)
        asked.update(uniq)
        spent = sum(float(d.get("usd") or 0.0) for d in cache.values())
        todo = [p for p in uniq if verdicts.get(p) in (None, "ERROR")]
        print(f"[judge] round {rnd}: {len(shards)} scenes, {len(uniq)} views ({views}); cached {len(uniq) - len(todo)}; "
              f"to judge {len(todo)}; spent so far ${spent:.2f}; cap ${max_usd:.2f}", flush=True)
        if dry_run or not todo:
            break
        if spent >= max_usd:
            print(f"[judge] COST CAP already reached (${spent:.2f} >= ${max_usd:.2f})", flush=True)
            capped = True
            break
        if judge is None:
            judge = Judge(model, reasoning_effort)
        spent, counts, capped = judge_paths(judge, root, todo, cache_path, workers, spent, max_usd)
        print(f"[judge] round {rnd} done: {dict(counts)} ${spent:.2f}", flush=True)
        if capped:
            break
    cache = load_cache(cache_path)
    final = collections.Counter(cache[p]["verdict"] for p in asked if p in cache)
    prov_path = root / "_judge" / f"{model}_provenance.json"
    prov = json.loads(prov_path.read_text()) if prov_path.exists() else {}
    prov.pop("views", None), prov.pop("views_total", None), prov.pop("verdicts", None)
    prov.update({"model": model, "reasoning_effort": reasoning_effort, "gateway": "OpenAI-compatible LLM gateway",
                 "prompt": GS_FILTER_PROMPT, "prices_per_mtok": PRICES.get(model),
                 "usd_proxy_total": round(sum(float(d.get("usd") or 0) for d in cache.values()), 4),
                 "verdicts_total": dict(collections.Counter(d["verdict"] for d in cache.values())),
                 "updated": time.strftime("%Y-%m-%d %H:%M:%S")})
    if not dry_run:
        prov.setdefault("runs", {})[views if not scenes else f"{views}:{len(shards)}_scenes"] = {
            "views_asked": len(asked), "verdicts": dict(final), "cap_hit": capped,
            "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
        prov_path.write_text(json.dumps(prov, indent=2))
    print(f"[judge] done ({views}): {dict(final)}; cache total ${prov['usd_proxy_total']:.2f}"
          + (" [COST CAP]" if capped else ""), flush=True)
    return prov


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--model", default="gpt-5.1")
    ap.add_argument("--reasoning_effort", default="none", help="'' to omit")
    ap.add_argument("--views", default="ivp", choices=["ivp", "distractors", "repair", "all"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max_usd", type=float, required=True, help="cap on the cumulative spend in the cache")
    ap.add_argument("--max_rounds", type=int, default=8)
    ap.add_argument("--scenes", default="")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args(argv)
    scenes = [s for s in a.scenes.split(",") if s] or None
    run(a.out_root, a.model, a.reasoning_effort or None, a.views, a.workers, a.max_usd, scenes, a.dry_run,
        a.max_rounds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
