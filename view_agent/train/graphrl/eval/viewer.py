"""Static HTML pages to eyeball demonstrations (builder output) and raw pool episodes.

    python -m view_agent.train.graphrl.eval.viewer --sft exps/sft/d0_scannet_half_pass8_graph_k1024 --n 40 --out exps/viewer/graph.html
    python -m view_agent.train.graphrl.eval.viewer --pool exps/pools/d0_scannet_half_pass8.jsonl --n 40 --out exps/viewer/d0_episodes.html
    python -m http.server 8765 --directory <repo root>      # then open http://localhost:8765/exps/viewer/graph.html

Images are referenced relative to the page, so serve the repo root. Stored absolute paths
from another machine are mapped through ``VIEWAGENT_PATH_REMAP``.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import random
from collections import defaultdict
from pathlib import Path

from view_agent.train.graphrl.sft_gen._common.pool import read_pool, remap_path, sections_of, set_path_remap

CSS = """
body{font-family:system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}
.demo{border:1px solid #ccc;border-radius:8px;padding:12px;margin:14px 0;background:#fff}
.meta{font-size:13px;color:#555;margin-bottom:8px}
.row{display:flex;gap:12px;align-items:flex-start;margin:8px 0;flex-wrap:wrap}
.img{width:256px;height:256px;object-fit:contain;border:1px solid #ddd;background:#eee}
.cap{font-size:12px;color:#666;text-align:center;width:256px}
.txt{flex:1;min-width:380px;font-size:14px;line-height:1.4}
.k{color:#7a3;font-weight:600}.goal{color:#36c;font-weight:600}.reas{color:#a52}.ans{font-family:monospace;background:#f3f3f3;padding:2px 6px;border-radius:4px}
.masked{color:#999}.tag{display:inline-block;font-size:11px;padding:1px 6px;border-radius:10px;background:#eee;margin-left:6px}
h2{font-size:16px;margin:6px 0}details summary{cursor:pointer;color:#555}
"""


def rel(p: str, page_dir: Path) -> str:
    return os.path.relpath(remap_path(p), page_dir)


def sections_html(prefix: str, masked: bool) -> str:
    s = sections_of(prefix)
    cls = "masked" if masked else ""
    out = []
    if s["perception"] or s["reasoning"]:
        out.append(f'<div><span class="k">perception</span> {html.escape(s["perception"])}</div>')
        out.append(f'<div class="{cls}"><span class="reas">reasoning</span>'
                   f'{"<span class=tag>masked in loss</span>" if masked else ""} {html.escape(s["reasoning"])}</div>')
    elif s["think"]:
        out.append(f'<div class="{cls}"><span class="reas">think</span> {html.escape(s["think"])}</div>')
    return "\n".join(out)


def page(title: str, blocks: list[str]) -> str:
    return f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{CSS}</style></head><body><h1>{html.escape(title)}</h1>{''.join(blocks)}</body></html>"


def render_sft(sft_dir: Path, n: int, out: Path, seed: int) -> None:
    rows = json.loads((sft_dir / "sft.json").read_text(encoding="utf-8"))
    by_demo = defaultdict(list)
    for r in rows:
        by_demo[r["meta"]["demo_id"]].append(r)
    ids = sorted(by_demo)
    rng = random.Random(seed)
    picked = rng.sample(ids, min(n, len(ids)))
    page_dir = out.parent
    blocks = []
    for did in picked:
        turns = sorted(by_demo[did], key=lambda r: r["meta"]["turn"])
        m = turns[0]["meta"]
        head = (f"<h2>{html.escape(did)}</h2><div class='meta'>prompt {m['jsonl_idx']} | T={m['T']} L={m['L']} s={m['s']} "
                f"d_greedy(s0,g)={m['d0']} band={m['band']} regret={m['regret']} sibling_goal={m['goal_from_sibling']} "
                f"source episode {m.get('source_episode','')}</div>")
        imgs = turns[0]["images"]
        head += (f"<div class='row'><div><img class='img' src='{rel(imgs[0], page_dir)}'><div class='cap'>TARGET (hindsight goal)</div></div>"
                 f"<div><img class='img' src='{rel(imgs[1], page_dir)}'><div class='cap'>TOP-DOWN</div></div></div>")
        body = []
        for r in turns:
            a = r["messages"][2]["content"]
            prefix = a[: a.rfind("<answer>")] if "<answer>" in a else a
            answer = a.split("<answer>")[-1].replace("</answer>", "").strip()
            masked = bool(r.get("mask_spans"))
            body.append(f"<div class='row'><div><img class='img' src='{rel(r['images'][-1], page_dir)}'>"
                        f"<div class='cap'>turn {r['meta']['turn']} current view</div></div>"
                        f"<div class='txt'>{sections_html(prefix, masked)}<div><span class='k'>answer</span> "
                        f"<span class='ans'>{html.escape(answer)}</span></div></div></div>")
        blocks.append(f"<div class='demo'>{head}{''.join(body)}</div>")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page(f"{sft_dir.name}: {len(picked)} of {len(ids)} demos", blocks), encoding="utf-8")


def render_pool(pool: Path, n: int, out: Path, seed: int, only_success: bool = False) -> None:
    eps = list(read_pool(pool))
    if only_success:
        eps = [e for e in eps if e.success]
    rng = random.Random(seed)
    picked = rng.sample(eps, min(n, len(eps)))
    page_dir = out.parent
    blocks = []
    for e in picked:
        head = (f"<h2>{html.escape(e.episode_id)}</h2><div class='meta'>prompt {e.jsonl_idx} {e.scene_id} | success={e.success} "
                f"submitted={e.submitted} finish={e.finish_reason} pos_err={e.pos_err_m} ang_err={e.ang_err_deg} "
                f"gt plan {''.join(e.gt_action_seq)} ({len(e.gt_action_seq)} steps)</div>")
        if e.turns:
            head += (f"<div class='row'><div><img class='img' src='{rel(e.turns[0].image_target, page_dir)}'><div class='cap'>TARGET (original)</div></div>"
                     f"<div><img class='img' src='{rel(e.turns[0].image_topdown, page_dir)}'><div class='cap'>TOP-DOWN</div></div></div>")
        body = []
        for t in e.turns:
            status = "ok" if t.ok else "ERROR turn"
            body.append(f"<div class='row'><div><img class='img' src='{rel(t.image_current, page_dir)}'>"
                        f"<div class='cap'>turn {t.turn} current view<span class='tag'>{status}</span></div></div>"
                        f"<div class='txt'>{sections_html(t.think, False)}<div><span class='k'>answer</span> "
                        f"<span class='ans'>{html.escape(t.answer or '(none)')}</span> reward {t.reward}</div></div></div>")
        blocks.append(f"<div class='demo'>{head}{''.join(body)}</div>")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page(f"{pool.name}: {len(picked)} episodes{' (successes)' if only_success else ''}", blocks), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", default=None)
    ap.add_argument("--pool", default=None)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--path-remap", default="", help="<from>=<to>[;...] for pools built on another machine")
    ap.add_argument("--only-success", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    set_path_remap(args.path_remap)
    if args.sft:
        render_sft(Path(args.sft), args.n, Path(args.out), args.seed)
    elif args.pool:
        render_pool(Path(args.pool), args.n, Path(args.out), args.seed, args.only_success)
    else:
        raise SystemExit("give --sft or --pool")
    print(args.out)


if __name__ == "__main__":
    main()
