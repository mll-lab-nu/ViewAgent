"""Table 7 (downstream GRPO from Base vs Ours) from the eval dumps of eval.sh and the runs of run.sh.

    python3 examples/downstream_grpo/make_table7.py [--evals exps/eval/table7] [--runs exps/vgd] [--out exps/table7]

Evals (eval.sh) under <evals>/<kind>/<label>/ (kind p2v_v2p / mindcube):
    pre_<start>                     before training (start base / ours)
    post_<start>_best / _last       after training: the best held-out validation step / the last checkpoint
Runs (run.sh) under <runs>/ds_<kind>_<start>/final_rl: keeper_state.json (the best step), the checkpoint tracker (the
last step), EARLY_STOP.json (the plateau stop), validation/<step>.jsonl (the curve).
Accuracy in %, 95% Wilson interval; paired exact McNemar tests on the same items: post vs pre for each start and Ours
vs Base at each checkpoint. Writes table7.md and table7.json.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import val_curve  # noqa: E402

EVAL = Path("exps/eval/table7")      # --evals
RUNS = Path("exps/vgd")               # --runs
PAPER = {("base", "p2v"): (32.1, 45.1), ("base", "v2p"): (29.2, 44.8), ("base", "mindcube"): (33.0, 56.3),
         ("ours", "p2v"): (25.7, 57.3), ("ours", "v2p"): (31.6, 52.8), ("ours", "mindcube"): (33.1, 66.2)}
TASK_TAG = {"p2v": ("p2v_v2p", "tag_scannet_dev_p2v"), "v2p": ("p2v_v2p", "tag_scannet_dev_v2p"),
            "mindcube": ("mindcube", "tag_mindcube_test"), "ivp": ("p2v_v2p", "tag_scannet_dev_ivp")}
RUN = {(k, s): f"ds_{k}_{s}" for k in ("p2v_v2p", "mindcube") for s in ("base", "ours")}   # run.sh's run names
TASKS = ("p2v", "v2p", "mindcube")
WHICH = {"pre": "pre_{s}", "best": "post_{s}_best", "last": "post_{s}_last"}
NAME = {"p2v": "P2V", "v2p": "V2P", "mindcube": "MindCube", "ivp": "IVP dev100"}


def wilson(k, n, z=1.96):
    if not n:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def dump_root(kind, tag):
    """The dump directory of one eval (eval_data_parallel.sh's rollouts/)."""
    return EVAL / kind / tag / "rollouts"


def tails(kind, tag, task_tag):
    """Reply lengths and the share with more than 20 characters after the first </action> (the scorer ignores them)."""
    d = dump_root(kind, tag) / task_tag
    lens, tail = [], 0
    for e in sorted(os.listdir(d)) if d.is_dir() else []:
        p = d / e / "assistant_texts.json"
        if p.is_file():
            t = json.loads(p.read_text())
            t = t[0] if isinstance(t, list) and t else t
            t = t if isinstance(t, str) else json.dumps(t)
            lens.append(len(t))
            i = t.lower().find("</action>")
            tail += i >= 0 and len(t[i + 9:].strip()) > 20
    if not lens:
        return None
    lens.sort()
    return {"tail_share": 100 * tail / len(lens), "median_chars": lens[len(lens) // 2], "p90_chars": lens[int(0.9 * len(lens))]}


def per_item(kind, tag, task_tag):
    """{seed: success} of one eval (the first rollout of a seed, as the harness's tables)."""
    d = dump_root(kind, tag) / task_tag
    out = {}
    if not d.is_dir():
        return out
    for e in sorted(os.listdir(d)):
        q = d / e / "metrics.json"
        if q.is_file():
            m = json.loads(q.read_text())
            out.setdefault(int(m.get("seed")), bool(m.get("success")))
    return out


def mcnemar(a, b):
    """Exact two-sided McNemar p over the items both evals have: (p, a-only correct, b-only correct, n common)."""
    common = sorted(set(a) & set(b))
    n10 = sum(a[s] and not b[s] for s in common)
    n01 = sum(b[s] and not a[s] for s in common)
    n = n10 + n01
    if n == 0:
        return 1.0, n10, n01, len(common)
    k = min(n10, n01)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p), n10, n01, len(common)


def _json(p):
    return json.loads(p.read_text()) if p.is_file() else None


def cell(kind, tag, task):
    task_tag = TASK_TAG[task][1]
    items = per_item(kind, tag, task_tag)
    if not items:
        return None
    k, n = sum(items.values()), len(items)
    c = {"dir": f"{kind}/{tag}", "acc": 100 * k / n, "k": k, "n": n, "ci": wilson(k, n), "items": items}
    fs = (_json(EVAL / kind / tag / "format_split.json") or {}).get(task_tag) or {}
    if fs:
        c["letter_share"], c["letter_acc"], c["mean_chars"] = fs.get("letter_share"), fs.get("letter_acc"), fs.get("mean_chars")
        c["rules"] = fs.get("rules")
    c["tails"] = tails(kind, tag, task_tag)
    pt = _json(EVAL / kind / tag / "paper_table.json") or []
    row = next((r for r in pt if r.get("task") == task_tag[len("tag_"):]), None)
    if row:
        c["table"] = row
    return c


def run_info(kind, start):
    st = RUNS / RUN[(kind, start)] / "final_rl"
    info = {"run": RUN[(kind, start)]}
    keeper = _json(st / "keeper_state.json") or {}
    if keeper.get("best"):
        info["best_step"], info["best_val"] = keeper["best"].get("step"), keeper["best"].get("success")
    tr = st / "verl_checkpoints" / "latest_checkpointed_iteration.txt"
    if tr.is_file():
        info["last_step"] = int(tr.read_text().strip())
    info["early_stop"] = _json(st / "EARLY_STOP.json")
    info["done"] = (st / "DONE.json").is_file()
    curve = {}
    vdir = st / "validation"
    if vdir.is_dir():
        for f in sorted(vdir.glob("*.jsonl"), key=lambda p: int(p.stem) if p.stem.isdigit() else -1):
            if f.stem.isdigit():
                sc = val_curve.score(str(f))
                if sc:
                    curve[int(f.stem)] = {k: round(v["acc"], 1) for k, v in sc.items() if isinstance(v, dict)}
    info["curve"] = curve
    return info


def fmt(c, ci=False):
    if c is None:
        return "-"
    s = f"{c['acc']:.1f}"
    return s + (f" [{c['ci'][0]:.1f}, {c['ci'][1]:.1f}]" if ci else "")


def last_label(ri):
    if ri.get("last_step") is None:
        return "?"
    return f"stop step {ri['last_step']}" if ri.get("early_stop") else f"step {ri['last_step']}"


def main():
    global EVAL, RUNS
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", default=str(EVAL), help="eval.sh output root (<kind>/<label>/)")
    ap.add_argument("--runs", default=str(RUNS), help="run.sh experiment root (ds_<kind>_<start>/)")
    ap.add_argument("--out", default="exps/table7")
    a = ap.parse_args()
    EVAL, RUNS = Path(a.evals), Path(a.runs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res, runs = {}, {}
    for start in ("base", "ours"):
        for kind in ("p2v_v2p", "mindcube"):
            runs[(kind, start)] = run_info(kind, start)
        for task in TASKS + ("ivp",):
            kind = TASK_TAG[task][0]
            r = res[(start, task)] = {w: cell(kind, t.format(s=start), task) for w, t in WHICH.items()}
            ri = runs[(kind, start)]
            # the queue skips an eval whose weights another eval already has: last = best (same step), best = step 0
            if r["last"] is None and r["best"] is not None and ri.get("done") and ri.get("last_step") == ri.get("best_step"):
                r["last"] = dict(r["best"], same_as="best")
            if r["best"] is None and r["pre"] is not None and ri.get("done") and ri.get("best_step") == 0:
                r["best"] = dict(r["pre"], same_as="pre")
    L = ["# Table 7: downstream GRPO from Base vs Ours", "",
         "Accuracy (%). P2V / V2P: ScanNet dev split (378 each); MindCube: MindCube-Tiny (1,050). Pre = before training; "
         "Post = the checkpoint of the best validation step (held-out slice of the TRAIN split), in brackets the last "
         "checkpoint (step 401, or the plateau stop step). Paper = Table 7.", "",
         "| Init | " + " | ".join(f"{NAME[t]} pre → post [last]" for t in TASKS) + " |", "|---|---|---|---|"]
    for start in ("base", "ours"):
        cells = []
        for t in TASKS:
            r = res[(start, t)]
            cells.append(f"{fmt(r['pre'])} → {fmt(r['best'])} [{fmt(r['last'])}]")
        L.append(f"| {start.capitalize()} (ours) | " + " | ".join(cells) + " |")
        L.append(f"| {start.capitalize()} (paper) | " + " | ".join(f"{PAPER[(start, t)][0]} → {PAPER[(start, t)][1]}"
                                                                  for t in TASKS) + " |")
    L += ["", "## Cells with 95% Wilson intervals and the checkpoints", "",
          "| Init | Task | Pre | Post (best val) | Last | best step (held-out val) | last checkpoint |",
          "|---|---|---|---|---|---|---|"]
    for start in ("base", "ours"):
        for t in TASKS:
            r, ri = res[(start, t)], runs[(TASK_TAG[t][0], start)]
            bv = ri.get("best_val")
            L.append(f"| {start} | {NAME[t]} | {fmt(r['pre'], 1)} | {fmt(r['best'], 1)} | {fmt(r['last'], 1)} | "
                     f"{ri.get('best_step', '?')} ({'-' if bv is None else f'{100 * bv:.1f}'}) | {last_label(ri)} |")
    L += ["", "## Paired exact McNemar tests (same items)", "",
          "| Comparison | Task | A | B | B − A | p | A-only / B-only correct | n |", "|---|---|---|---|---|---|---|---|"]
    tests = {}

    def add(label, task, ca, cb, key):
        if ca and cb:
            p, n10, n01, n = mcnemar(ca["items"], cb["items"])
            tests[key] = {"p": p, "a_only": n10, "b_only": n01, "n": n, "a": ca["acc"], "b": cb["acc"]}
            L.append(f"| {label} | {NAME[task]} | {ca['acc']:.1f} | {cb['acc']:.1f} | {cb['acc'] - ca['acc']:+.1f} | "
                     f"{p:.3g} | {n10} / {n01} | {n} |")
    for start in ("base", "ours"):
        for t in TASKS + ("ivp",):
            for w in ("best", "last"):
                add(f"{start}: pre → {w}", t, res[(start, t)]["pre"], res[(start, t)][w], f"{start}_{t}_pre_vs_{w}")
    for t in TASKS:
        for w in ("pre", "best", "last"):
            add(f"{w}: Base → Ours", t, res[("base", t)][w], res[("ours", t)][w], f"{t}_{w}_base_vs_ours")
    L += ["", "## Reply format: both answer rules (format_split.py re-scores every reply with the production parsers)", "",
          "strict = the paper's answer(x) rule (P2V / V2P are scored with it); lenient = the MindCube rule (answer(x), a "
          "bare letter, or the letter with its option text; MindCube is scored with it).", "",
          "| Init | Task | checkpoint | strict: format % / acc | lenient: format % / acc | reply forms | median / p90 chars | text after the first action % |",
          "|---|---|---|---|---|---|---|---|"]
    for start in ("base", "ours"):
        for t in TASKS:
            for w in ("pre", "best", "last"):
                c = res[(start, t)][w]
                u = (c or {}).get("rules")
                if u:
                    L.append(f"| {start} | {NAME[t]} | {w} | {u['strict']['format_share']:.1f} / {u['strict']['acc']:.1f} | "
                             f"{u['lenient']['format_share']:.1f} / {u['lenient']['acc']:.1f} | "
                             f"{', '.join(f'{k} {v}' for k, v in sorted(u['forms'].items(), key=lambda kv: -kv[1]))} | "
                             f"{(c.get('tails') or {}).get('median_chars', '-')} / {(c.get('tails') or {}).get('p90_chars', '-')} | "
                             f"{(c.get('tails') or {}).get('tail_share', 0):.1f} |")
    L += ["", "## MindCube by setting (accuracy %)", "", "| Init | checkpoint | Among | Around | Rotation | All |",
          "|---|---|---|---|---|---|"]
    for start in ("base", "ours"):
        for w in ("pre", "best", "last"):
            c = res[(start, "mindcube")][w]
            m = ((c or {}).get("table") or {}).get("default")
            if m:
                f = lambda x: "-" if x is None else f"{100 * x:.1f}"
                L.append(f"| {start} | {w} | {f(m.get('among'))} | {f(m.get('around'))} | {f(m.get('rotation'))} | {f(m.get('all'))} |")
    L += ["", "## IVP dev100 around P2V / V2P training (not a Table 7 column: does the downstream run keep IVP?)", "",
          "| Init | checkpoint | IVP success | IVP No-Submit |", "|---|---|---|---|"]
    for start in ("base", "ours"):
        for w in ("pre", "best", "last"):
            c = res[(start, "ivp")][w]
            tb = (c or {}).get("table") or {}
            if c:
                ns = (tb.get("no_submit") or {}).get("all")
                L.append(f"| {start} | {w} | {c['acc']:.1f} | {'-' if ns is None else f'{100 * ns:.1f}'} |")
    L += ["", "## Held-out validation curves (accuracy % on the held-out slice of the train split)", ""]
    for (kind, start), ri in runs.items():
        cv = ri["curve"]
        pts = ", ".join(f"{s}: {v['all']:.1f}" + (f" ({v['p2v']:.1f}/{v['v2p']:.1f})" if "p2v" in v else "")
                        for s, v in sorted(cv.items()))
        L.append(f"- {ri['run']}: best step {ri.get('best_step', '?')}, last checkpoint {last_label(ri)}, "
                 f"done {ri['done']}; {pts or 'no validation yet'}")
    (out / "table7.md").write_text("\n".join(L) + "\n")
    js = {f"{s}_{t}": {w: ({k: v for k, v in c.items() if k != "items"} if c else None) for w, c in r.items()}
          for (s, t), r in res.items()}
    js["runs"] = {f"{k}_{s}": v for (k, s), v in runs.items()}
    js["mcnemar"] = tests
    (out / "table7.json").write_text(json.dumps(js, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
