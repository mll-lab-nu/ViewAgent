"""Qualitative casebook: IVP failure taxonomy and a trajectory viewer page.

    python -m view_agent.eval.casebook --out exps/analysis/26-09-15

Offline, from the same rollouts as ``analysis.py``. Writes ``taxonomy.json`` / ``taxonomy.md``
and a self-contained ``casebook.html`` (images embedded as small JPEG data URIs).

Failure taxonomy (IVP, B=10, failed episodes only; categories are exclusive, in this order):

- ``no_submit``: the turn limit ran out before a submit.
- ``visited_then_wrong``: a camera the agent occupied was within the success threshold of the
  target, yet the submitted pose was not (split by whether it was still standing there).
- ``early_submit``: submitted within the first two turns without a visit.
- ``moved_away``: never got closer to the target (in unified view distance) than it started.
- ``closer_not_reached``: got closer but never within the threshold.

``looping`` (the same camera occupied three or more times) is reported alongside, not as a
category. Case selection is deterministic so the page is reproducible.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from view_agent.envs._common.geometry import c2w_se3_to_extrinsic
from view_agent.eval import analysis as A

VIEW_MODELS = ["gpt-6", "gemini-3.8-flash", "gpt-5.6-sol", "muse-spark-1.3", "glm-5.3-flash"]
THUMB = 176
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S)
THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)


# ----------------------------------------------------------------------------- per-episode detail
def _pose_dist(p: List[float], target: np.ndarray, step: float) -> Tuple[float, float, float]:
    c2w = c2w_se3_to_extrinsic(np.asarray(p, dtype=np.float64), degrees=True)
    pos = float(np.linalg.norm(c2w[:3, 3] - target[:3, 3]))
    rot = A._rot_deg(c2w, target)
    return pos, rot, math.hypot(pos / step, rot / A.ROT_STEP_DEG)


def episode_detail(run: Path, corpus: str, ep: Dict[str, Any], row: Dict[str, Any]) -> Dict[str, Any]:
    target = A.target_in_pose_frame(row, corpus)
    step = float((row.get("meta") or {}).get("step_translation_m", 0.5))
    thr_p, thr_r = ep["pos_thr"], ep["ang_thr"]
    dists = [_pose_dist(p, target, step) for p in ep["poses"]]
    inside = [p < thr_p - 1e-6 and r < thr_r - 1e-6 for p, r, _ in dists]   # strict, same rule as the env
    keys = [tuple(round(v, 2) for v in p) for p in ep["poses"]]
    return {"dists": dists, "inside": inside, "visited": any(inside),
            "min_d": min(d for _, _, d in dists), "d0": dists[0][2] if dists else None,
            "loops": max(Counter(keys).values()) >= 3 if keys else False,
            "at_target_when_submitting": bool(inside[-1]) if inside else False}


def classify(ep: Dict[str, Any], det: Dict[str, Any]) -> Optional[str]:
    if ep["success"]:
        return None
    if not ep["submitted"]:
        return "no_submit"
    if det["visited"]:
        return "visited_then_wrong"
    if ep["turns"] <= 2:
        return "early_submit"
    if det["min_d"] >= det["d0"] - 1e-6:
        return "moved_away"
    return "closer_not_reached"


CATS = ["no_submit", "visited_then_wrong", "early_submit", "moved_away", "closer_not_reached"]
CAT_LABEL = {"no_submit": "Ran out of turns", "visited_then_wrong": "Saw target, submitted wrong pose",
             "early_submit": "Submitted within 2 turns", "moved_away": "Never got closer",
             "closer_not_reached": "Got closer, never reached"}


def taxonomy(root: Path, corpora: Sequence[str] = tuple(A.CORPORA)) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name in A.API_MODELS + ["Qwen3-VL-8B", "Qwen2.5-VL-7B", "InternVL3.5-8B"]:
        for corpus in corpora:
            run = A.run_dir_for(root, name, corpus)
            rows, by_sample = A.load_rows(root, corpus)
            eps = A.load_episodes(run, corpus, "ivp")
            if not eps:
                continue
            cnt: Counter = Counter()
            loops = 0
            still_there = 0
            pos_wrong = rot_wrong = 0
            for ep in eps:
                row = by_sample[rows["ivp"][ep["idx"]]["sample_id"]]
                det = episode_detail(run, corpus, ep, row)
                cat = classify(ep, det)
                if cat is None:
                    continue
                cnt[cat] += 1
                loops += det["loops"]
                if cat == "visited_then_wrong":
                    still_there += det["at_target_when_submitting"]
                    if ep["pos_err"] is not None:
                        pos_wrong += ep["pos_err"] > ep["pos_thr"] + 1e-6
                        rot_wrong += ep["ang_err"] > ep["ang_thr"] + 1e-6
            n_fail = sum(cnt.values())
            out[f"{name}|{corpus}"] = {"n": len(eps), "n_fail": n_fail, "counts": dict(cnt), "looping": loops,
                                       "visited_then_wrong_still_at_target": still_there,
                                       "visited_then_wrong_pos_wrong": pos_wrong, "visited_then_wrong_rot_wrong": rot_wrong}
    return out


def taxonomy_md(tax: Dict[str, Any]) -> str:
    lines = ["| Model | Corpus | Failures | " + " | ".join(CAT_LABEL[c] for c in CATS) + " | Looping |",
             "|---|---|---|" + "---|" * (len(CATS) + 1)]
    for key, t in tax.items():
        name, corpus = key.split("|")
        n = t["n_fail"] or 1
        cells = [f"{100 * t['counts'].get(c, 0) / n:.0f}%" for c in CATS]
        lines.append(f"| {name} | {A.CORPORA[corpus]['label']} | {t['n_fail']} | " + " | ".join(cells)
                     + f" | {100 * t['looping'] / n:.0f}% |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- images
class Images:
    """Downscaled JPEG data URIs, deduplicated by source path."""

    def __init__(self) -> None:
        self.ids: Dict[str, str] = {}
        self.data: Dict[str, str] = {}

    def add(self, path: Path, size: int = THUMB) -> str:
        key = str(path.resolve())
        if key not in self.ids:
            im = Image.open(path).convert("RGB")
            im.thumbnail((size, size))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=72, optimize=True)
            iid = f"i{len(self.ids)}"
            self.ids[key] = iid
            self.data[iid] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        return self.ids[key]


def _visible(text: str, limit: int = 420) -> Tuple[str, str]:
    think = " ".join(t.strip() for t in THINK_RE.findall(text or "")).strip()
    ans = ANSWER_RE.findall(text or "")
    answer = ans[-1].strip() if ans else "(no <answer>)"
    if len(think) > limit:
        think = think[:limit].rsplit(" ", 1)[0] + " …"
    return think, answer


def trajectory(root: Path, name: str, corpus: str, ep: Dict[str, Any], row: Dict[str, Any], imgs: Images) -> Dict[str, Any]:
    run = A.run_dir_for(root, name, corpus)
    rdir = run / corpus / f"tag_{corpus}_ivp" / ep["rollout"]
    sft = json.loads((rdir / "sft.json").read_text())
    texts = json.loads((rdir / "assistant_texts.json").read_text())
    det = episode_detail(run, corpus, ep, row)
    views = sft[-1]["images"][2:] if sft else []          # [target, top-down, turn views..., current]
    turns = []
    for k in range(max(len(sft), len(texts))):
        # assistant_texts has one entry per model call; an sft sample can lack the reply
        # (e.g. an empty or errored call), so it is the source of the text.
        think, answer = _visible(texts[k] if k < len(texts) else "")
        view = rdir / views[k] if k < len(views) else None
        p, r, d = det["dists"][k] if k < len(det["dists"]) else (None, None, None)
        turns.append({"img": imgs.add(view) if view and view.exists() else None, "answer": answer, "think": think,
                      "pos": p, "rot": r, "d": d, "inside": det["inside"][k] if k < len(det["inside"]) else False})
    return {"model": name, "success": ep["success"], "turns": turns, "submitted": ep["submitted"],
            "pos_err": ep["pos_err"], "ang_err": ep["ang_err"], "category": classify(ep, det) or
            ("inferred" if not det["visited"] else "visited"), "loops": det["loops"]}


# ----------------------------------------------------------------------------- case selection
def pick_ivp_cases(root: Path, corpus: str) -> List[Tuple[str, int]]:
    rows, by_sample = A.load_rows(root, corpus)
    eps = {m: {e["idx"]: e for e in A.load_episodes(A.run_dir_for(root, m, corpus), corpus, "ivp")} for m in VIEW_MODELS}
    common = sorted(set.intersection(*(set(v) for v in eps.values())))
    info = {}
    for i in common:
        row = by_sample[rows["ivp"][i]["sample_id"]]
        d = A.pair_geometry(row, corpus)["unified_dist"]
        info[i] = {"d": d, **{m: (eps[m][i], episode_detail(A.run_dir_for(root, m, corpus), corpus, eps[m][i], row))
                               for m in VIEW_MODELS}}
    g = "gemini-3.8-flash"
    picks: List[Tuple[str, int]] = []

    def first(label: str, cond, key) -> None:
        cands = [i for i in common if cond(info[i]) and all(i != p for _, p in picks)]
        if cands:
            picks.append((label, max(cands, key=key)))

    first("Solved by walking to the target", lambda x: x[g][0]["success"] and x[g][1]["visited"]
          and x["gpt-5.6-sol"][0]["success"] and x["d"] >= 3, lambda i: info[i]["d"])
    first("Solved without visiting the target", lambda x: x[g][0]["success"] and not x[g][1]["visited"],
          lambda i: info[i]["d"])
    first("Saw the target, submitted the wrong pose", lambda x: not x[g][0]["success"] and x[g][1]["visited"],
          lambda i: info[i]["d"])
    first("Every model failed", lambda x: all(not x[m][0]["success"] for m in VIEW_MODELS) and x["d"] >= 4,
          lambda i: -abs(info[i]["d"] - 5))
    return picks


def pick_mcq_case(root: Path, corpus: str, task: str) -> Optional[int]:
    rows, _ = A.load_rows(root, corpus)
    res = {m: {e["idx"]: e for e in A.load_episodes(A.run_dir_for(root, m, corpus), corpus, task)} for m in VIEW_MODELS}
    cands = [i for i in range(len(rows[task])) if all(i in res[m] for m in VIEW_MODELS)
             and res["gemini-3.8-flash"][i]["success"] and not res["gpt-5.6-sol"][i]["success"]]
    return cands[len(cands) // 2] if cands else None


def mcq_case(root: Path, corpus: str, task: str, idx: int, imgs: Images) -> Dict[str, Any]:
    rows, by_sample = A.load_rows(root, corpus)
    row = rows[task][idx]
    data_dir = root / "data" / A.CORPORA[corpus]["data"]
    paths = [data_dir / p for p in row["image_path"]]
    answers = {}
    for m in VIEW_MODELS:
        ep = next(e for e in A.load_episodes(A.run_dir_for(root, m, corpus), corpus, task) if e["idx"] == idx)
        texts = json.loads((A.run_dir_for(root, m, corpus) / corpus / f"tag_{corpus}_{task}" / ep["rollout"]
                            / "assistant_texts.json").read_text())
        think, answer = _visible(texts[-1] if texts else "")
        answers[m] = {"answer": answer, "think": think, "success": ep["success"]}
    meta = row.get("meta") or {}
    geo = A.pair_geometry(by_sample[row["sample_id"]], corpus)
    return {"corpus": corpus, "task": task, "sample_id": row["sample_id"], "gt": row["gt_answer"],
            "images": [imgs.add(p, 240 if k >= 2 else THUMB) for k, p in enumerate(paths)],
            "gt_actions": meta.get("gt_action_seq_names"), "options": meta.get("option_action_seq_names"),
            "d": geo["unified_dist"], "answers": answers}


# ----------------------------------------------------------------------------- page
def build(root: Path, corpora: Sequence[str]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    imgs = Images()
    tax = taxonomy(root, corpora)
    cases = []
    for corpus in corpora:
        rows, by_sample = A.load_rows(root, corpus)
        for label, idx in pick_ivp_cases(root, corpus):
            row = by_sample[rows["ivp"][idx]["sample_id"]]
            data_dir = root / "data" / A.CORPORA[corpus]["data"]
            geo = A.pair_geometry(row, corpus)
            trajs = []
            for m in VIEW_MODELS:
                ep = next(e for e in A.load_episodes(A.run_dir_for(root, m, corpus), corpus, "ivp") if e["idx"] == idx)
                trajs.append(trajectory(root, m, corpus, ep, row, imgs))
            cases.append({"corpus": corpus, "label": label, "sample_id": row["sample_id"],
                          "target": imgs.add(data_dir / row["image_detail"]["target_view"]["path"], 240),
                          "topdown": imgs.add(data_dir / row["image_detail"]["top_down_view"]["path"], 240),
                          "d": geo["unified_dist"], "pos_steps": geo["pos_dist"], "rot": geo["rot_dist"],
                          "step": float((row.get("meta") or {}).get("step_translation_m", 0.5)),
                          "gt_actions": (row.get("meta") or {}).get("gt_action_seq_names"), "trajectories": trajs})
    mcq = []
    for corpus in corpora:
        for task in ("p2v", "v2p"):
            idx = pick_mcq_case(root, corpus, task)
            if idx is not None:
                mcq.append(mcq_case(root, corpus, task, idx, imgs))
    data = {"models": VIEW_MODELS, "corpora": {c: A.CORPORA[c]["label"] for c in corpora},
            "cat_label": CAT_LABEL, "cats": CATS, "taxonomy": tax, "cases": cases, "mcq": mcq, "images": imgs.data}
    return data, tax


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("exps/analysis/latest"))
    ap.add_argument("--corpora", nargs="*", default=["scannet"], help="corpora to build cases for")
    args = ap.parse_args()
    root = args.root.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    data, tax = build(root, [c for c in A.CORPORA if c in set(args.corpora)])
    (args.out / "taxonomy.json").write_text(json.dumps(tax, indent=1))
    (args.out / "taxonomy.md").write_text("# IVP failure taxonomy (B=10, share of failed episodes)\n\n" + taxonomy_md(tax) + "\n")
    template = (Path(__file__).parent / "casebook_template.html").read_text()
    page = template.replace("/*__CASEBOOK_DATA__*/null", json.dumps(data, separators=(",", ":")))
    (args.out / "casebook.html").write_text(page)
    print(f"wrote {args.out}/casebook.html ({len(page) / 1e6:.1f} MB, {len(data['images'])} images, "
          f"{len(data['cases'])} IVP cases, {len(data['mcq'])} MCQ cases)")


if __name__ == "__main__":
    main()
