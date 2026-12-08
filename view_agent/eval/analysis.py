"""Offline analysis of evaluation rollouts, following the paper's diagnostic studies.

    python -m view_agent.eval.analysis --out exps/analysis/26-09-15

No model calls: everything is computed from ``exps/eval/<tag>/<corpus>/tag_<corpus>_<task>/*/
metrics.json`` (per-turn camera poses, success, turns) and the test jsonl rows (initial and
target cameras). Produces ``analysis.json``, ``tables.md`` and figures:

- **Short / Long by view distance** (paper Sec. 2.3): d = sqrt((pos/step)^2 + (rot/30deg)^2),
  Short is d < 3. The eval summaries split by GT action length instead.
- **Success vs. rotation and position distance** (Fig. 2).
- **Visited vs. inferred** (Table 4): for each successful IVP episode, whether any camera the
  agent occupied (the initial one included) was already within the success threshold of the
  target before it submitted.
- **No-Submit** (Table 10): success as soon as a visited camera is within the threshold.
- **Turn usage** (Fig. 13): episodes and success rate by turns used.
- **Sample-level factors** (Fig. 10, geometric and directional groups): Spearman rho between
  per-episode success and each factor.

The Short / Long table covers every corpus; the diagnostics and figures cover ``--corpora``
(ScanNet by default -- the corpus the paper's studies use and the one whose scenes, meshes and
3DGS reconstructions we can measure against).

Poses in rollouts are in the model-facing frame (``ToolEnv.WORLD_TO_POSE_FRAME``: Z-up for
every corpus), so target cameras from the Y-up corpora are mapped into it before comparing.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from view_agent.envs._common.geometry import Y_UP_TO_Z_UP, c2w_se3_to_extrinsic

CORPORA = {
    "scannet": {"data": "viewagent15k_scannet", "label": "ScanNet", "up": 2, "y_up": False},
    "ai2thor": {"data": "viewagent15k_ai2thor", "label": "AI2-THOR", "up": 1, "y_up": True},
    "habitat_gs": {"data": "viewagent15k_habitat_gs", "label": "Habitat-GS", "up": 1, "y_up": True},
}
TASKS = ("p2v", "v2p", "ivp")
TASK_FILES = {"p2v": "path_to_view", "v2p": "view_to_path", "ivp": "interactive_view_planning"}
TASK_LABEL = {"p2v": "P2V", "v2p": "V2P", "ivp": "IVP"}
SHORT_D = 3.0
ROT_STEP_DEG = 30.0

#: Display name -> the run tags under exps/eval that make up that model's rollouts. The
#: open-weight models were run on a rented box in two passes (AI2-THOR + Habitat-GS first,
#: ScanNet after), so they carry two tags; the first tag that supplies a corpus wins.
MODELS: Dict[str, List[str]] = {
    "gpt-6": ["azure_gpt-6-astra"],
    "gemini-3.8-flash": ["google_gemini-3.8-flash"],
    "gpt-5.6-sol": ["openai_gpt-5.6-sol"],
    "muse-spark-1.3": ["meta_muse-spark-1.3-contributor"],
    "qwen3.8-max": ["qwen_qwen3.8-max-0902"],
    "glm-5.3-flash": ["z-ai_glm-5.3-flash"],
    "Qwen3-VL-8B": ["qwen3-vl-8b-instruct_v2data_box", "qwen3-vl-8b-instruct_scannet_box"],
    "Qwen2.5-VL-7B": ["qwen2.5-vl-7b-instruct_v2data_box", "qwen2.5-vl-7b-instruct_scannet_box"],
    "InternVL3.5-8B": ["internvl3.5-8b-instruct_v2data_box", "internvl3.5-8b-instruct_scannet_box"],
}
API_MODELS = ["gpt-6", "gemini-3.8-flash", "gpt-5.6-sol", "muse-spark-1.3", "qwen3.8-max", "glm-5.3-flash"]
TURN_BUDGET_TAGS = {f"{m}@B{b}": f"{MODELS[m][0]}_B{b}" for m in ("gemini-3.8-flash", "muse-spark-1.3", "glm-5.3-flash")
                    for b in (20, 30)}

ROT_BINS = [(0, 30), (30, 60), (60, 90), (90, 181)]
POS_BINS = [(0, 1), (1, 2), (2, 4), (4, 1e9)]      # in translation steps (0.5 m steps: 0-0.5-1-2 m)
FACTORS = ["pos_dist", "rot_dist", "unified_dist", "horiz_dist", "height_diff",
           "forward_alignment", "target_bearing", "target_elevation", "orientation_agreement"]


# ----------------------------------------------------------------------------- geometry
def _rot_deg(a: np.ndarray, b: np.ndarray) -> float:
    c = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def pair_geometry(row: Dict[str, Any], corpus: str) -> Dict[str, float]:
    """View-pair factors of one test row, in the corpus's world frame (paper App. B.3)."""
    up = CORPORA[corpus]["up"]
    horiz = [i for i in range(3) if i != up]
    a = np.asarray(row["image_detail"]["init_view"]["c2w_extrinsics"], dtype=np.float64)
    b = np.asarray(row["image_detail"]["target_view"]["c2w_extrinsics"], dtype=np.float64)
    step = float((row.get("meta") or {}).get("step_translation_m", 0.5))
    disp = b[:3, 3] - a[:3, 3]
    pos = float(np.linalg.norm(disp))
    rot = _rot_deg(a, b)
    f_a, f_b = a[:3, 2], b[:3, 2]                     # OpenCV camera +Z is the view direction
    unit = disp / pos if pos > 1e-9 else np.zeros(3)
    fa = float(np.dot(f_a, unit)) if pos > 1e-9 else 0.0
    return {
        "pos_dist": pos / step,
        "rot_dist": rot,
        "unified_dist": math.hypot(pos / step, rot / ROT_STEP_DEG),
        "horiz_dist": float(np.linalg.norm(disp[horiz])) / step,
        "height_diff": abs(float(disp[up])) / step,
        "forward_alignment": fa,
        "target_bearing": float(np.degrees(np.arccos(np.clip(fa, -1, 1)))),
        "target_elevation": float(np.degrees(math.atan2(disp[up], float(np.linalg.norm(disp[horiz]))))),
        "orientation_agreement": float(np.dot(f_a, f_b)),
    }


def target_in_pose_frame(row: Dict[str, Any], corpus: str) -> np.ndarray:
    c2w = np.asarray(row["image_detail"]["target_view"]["c2w_extrinsics"], dtype=np.float64)
    return Y_UP_TO_Z_UP @ c2w if CORPORA[corpus]["y_up"] else c2w


# ----------------------------------------------------------------------------- loading
def load_rows(root: Path, corpus: str) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, Any]]]:
    """Test rows per task, plus the IVP row of every sample id (it carries both cameras)."""
    rows = {t: [json.loads(l) for l in open(root / "data" / CORPORA[corpus]["data"] / f"{TASK_FILES[t]}_test.jsonl")]
            for t in TASKS}
    by_sample = {r["sample_id"]: r for r in rows["ivp"]}
    return rows, by_sample


def load_episodes(run: Path, corpus: str, task: str) -> List[Dict[str, Any]]:
    """One record per test row (latest rollout wins if a row was run twice)."""
    out: Dict[int, Tuple[str, Dict[str, Any]]] = {}
    for f in (run / corpus / f"tag_{corpus}_{task}").glob("*/metrics.json"):
        m = json.loads(f.read_text())
        infos = m.get("infos") or []
        if not infos or "jsonl_idx" not in infos[0]:
            continue
        idx = int(infos[0]["jsonl_idx"])
        rec = {
            "idx": idx, "success": bool(m.get("success")), "turns": int(m.get("num_turns") or 0),
            "max_turns": int(m.get("max_turns") or 0), "rollout": f.parent.name,
            "poses": [i["current_pose"] for i in infos if i.get("current_pose") is not None],
            "submitted": bool(infos[-1].get("submitted")),
            "pos_thr": infos[0].get("pos_threshold_m"), "ang_thr": infos[0].get("ang_threshold_deg"),
            "pos_err": infos[-1].get("pos_err_m"), "ang_err": infos[-1].get("ang_err_deg"),
        }
        if idx not in out or f.parent.name > out[idx][0]:
            out[idx] = (f.parent.name, rec)
    return [r for _, r in sorted(out.values(), key=lambda x: x[1]["idx"])]


# ----------------------------------------------------------------------------- analyses
def _rate(xs: Sequence[bool]) -> Optional[float]:
    return 100.0 * sum(xs) / len(xs) if xs else None


def ivp_visits(ep: Dict[str, Any], target: np.ndarray) -> Optional[int]:
    """Index of the first occupied camera within the success threshold of the target, or None."""
    if ep["pos_thr"] is None or ep["ang_thr"] is None:
        return None
    for k, p in enumerate(ep["poses"]):
        c2w = c2w_se3_to_extrinsic(np.asarray(p, dtype=np.float64), degrees=True)
        # strict (<), matching the success rule in force since 2026-09-21 (the paper used <=)
        if (np.linalg.norm(c2w[:3, 3] - target[:3, 3]) < ep["pos_thr"]
                and _rot_deg(c2w, target) < ep["ang_thr"]):
            return k
    return None


def spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    from scipy.stats import spearmanr
    if len(set(y)) < 2 or len(set(x)) < 2:
        return None
    rho = spearmanr(x, y).statistic
    return None if rho is None or not np.isfinite(rho) else float(rho)


def analyze_run(root: Path, run: Path, corpora: Sequence[str], tasks: Sequence[str] = TASKS) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    for corpus in corpora:
        rows, by_sample = load_rows(root, corpus)
        for task in tasks:
            eps = load_episodes(run, corpus, task)
            n_all = len(eps)
            eps = [e for e in eps if 0 <= e["idx"] < len(rows[task])]      # rollouts made on an older data version carry stale indices
            if n_all - len(eps):
                print(f"[analysis] {run.name}/{corpus}/{task}: skipped {n_all - len(eps)} episodes with a jsonl_idx outside the current data")
            if not eps:
                continue
            geo = [pair_geometry(by_sample[rows[task][e["idx"]]["sample_id"]], corpus) for e in eps]
            ok = [e["success"] for e in eps]
            d = [g["unified_dist"] for g in geo]
            r: Dict[str, Any] = {
                "n": len(eps), "n_rows": len(rows[task]),
                "all": _rate(ok),
                "short": _rate([s for s, x in zip(ok, d) if x < SHORT_D]),
                "long": _rate([s for s, x in zip(ok, d) if x >= SHORT_D]),
                "n_short": sum(x < SHORT_D for x in d),
                "rot_bins": {f"{lo}-{hi}": {"rate": _rate([s for s, g in zip(ok, geo) if lo <= g["rot_dist"] < hi]),
                                             "n": sum(lo <= g["rot_dist"] < hi for g in geo)} for lo, hi in ROT_BINS},
                "pos_bins": {f"{lo}-{hi}": {"rate": _rate([s for s, g in zip(ok, geo) if lo <= g["pos_dist"] < hi]),
                                             "n": sum(lo <= g["pos_dist"] < hi for g in geo)} for lo, hi in POS_BINS},
                "spearman": {f: spearman([g[f] for g in geo], [float(s) for s in ok]) for f in FACTORS},
            }
            if task == "ivp":
                first = [ivp_visits(e, target_in_pose_frame(by_sample[rows[task][e["idx"]]["sample_id"]], corpus))
                         for e in eps]
                succ = [(e, k) for e, k in zip(eps, first) if e["success"]]
                r["visited"] = {
                    "n_success": len(succ),
                    "visited_target": sum(k is not None for _, k in succ),
                    "inferred": sum(k is None for _, k in succ),
                    "inferred_ids": [rows[task][e["idx"]]["sample_id"] for e, k in succ if k is None],
                }
                r["no_submit"] = {
                    "all": _rate([k is not None for k in first]),
                    "short": _rate([k is not None for k, x in zip(first, d) if x < SHORT_D]),
                    "long": _rate([k is not None for k, x in zip(first, d) if x >= SHORT_D]),
                    "starts_inside": sum(k == 0 for k in first),
                    "visited_but_failed": sum(k is not None and not e["success"] for e, k in zip(eps, first)),
                }
                by_turns: Dict[int, List[bool]] = defaultdict(list)
                for e in eps:
                    by_turns[e["turns"]].append(e["success"])
                r["turns"] = {"mean": float(np.mean([e["turns"] for e in eps])),
                              "max_turns": max(e["max_turns"] for e in eps),
                              "hist": {t: len(v) for t, v in sorted(by_turns.items())},
                              "success_by_turns": {t: _rate(v) for t, v in sorted(by_turns.items())},
                              "submitted": _rate([e["submitted"] for e in eps])}
            res[f"{corpus}_{task}"] = r
    return res


def run_dir_for(root: Path, name: str, corpus: str) -> Path:
    """The run directory that holds this model's rollouts for `corpus`.

    A model can span several run directories (the open-weight models were run in two
    passes); the first one that actually has the corpus wins.
    """
    for tag in MODELS[name]:
        if (root / "exps/eval" / tag / corpus).is_dir():
            return root / "exps/eval" / tag
    return root / "exps/eval" / MODELS[name][0]


def analyze_tags(root: Path, tags: Sequence[str], corpora: Sequence[str],
                 tasks: Sequence[str] = TASKS) -> Dict[str, Any]:
    """Merge several run directories into one model's results; the first tag to supply a
    corpus/task keeps it, so the tags are listed newest-authoritative-first."""
    out: Dict[str, Any] = {}
    for tag in tags:
        for k, v in analyze_run(root, root / "exps/eval" / tag, corpora, tasks=tasks).items():
            out.setdefault(k, v)
    return out


# ----------------------------------------------------------------------------- tables
def _f(x: Optional[float]) -> str:
    return "-" if x is None else f"{x:.1f}"


def table_short_long(results: Dict[str, Dict[str, Any]], random: Optional[Dict[str, Any]]) -> str:
    hdr = ["Model"]
    for c in CORPORA:
        for t in TASKS:
            hdr += [f"{CORPORA[c]['label']} {TASK_LABEL[t]} {s}" for s in ("S", "L", "All")]
        hdr.append(f"{CORPORA[c]['label']} All")
    hdr.append("Overall All")
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    rows = list(results.items()) + ([("Random policy (5 seeds)", random)] if random else [])
    for name, res in rows:
        cells, overall = [name], []
        for c in CORPORA:
            alls = []
            for t in TASKS:
                r = res.get(f"{c}_{t}")
                if r is None:
                    cells += ["-", "-", "-"]
                    continue
                cells += [_f(r["short"]), _f(r["long"]), _f(r["all"])]
                alls.append(r["all"])
            corpus_all = sum(alls) / 3 if len(alls) == 3 else None
            cells.append(f"**{_f(corpus_all)}**")
            overall += alls if len(alls) == 3 else []
        cells.append(f"**{_f(sum(overall) / 9)}**" if len(overall) == 9 else "-")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def table_visited(results: Dict[str, Dict[str, Any]]) -> str:
    lines = ["| Model | Corpus | #Success | Visited target view | Inferred (no visit) | No-Submit All (S / L) | Visited but failed |",
             "|---|---|---|---|---|---|---|"]
    for name, res in results.items():
        for c in CORPORA:
            r = res.get(f"{c}_ivp")
            if not r:
                continue
            v, ns = r["visited"], r["no_submit"]
            n = v["n_success"]
            pv = f"{v['visited_target']} ({100 * v['visited_target'] / n:.1f}%)" if n else "0"
            pi = f"{v['inferred']} ({100 * v['inferred'] / n:.1f}%)" if n else "0"
            lines.append(f"| {name} | {CORPORA[c]['label']} | {n} | {pv} | {pi} | {_f(ns['all'])} ({_f(ns['short'])} / "
                         f"{_f(ns['long'])}) | {ns['visited_but_failed']} |")
    return "\n".join(lines)


def table_turns(results: Dict[str, Dict[str, Any]]) -> str:
    lines = ["| Model | Corpus | Budget | Mean turns | Submitted % | 1 turn % | Budget used % | Success at 1-3 / 4-6 / 7+ turns |",
             "|---|---|---|---|---|---|---|---|"]
    for name, res in results.items():
        for c in CORPORA:
            r = res.get(f"{c}_ivp")
            if not r:
                continue
            tr = r["turns"]
            n = sum(tr["hist"].values())
            one = 100 * tr["hist"].get(1, 0) / n
            full = 100 * sum(v for t, v in tr["hist"].items() if t >= tr["max_turns"]) / n

            def band(lo, hi):
                ks = [t for t in tr["hist"] if lo <= t <= hi]
                tot = sum(tr["hist"][t] for t in ks)
                good = sum(tr["hist"][t] * (tr["success_by_turns"][t] or 0) / 100 for t in ks)
                return "-" if not tot else f"{100 * good / tot:.0f} (n={tot})"
            lines.append(f"| {name} | {CORPORA[c]['label']} | {tr['max_turns']} | {tr['mean']:.1f} | {_f(tr['submitted'])} | "
                         f"{one:.0f} | {full:.0f} | {band(1, 3)} / {band(4, 6)} / {band(7, 99)} |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- figures
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#7d5bd6"]  # categorical slots 1-6
MARKERS = ["o", "s", "^", "D", "v", "P"]                           # secondary encoding for identity


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_distance(results: Dict[str, Dict[str, Any]], out: Path, corpora: Sequence[str] = tuple(CORPORA)) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = [m for m in API_MODELS if m in results]
    fig, axes = plt.subplots(len(corpora) * 2, 3, figsize=(11, 3.0 * len(corpora) * 2), squeeze=False, facecolor=SURFACE)
    for ci, c in enumerate(corpora):
        for kind_i, (kind, bins, xl) in enumerate([("rot_bins", ROT_BINS, "Rotation distance (deg)"),
                                                   ("pos_bins", POS_BINS, "Position distance (steps)")]):
            for ti, t in enumerate(TASKS):
                ax = axes[ci * 2 + kind_i, ti]
                _style(ax)
                labels = [f"[{lo},{hi if hi < 1e8 else 'inf'})" if kind == "pos_bins" else f"[{lo},{min(hi, 180)}{']' if hi > 180 else ')'}"
                          for lo, hi in bins]
                for mi, m in enumerate(models):
                    r = results[m].get(f"{c}_{t}")
                    if not r:
                        continue
                    ys = [r[kind][f"{lo}-{hi}"]["rate"] for lo, hi in bins]
                    ax.plot(range(len(bins)), [np.nan if y is None else y for y in ys], color=SERIES[mi], lw=2,
                            marker=MARKERS[mi], ms=6, markeredgecolor=SURFACE, markeredgewidth=1.5, label=m)
                ax.set_xticks(range(len(bins)), labels, fontsize=7)
                ax.set_ylim(0, 100)
                ax.set_title(f"{CORPORA[c]['label']} {TASK_LABEL[t]}", fontsize=9, color=INK, loc="left")
                if ti == 0:
                    ax.set_ylabel("Success (%)", fontsize=8, color=INK2)
                ax.set_xlabel(xl, fontsize=8, color=INK2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(models), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def fig_turns(results: Dict[str, Dict[str, Any]], out: Path, corpora: Sequence[str] = tuple(CORPORA)) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = [m for m in API_MODELS if m in results]
    fig, axes = plt.subplots(2, len(corpora), figsize=(4.2 * len(corpora), 6.2), squeeze=False, facecolor=SURFACE)
    for ci, c in enumerate(corpora):
        for mi, m in enumerate(models):
            r = results[m].get(f"{c}_ivp")
            if not r:
                continue
            tr = r["turns"]
            n = sum(tr["hist"].values())
            xs = list(range(1, tr["max_turns"] + 1))
            axes[0, ci].plot(xs, [100 * tr["hist"].get(x, 0) / n for x in xs], color=SERIES[mi], lw=2,
                             marker=MARKERS[mi], ms=5, markeredgecolor=SURFACE, label=m)
            # success rate only where a turn count has enough episodes to mean something
            ys = [tr["success_by_turns"].get(x) if tr["hist"].get(x, 0) >= 10 else None for x in xs]
            axes[1, ci].plot(xs, [np.nan if y is None else y for y in ys], color=SERIES[mi], lw=2,
                             marker=MARKERS[mi], ms=5, markeredgecolor=SURFACE, label=m)
        for row, yl in enumerate(["Episodes (%)", "Success (%), bins with n>=10"]):
            ax = axes[row, ci]
            _style(ax)
            ax.set_xticks(range(1, 11))
            ax.set_xlabel("Turns used", fontsize=8, color=INK2)
            ax.set_title(f"{CORPORA[c]['label']} IVP", fontsize=9, color=INK, loc="left")
            if ci == 0:
                ax.set_ylabel(yl, fontsize=8, color=INK2)
        axes[1, ci].set_ylim(0, 105)   # headroom so 100% markers are not clipped
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(models), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def fig_spearman(results: Dict[str, Dict[str, Any]], out: Path, corpora: Sequence[str] = tuple(CORPORA)) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])   # blue <-> gray <-> red
    models = [m for m in API_MODELS if m in results]
    fig, axes = plt.subplots(len(corpora), 3, figsize=(11, 3.4 * len(corpora)), squeeze=False, facecolor=SURFACE)
    im = None
    for ci, c in enumerate(corpora):
        for ti, t in enumerate(TASKS):
            ax = axes[ci, ti]
            mat = np.array([[np.nan if results[m].get(f"{c}_{t}") is None or results[m][f"{c}_{t}"]["spearman"][f] is None
                             else results[m][f"{c}_{t}"]["spearman"][f] for f in FACTORS] for m in models])
            im = ax.imshow(mat, cmap=cmap, vmin=-0.45, vmax=0.45, aspect="auto")
            ax.set_yticks(range(len(models)), models if ti == 0 else [""] * len(models), fontsize=7, color=INK2)
            ax.set_xticks(range(len(FACTORS)), FACTORS if ci == len(corpora) - 1 else [""] * len(FACTORS),
                          rotation=45, ha="right", fontsize=7, color=INK2)
            ax.set_title(f"{CORPORA[c]['label']} {TASK_LABEL[t]}", fontsize=9, color=INK, loc="left")
            for s in ax.spines.values():
                s.set_visible(False)
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    if np.isfinite(mat[i, j]) and abs(mat[i, j]) >= 0.2:
                        ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6, color=INK)
    cb = fig.colorbar(im, ax=axes, shrink=0.35, pad=0.01)
    cb.set_label("Spearman rho (success vs. factor)", fontsize=8, color=INK2)
    cb.ax.tick_params(labelsize=7, colors=INK2)
    fig.savefig(out, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("exps/analysis/latest"))
    ap.add_argument("--corpora", nargs="*", default=["scannet"],
                    help="corpora for the diagnostics and figures (the Short/Long table always covers all)")
    args = ap.parse_args()
    root = args.root.resolve()
    diag = [c for c in CORPORA if c in set(args.corpora)]
    args.out.mkdir(parents=True, exist_ok=True)

    main_res = {name: analyze_tags(root, tags, list(CORPORA)) for name, tags in MODELS.items()}
    tb_res = {name: analyze_run(root, root / "exps/eval" / tag, diag, tasks=("ivp",))
              for name, tag in TURN_BUDGET_TAGS.items()}
    random_path = root / "exps/eval/random_policy/summary.json"
    random = None
    if random_path.exists():
        rp = json.loads(random_path.read_text())["tasks"]
        if all("short_d" in v for v in rp.values()):
            random = {k: {"short": v["short_d"], "long": v["long_d"], "all": v["all"]} for k, v in rp.items()}

    (args.out / "analysis.json").write_text(json.dumps({"main": main_res, "turn_budget": tb_res}, indent=1))
    names = ", ".join(CORPORA[c]["label"] for c in diag)
    diag_res = {m: {k: v for k, v in res.items() if k.rsplit("_", 1)[0] in diag} for m, res in main_res.items()}
    md = [
        "# Rollout analysis", "",
        f"Short = unified view distance d < {SHORT_D:g} (paper definition).", "",
        "## Success by Short / Long view distance (all corpora)", "", table_short_long(main_res, random), "",
        f"## Diagnostics ({names})", "",
        "### Visited vs. inferred successes and No-Submit (IVP, B=10)", "", table_visited(diag_res), "",
        "### Visited vs. inferred at larger turn budgets", "", table_visited(tb_res), "",
        "### Turn usage (IVP)", "", table_turns({**diag_res, **tb_res}), "",
    ]
    (args.out / "tables.md").write_text("\n".join(md) + "\n")
    fig_distance(diag_res, args.out / "fig_success_vs_distance.png", diag)
    fig_turns(diag_res, args.out / "fig_turn_usage.png", diag)
    fig_spearman(diag_res, args.out / "fig_factor_spearman.png", diag)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
