"""Carry the MCQ rollouts of earlier runs into the assembled corpus.

P2V and V2P ask their question entirely through the dataset row -- their prompt is
the row's own `prompt` field, which never quoted a success threshold (checked
across 80 transcripts).  So a P2V/V2P rollout scored before the IVP prompt changed
still answers today's question and does not need re-running.  IVP does: on paired
samples, dropping the stated threshold moved GPT-6 by -35 points on Habitat-GS and
flipped 26% of episodes, so those are excluded here.

Matching is by `sample_id`; resume is keyed on (env_name, seed, tag_id, model), so
the seed is recomputed against the assembled corpus and the tag renamed.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, Tuple

from view_agent.eval.build_corpus import CORPUS_DIR, TASK_STEM
from view_agent.eval.migrate_rollouts import ENV_NAME, seed_for

MCQ = ("p2v", "v2p")


def corpus_index(root: Path, corpus: str, task: str) -> Dict[str, int]:
    path = root / "data" / CORPUS_DIR[corpus] / f"{TASK_STEM[task]}_test.jsonl"
    if not path.exists():
        return {}
    return {json.loads(l)["sample_id"]: i for i, l in enumerate(path.open())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--backup", required=True, help="tree holding the earlier runs")
    ap.add_argument("--exps", default="exps/eval")
    ap.add_argument("--idmap", default="/tmp/gm.json", help="original -> final sample ids")
    ap.add_argument("--models", nargs="*", default=[
        "azure_gpt-6-astra", "google_gemini-3.8-flash", "openai_gpt-5.6-sol",
        "meta_muse-spark-1.3-contributor", "z-ai_glm-5.3-flash", "qwen_qwen3.8-max-0902"])
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    root, backup, exps = Path(args.root), Path(args.backup), Path(args.exps)
    raw = json.loads(Path(args.idmap).read_text())
    to_final: Dict[str, str] = {}
    for key, final in raw.items():
        _, _, orig = key.partition("::")
        to_final.setdefault(orig, final)

    index = {(c, t): corpus_index(root, c, t) for c in CORPUS_DIR for t in MCQ}
    taken: Dict[Tuple[str, str, str, str], Path] = {}
    skipped = 0

    for metrics in sorted(backup.rglob("metrics.json")):
        ep = metrics.parent
        tag = ep.parent.name
        if not tag.startswith("tag_"):
            continue
        task = next((t for t in MCQ if tag.endswith("_" + t)), None)
        corpus = next((c for c in CORPUS_DIR if f"_{c}_" in f"_{tag}_" or tag.startswith(f"tag_{c}")), None)
        model_dir = next((p for p in ep.parts if p in args.models), None)
        if not task or not corpus or model_dir is None:
            continue
        try:
            d = json.loads(metrics.read_text())
        except Exception:
            continue
        if d.get("finish_reason") == "error":
            continue
        infos = d.get("infos") or []
        sid = infos[0].get("sample_id") if infos and isinstance(infos[0], dict) else None
        final = to_final.get(sid)
        pos = index[(corpus, task)].get(final) if final else None
        if pos is None:
            skipped += 1
            continue
        key = (model_dir, corpus, task, final)
        if key in taken:          # a sample re-run later wins
            continue
        taken[key] = ep

    print(f"{len(taken)} MCQ rollouts reusable, {skipped} outside the corpus")
    if args.dry_run:
        return

    for (model_dir, corpus, task, final), ep in taken.items():
        n = len(index[(corpus, task)])
        dest = exps / model_dir / corpus / f"tag_{corpus}_{task}" / ep.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            continue
        shutil.copytree(ep, dest)
        m = json.loads((dest / "metrics.json").read_text())
        for info in m.get("infos") or []:
            if isinstance(info, dict) and info.get("sample_id"):
                info["sample_id"] = final
        m["seed"] = seed_for(index[(corpus, task)][final], n)
        m["tag_id"] = f"{corpus}_{task}"
        m["env_name"] = ENV_NAME[(corpus, task)]
        (dest / "metrics.json").write_text(json.dumps(m, indent=2))
    print(f"copied into {exps}")


if __name__ == "__main__":
    main()
