"""Point existing rollouts at the assembled corpus, and move aside the ones it dropped.

Resume is keyed on (env_name, seed, tag_id, model), and `seed` addresses a row by
its position in the jsonl, so rollouts scored against the old per-stratum files
have to have their seed recomputed against the assembled corpus before the runner
will recognise them.  Each rollout is matched by `sample_id`, which is stable.

Anything whose sample is not in the assembled corpus is moved to a backup tree
rather than deleted, so the rollout directory ends up holding exactly the current
data's results and nothing else.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from view_agent.eval.build_corpus import CORPUS_DIR, TASK_STEM

ENV_NAME = {
    ("ai2thor", "ivp"): "Ai2ThorIVP", ("ai2thor", "p2v"): "Ai2ThorP2V",
    ("ai2thor", "v2p"): "Ai2ThorV2P",
    ("habitat_gs", "ivp"): "HabitatGSIVP", ("habitat_gs", "p2v"): "HabitatGSP2V",
    ("habitat_gs", "v2p"): "HabitatGSV2P",
    ("scannet", "ivp"): "ScanNetIVP", ("scannet", "p2v"): "ScanNetP2V",
    ("scannet", "v2p"): "ScanNetV2P",
}
#: eval_tag used by the interim band runs -> the run name the corpus configs use
RUN_RENAME = {
    "gpt6_main": "azure_gpt-6-astra",
    "bands_google_gemini-3.8-flash": "google_gemini-3.8-flash",
    "bands_openai_gpt-5.6-sol": "openai_gpt-5.6-sol",
    "bands_meta_muse-spark-1.3-contributor": "meta_muse-spark-1.3-contributor",
    "bands_z-ai_glm-5.3-flash": "z-ai_glm-5.3-flash",
    "bands_qwen_qwen3.8-max-0902": "qwen_qwen3.8-max-0902",
}


def seed_for(index: int, total: int) -> int:
    """Row `index` is reached by this seed: the env reads row seed % N, so row 0 is N."""
    return index if index > 0 else total


def corpus_index(root: Path, corpus: str, task: str) -> Dict[str, int]:
    path = root / "data" / CORPUS_DIR[corpus] / f"{TASK_STEM[task]}_test.jsonl"
    if not path.exists():
        return {}
    return {json.loads(l)["sample_id"]: i for i, l in enumerate(path.open())}


def classify(tag_dir: Path) -> Optional[Tuple[str, str]]:
    """(corpus, task) a tag directory belongs to, from its name."""
    name = tag_dir.name[len("tag_"):] if tag_dir.name.startswith("tag_") else tag_dir.name
    for corpus in CORPUS_DIR:
        if name.startswith(corpus + "_"):
            for task in TASK_STEM:
                if name.endswith("_" + task):
                    return corpus, task
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--exps", default="exps/eval")
    ap.add_argument("--backup", required=True, help="where rollouts outside the corpus go")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    root, exps, backup = Path(args.root), Path(args.exps), Path(args.backup)
    index: Dict[Tuple[str, str], Dict[str, int]] = {}
    total: Dict[Tuple[str, str], int] = {}
    for corpus in CORPUS_DIR:
        for task in TASK_STEM:
            idx = corpus_index(root, corpus, task)
            index[(corpus, task)] = idx
            total[(corpus, task)] = len(idx)

    moved = kept = dropped = 0
    for metrics in sorted(exps.rglob("metrics.json")):
        ep = metrics.parent
        tag_dir = ep.parent
        if not tag_dir.name.startswith("tag_"):
            continue
        run = None
        for part in ep.parts:
            if part in RUN_RENAME:
                run = RUN_RENAME[part]
                break
            if part in RUN_RENAME.values():
                run = part
                break
        try:
            d = json.loads(metrics.read_text())
        except Exception:
            continue
        infos = d.get("infos") or []
        sid = infos[0].get("sample_id") if infos and isinstance(infos[0], dict) else None
        kind = classify(tag_dir)
        target = index.get(kind, {}) if kind else {}
        if not kind or run is None or sid is None or sid not in target:
            dest = backup / ep.relative_to(exps)
            if not args.dry_run:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(ep), str(dest))
            dropped += 1
            continue
        corpus, task = kind
        n = total[(corpus, task)]
        d["seed"] = seed_for(target[sid], n)
        d["tag_id"] = f"{corpus}_{task}"
        d["env_name"] = ENV_NAME[(corpus, task)]
        dest = exps / run / corpus / f"tag_{corpus}_{task}" / ep.name
        if not args.dry_run:
            dest.parent.mkdir(parents=True, exist_ok=True)
            metrics.write_text(json.dumps(d, indent=2))
            if dest != ep:
                shutil.move(str(ep), str(dest))
        moved += 1 if dest != ep else 0
        kept += 1
    print(f"kept {kept} rollouts ({moved} relocated), {dropped} moved out to {backup}"
          + (" (dry run)" if args.dry_run else ""))


if __name__ == "__main__":
    main()
