"""Print the main table: success rate per model, corpus and task.

Reads the summary each cell wrote, and marks a cell that does not cover every row
of its split, so a partial run is never read as a score.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

from view_agent.eval.build_corpus import CORPUS_DIR, TASK_STEM

ORDER = ["azure_gpt-6-astra", "openai_gpt-5.6-sol", "google_gemini-3.8-flash",
         "meta_muse-spark-1.3-contributor", "z-ai_glm-5.3-flash", "qwen_qwen3.8-max-0902"]
SHORT = {"azure_gpt-6-astra": "gpt-6", "openai_gpt-5.6-sol": "gpt-5.6-sol",
         "google_gemini-3.8-flash": "gemini-3.8-flash",
         "meta_muse-spark-1.3-contributor": "muse-spark-1.3",
         "z-ai_glm-5.3-flash": "glm-5.3-flash", "qwen_qwen3.8-max-0902": "qwen3.8-max"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--tasks", nargs="*", default=["ivp", "p2v", "v2p"])
    args = ap.parse_args()
    root = Path(args.root)

    want: Dict[Tuple[str, str], int] = {}
    for c in CORPUS_DIR:
        for t in TASK_STEM:
            f = root / "data" / CORPUS_DIR[c] / f"{TASK_STEM[t]}_test.jsonl"
            want[(c, t)] = sum(1 for _ in f.open()) if f.is_file() else 0

    for task in args.tasks:
        print(f"\n=== {task.upper()}")
        print(f"{'model':20s}" + "".join(f"{c:>14s}" for c in CORPUS_DIR))
        for model in ORDER:
            cells = []
            for corpus in CORPUS_DIR:
                s = root / "exps" / "eval" / model / corpus / f"tag_{corpus}_{task}" / "summary.json"
                if not s.is_file():
                    cells.append("-")
                    continue
                d = json.loads(s.read_text())
                n, rate = d["n_episodes"], d["success_rate"]
                err = len(d.get("error_rollouts", []))
                flag = "!" if err or n < want[(corpus, task)] else ""
                cells.append(f"{rate * 100:.1f}{flag}")
            print(f"{SHORT.get(model, model):20s}" + "".join(f"{x:>14s}" for x in cells))
    print("\n! = the cell had errors or did not cover every row")


if __name__ == "__main__":
    main()
