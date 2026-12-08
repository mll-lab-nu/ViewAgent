"""Copy each corpus's images in beside its jsonl, so the directory stands alone.

Rows are assembled from several generation batches, and their image paths still
point back at those batches.  This copies every referenced image into

    <corpus>/<scene>/<sample id>/<file>.png        per-sample views
    <corpus>/<scene>/top_down_view.png             the scene's top-down reference

and rewrites the paths to be relative to the corpus directory.  Sample ids are
already globally unique, so two batches that both hold a scene no longer collide --
the hazard this replaces is silent: the same relative path existed in several
batches with different pictures behind it.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

from view_agent.eval.build_corpus import CORPUS_DIR, TASK_STEM

TOP_DOWN = "top_down_view"


def plan_row(row: dict, corpus_dir: Path) -> Tuple[dict, List[Tuple[str, str]]]:
    """Row with corpus-relative paths, plus the (source, destination) copies it needs."""
    scene, sid = row["scene_id"], row["sample_id"]
    copies: List[Tuple[str, str]] = []
    remap: Dict[str, str] = {}

    def dest_for(src: str, name: str) -> str:
        rel = f"{scene}/{TOP_DOWN}.png" if name == TOP_DOWN else f"{scene}/{sid}/{Path(src).name}"
        remap[src] = rel
        copies.append((src, rel))
        return rel

    for name, detail in (row.get("image_detail") or {}).items():
        if isinstance(detail, dict) and detail.get("path"):
            detail["path"] = dest_for(detail["path"], name)
    row["image_path"] = [remap.get(p) or dest_for(p, TOP_DOWN if TOP_DOWN in p else "view")
                         for p in row.get("image_path", [])]
    return row, copies


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--corpus", required=True, choices=sorted(CORPUS_DIR))
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    root = Path(args.root)
    corpus_dir = root / "data" / CORPUS_DIR[args.corpus]
    n_rows = n_copied = n_missing = 0
    dropped: set = set()
    missing_examples: List[str] = []

    for split in ("train", "eval", "test"):
        for task, stem in TASK_STEM.items():
            path = corpus_dir / f"{stem}_{split}.jsonl"
            if not path.exists():
                continue
            out: List[str] = []
            for line in path.open():
                original = json.loads(line)
                row, copies = plan_row(json.loads(line), corpus_dir)
                n_rows += 1
                # a row missing one of its images cannot be answered, so it is dropped
                # rather than carried into the corpus half-rendered
                absent = [src for src, _ in copies if not (root / src).exists()]
                if absent:
                    n_missing += len(absent)
                    dropped.add(original["sample_id"])
                    if len(missing_examples) < 3:
                        missing_examples.append(absent[0])
                    continue
                for src, rel in copies:
                    s, d = root / src, corpus_dir / rel
                    if d.exists():
                        continue
                    if not args.dry_run:
                        d.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(s, d)
                    n_copied += 1
                out.append(json.dumps(row))
            if not args.dry_run:
                path.write_text("\n".join(out) + "\n")

    print(f"{args.corpus}: {n_rows} rows, {n_copied} images copied, "
          f"{len(dropped)} samples dropped for {n_missing} absent images"
          + (" (dry run)" if args.dry_run else ""))
    for m in missing_examples:
        print(f"  missing e.g. {m}")


if __name__ == "__main__":
    main()
