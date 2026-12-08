"""Dev-split evaluation root for view_agent/eval/configs/scannet_dev.yaml (supervision-type ablation,
paper Table 5 / Table 22, App. C.8: validation subsets instead of the test set).

    python examples/eval_checkpoint/dev_subset_corpus.py --corpus <ScanNet corpus root> --out <dir> \
        [--subset view_agent/train/graphrl/vgd/configs/scannet_dev100.json]

<dir> gets
  path_to_view_dev.jsonl, view_to_path_dev.jsonl   links to the corpus files: every dev row (378 each)
  interactive_view_planning_dev100.jsonl           the IVP dev rows whose sample_id the subset file lists, byte for byte,
                                                   in dev-file order: the fixed 100-pair subset the VGD runs validate on
                                                   (App. C.7; the controller maps the same ids to the same rows)
  <scene>/                                         a link per scene directory (row image paths are relative to the
                                                   jsonl's directory)
  dev_eval_manifest.json                           sources, subset file, sha256 and row counts of every file
Rerunning replaces what it wrote. Stops if a listed sample_id is missing from the dev file or appears twice.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_SUBSET = REPO / "view_agent" / "train" / "graphrl" / "vgd" / "configs" / "scannet_dev100.json"
LINKED = ("path_to_view_dev.jsonl", "view_to_path_dev.jsonl")
IVP_DEV, IVP_OUT = "interactive_view_planning_dev.jsonl", "interactive_view_planning_dev100.jsonl"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path: Path) -> int:
    return sum(1 for line in open(path, encoding="utf-8") if line.strip())


def link(src: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.exists():
        if dst.is_dir() and not dst.is_symlink():
            raise SystemExit(f"{dst} is a directory, not a link this script made")
        dst.unlink()
    dst.symlink_to(src)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--subset", type=Path, default=DEFAULT_SUBSET)
    a = ap.parse_args()
    corpus, out = a.corpus.resolve(), a.out
    sub = json.loads(a.subset.read_text())
    ids = [str(x) for x in sub["sample_ids"]]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{a.subset}: duplicate sample_ids")
    lines = [line for line in open(corpus / IVP_DEV, encoding="utf-8") if line.strip()]
    index = {}
    for i, line in enumerate(lines):
        sid = str(json.loads(line).get("sample_id"))
        if sid in index:
            raise SystemExit(f"{corpus / IVP_DEV}: sample_id {sid} appears twice")
        index[sid] = i
    missing = [x for x in ids if x not in index]
    if missing:
        raise SystemExit(f"{len(missing)} subset ids are not in {corpus / IVP_DEV} (e.g. {missing[:3]})")
    picked = sorted(index[x] for x in ids)
    if sub.get("row_indices") is not None and sorted(sub["row_indices"]) != picked:
        raise SystemExit(f"{a.subset}: row_indices disagree with the rows its sample_ids name in {corpus / IVP_DEV}")
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / (IVP_OUT + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for i in picked:
            fh.write(lines[i] if lines[i].endswith("\n") else lines[i] + "\n")
    os.replace(tmp, out / IVP_OUT)
    for name in LINKED:
        link(corpus / name, out / name)
    scenes = sorted(p.name for p in corpus.iterdir() if p.is_dir() and not p.name.startswith(("_", ".")))
    for s in scenes:
        link(corpus / s, out / s)
    files = {name: {"source": str(corpus / name), "sha256": sha256(corpus / name), "rows": rows(corpus / name)}
             for name in LINKED + (IVP_DEV,)}
    files[IVP_OUT] = {"source": f"{corpus / IVP_DEV} rows {picked[0]}..{picked[-1]} ({len(picked)} rows)",
                      "sha256": sha256(out / IVP_OUT), "rows": rows(out / IVP_OUT)}
    manifest = {"corpus": str(corpus), "subset_file": str(a.subset.resolve()), "subset_sha256": sha256(a.subset),
                "subset_name": sub.get("name"), "subset_selection": sub.get("selection"), "ivp_row_indices": picked,
                "files": files, "scene_links": len(scenes)}
    (out / "dev_eval_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: v for k, v in manifest.items() if k != "ivp_row_indices"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
