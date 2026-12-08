"""Give every sample a final, globally unique id, and carry existing results over.

The rows of one environment came from three separately generated corpora, and each
numbered its samples from zero, so the same `sample_id` -- and the same image path --
occurs in more than one of them while pointing at different content.  This assigns

    {corpus}_{scene}_{NNNN}

once across all of an environment's sources, in a deterministic order, so the ids
survive the later merge into a single released corpus.

It rewrites, in one pass:
  * the evaluation inputs under data/bands/
  * the `sample_id` recorded inside rollouts already scored

so results stay joined to their rows.  Nothing is deleted: every file it rewrites
is copied to <name>.pre_renumber first, and it refuses to run twice on the same
tree unless --force is given.
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from view_agent.eval.build_bands import SOURCES, STRATA, TASKS

NEW_ID_PREFIX = "sample"


def source_dirs(corpus: str) -> List[str]:
    seen: List[str] = []
    for band in SOURCES[corpus]:
        srcs = SOURCES[corpus][band]
        for s in ([srcs] if isinstance(srcs, str) else srcs):
            if s not in seen:
                seen.append(s)
    return seen


def assign_ids(root: Path, corpus: str) -> Dict[Tuple[str, str], str]:
    """(source dir, original sample_id) -> final id, deterministic across sources."""
    out: Dict[Tuple[str, str], str] = {}
    per_scene: Dict[str, int] = defaultdict(int)
    for src in source_dirs(corpus):
        for split in ("train", "eval", "dev", "test"):
            f = root / src / f"interactive_view_planning_{split}.jsonl"
            if not f.exists():
                continue
            for line in f.open():
                r = json.loads(line)
                key = (src, r["sample_id"])
                if key in out:
                    continue
                scene = r["scene_id"]
                out[key] = f"{corpus}_{scene}_{NEW_ID_PREFIX}_{per_scene[scene]:04d}"
                per_scene[scene] += 1
    return out


def band_map(bands_dir: Path, corpus: str, ids: Dict[Tuple[str, str], str]) -> Dict[str, str]:
    """current band sample_id -> final id, via the idmap build_bands wrote."""
    idmap = json.loads((bands_dir / corpus / "idmap.json").read_text())
    out: Dict[str, str] = {}
    for band, mapping in idmap.items():
        for old_key, band_id in mapping.items():
            src, _, orig = old_key.rpartition("::")
            if not src:  # unqualified key == the band's first source
                srcs = SOURCES[corpus][band]
                src = srcs if isinstance(srcs, str) else srcs[0]
                orig = old_key
            final = ids.get((src, orig))
            if final:
                out[band_id] = final
    return out


def rewrite_jsonl(path: Path, mapping: Dict[str, str], force: bool) -> Tuple[int, int]:
    backup = path.with_suffix(path.suffix + ".pre_renumber")
    if backup.exists() and not force:
        raise SystemExit(f"{path} already renumbered (found {backup.name}); pass --force to redo")
    shutil.copyfile(path, backup)
    hit = miss = 0
    lines = []
    for line in backup.open():
        r = json.loads(line)
        new = mapping.get(r["sample_id"])
        if new:
            r["original_sample_id"] = r["sample_id"]
            r["sample_id"] = new
            hit += 1
        else:
            miss += 1
        lines.append(json.dumps(r))
    path.write_text("\n".join(lines) + "\n")
    return hit, miss


def rewrite_rollouts(root: Path, mapping: Dict[str, str], corpus: str) -> Tuple[int, int]:
    hit = miss = 0
    for metrics in root.rglob("metrics.json"):
        if f"tag_{corpus}_" not in str(metrics):
            continue
        try:
            d = json.loads(metrics.read_text())
        except Exception:
            continue
        changed = False
        for info in d.get("infos") or []:
            if not isinstance(info, dict):
                continue
            sid = info.get("sample_id")
            if sid in mapping:
                info["sample_id"] = mapping[sid]
                changed = True
                hit += 1
            elif sid and sid not in mapping.values():
                miss += 1
        meta = d.get("rollout_metadata")
        if isinstance(meta, dict) and meta.get("sample_id") in mapping:
            meta["sample_id"] = mapping[meta["sample_id"]]
            changed = True
        if changed:
            metrics.write_text(json.dumps(d, indent=2))
    return hit, miss


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--bands_dir", default="data/bands")
    ap.add_argument("--exps", default="exps/eval")
    ap.add_argument("--corpus", required=True, choices=sorted(SOURCES))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    root, bands = Path(args.root), Path(args.bands_dir)
    ids = assign_ids(root, args.corpus)
    mapping = band_map(bands, args.corpus, ids)
    print(f"{args.corpus}: {len(ids)} samples across {len(source_dirs(args.corpus))} sources, "
          f"{len(mapping)} of them in the evaluation bands")
    sample = next(iter(mapping.items()), None)
    if sample:
        print(f"  e.g. {sample[0]}  ->  {sample[1]}")
    if args.dry_run:
        return

    for stratum, _, _ in STRATA:
        for task, _ in TASKS:
            f = bands / args.corpus / f"{stratum}_{task}.jsonl"
            if f.exists():
                hit, miss = rewrite_jsonl(f, mapping, args.force)
                if miss:
                    print(f"  WARNING {f.name}: {miss} rows had no mapping")
    (bands / args.corpus / "renumber_map.json").write_text(json.dumps(mapping, indent=2))
    hit, miss = rewrite_rollouts(Path(args.exps), mapping, args.corpus)
    print(f"  rollouts: {hit} sample_ids rewritten"
          + (f", {miss} unmapped" if miss else ""))


if __name__ == "__main__":
    main()
