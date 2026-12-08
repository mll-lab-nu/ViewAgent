"""Rewrite recorded ``sample_id`` values in existing rollouts to the new scheme.

Bands 2-6 and 7-10 reuse rollouts that were produced before sample ids were made
globally unique.  This walks a rollout tree, applies an ``idmap.json`` written by
``build_bands.py``, and reports anything it could not map, so a partial rename is
never mistaken for a clean one.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple

TARGET_FILES = ("metrics.json", "summary.json")


def _apply(obj: Any, mapping: Dict[str, str], stats: Dict[str, int]) -> Any:
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "sample_id" and isinstance(v, str):
                if v in mapping:
                    stats["mapped"] += 1
                    out[k] = mapping[v]
                elif any(v == n for n in mapping.values()):
                    stats["already"] += 1
                    out[k] = v
                else:
                    stats["unmapped"] += 1
                    out[k] = v
            else:
                out[k] = _apply(v, mapping, stats)
        return out
    if isinstance(obj, list):
        return [_apply(v, mapping, stats) for v in obj]
    return obj


def rewrite(tag_dir: Path, mapping: Dict[str, str], dry_run: bool) -> Tuple[Dict[str, int], int]:
    stats = {"mapped": 0, "already": 0, "unmapped": 0}
    touched = 0
    for path in sorted(tag_dir.rglob("*.json")):
        if path.name not in TARGET_FILES:
            continue
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        before = stats.copy()
        new = _apply(data, mapping, stats)
        if stats != before and not dry_run:
            path.write_text(json.dumps(new, indent=2))
            touched += 1
    return stats, touched


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--idmap", required=True, help="idmap.json from build_bands.py")
    ap.add_argument("--band", required=True, help="band key inside the idmap, e.g. b2_6")
    ap.add_argument("--tag_dir", required=True, help="rollout directory to rewrite in place")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    mapping = json.loads(Path(args.idmap).read_text())[args.band]
    stats, touched = rewrite(Path(args.tag_dir), mapping, args.dry_run)
    print(f"{args.tag_dir}: {stats['mapped']} renamed, {stats['already']} already new, "
          f"{stats['unmapped']} unmapped, {touched} files written"
          + (" (dry run)" if args.dry_run else ""))
    if stats["unmapped"]:
        raise SystemExit(f"{stats['unmapped']} sample_id values were not in the idmap")


if __name__ == "__main__":
    main()
