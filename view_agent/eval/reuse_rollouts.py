"""Copy already-evaluated episodes into the new band layout.

Bands 2-6 and 7-10 of the ScanNet and Habitat-GS corpora are drawn from the
released test sets, which every model has already been run on in full, so those
bands need no new API calls.  This pulls the matching episodes out of an old run
directory, rewrites the recorded ``sample_id`` to the new globally unique scheme,
and writes a fresh ``summary.json`` computed from the copied episodes only.

Nothing is deleted: the source run directory is left untouched.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


def episode_sample_id(metrics: Dict[str, Any]) -> Optional[str]:
    infos = metrics.get("infos") or []
    if infos and isinstance(infos[0], dict):
        return infos[0].get("sample_id")
    return None


def band_ids(band_jsonl: Path) -> Tuple[Set[str], Dict[str, str]]:
    """new ids wanted, and the old -> new map implied by the band file."""
    wanted: Set[str] = set()
    old_to_new: Dict[str, str] = {}
    for line in band_jsonl.open():
        r = json.loads(line)
        new = r["sample_id"]
        wanted.add(new)
        # the new id ends in the original scene/sample suffix, but the old id is
        # what the rollout recorded -- recover it from the band's idmap instead
        old_to_new[new] = new
    return wanted, old_to_new


def _rewrite(obj: Any, mapping: Dict[str, str]) -> Any:
    if isinstance(obj, dict):
        return {k: (mapping.get(v, v) if k == "sample_id" and isinstance(v, str)
                    else _rewrite(v, mapping)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rewrite(v, mapping) for v in obj]
    return obj


def collect(src: Path, mapping: Dict[str, str]) -> Dict[str, Path]:
    """old sample_id -> episode dir, keeping the newest episode per sample."""
    found: Dict[str, Path] = {}
    for metrics in sorted(src.glob("2026*/metrics.json")):
        try:
            d = json.loads(metrics.read_text())
        except Exception:
            continue
        sid = episode_sample_id(d)
        if sid in mapping:
            found[sid] = metrics.parent  # later dirs sort last and win
    return found


def summarize(episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(episodes)
    ok = [e for e in episodes if e.get("success")]
    turns = [e.get("num_turns") for e in episodes if isinstance(e.get("num_turns"), (int, float))]
    rew = [e.get("cumulative_reward") for e in episodes
           if isinstance(e.get("cumulative_reward"), (int, float))]
    return {
        "n_episodes": n,
        "success_rate": (len(ok) / n) if n else 0.0,
        "avg_cumulative_reward": (sum(rew) / len(rew)) if rew else 0.0,
        "avg_turns": (sum(turns) / len(turns)) if turns else 0.0,
        "error_rollouts": [],
        "reused_from": None,
        "episodes": episodes,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="old tag dir holding the episodes")
    ap.add_argument("--dst", required=True, help="new tag dir to create")
    ap.add_argument("--band_jsonl", required=True, help="the band file being reused")
    ap.add_argument("--idmap", required=True, help="idmap.json from build_bands.py")
    ap.add_argument("--band", required=True)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    mapping: Dict[str, str] = json.loads(Path(args.idmap).read_text())[args.band]
    wanted = {json.loads(l)["sample_id"] for l in Path(args.band_jsonl).open()}
    mapping = {old: new for old, new in mapping.items() if new in wanted}

    found = collect(src, mapping)
    missing = sorted(set(mapping) - set(found))
    print(f"{src.name}: {len(found)}/{len(mapping)} band samples found"
          + (f", {len(missing)} missing" if missing else ""))
    if args.dry_run:
        for m in missing[:5]:
            print(f"  missing {m}")
        return
    if missing:
        raise SystemExit(f"cannot reuse: {len(missing)} of {len(mapping)} samples were never "
                         f"evaluated in {src} (first: {missing[:3]})")

    dst.mkdir(parents=True, exist_ok=True)
    episodes: List[Dict[str, Any]] = []
    for old_sid, ep_dir in found.items():
        out = dst / ep_dir.name
        if out.exists():
            shutil.rmtree(out)
        shutil.copytree(ep_dir, out)
        m = json.loads((out / "metrics.json").read_text())
        m = _rewrite(m, mapping)
        m["reused_from"] = str(ep_dir)
        (out / "metrics.json").write_text(json.dumps(m, indent=2))
        episodes.append({k: m.get(k) for k in
                         ("rollout_id", "seed", "num_turns", "terminated", "finish_reason",
                          "success", "cumulative_reward")} | {"sample_id": mapping[old_sid]})
    s = summarize(episodes)
    s["reused_from"] = str(src)
    (dst / "summary.json").write_text(json.dumps(s, indent=2))
    print(f"  -> {dst}: n={s['n_episodes']} succ={s['success_rate']:.3f}")


if __name__ == "__main__":
    main()
