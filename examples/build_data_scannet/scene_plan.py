"""Scene plan of the ScanNet 50K corpus: every scene's split and pair count.

    python examples/build_data_scannet/scene_plan.py --benchmark data/scannet \
        --source data/viewagent15k_scannet_habitat --out data/scannet_50k/scene_plan.json

The paper's corpus has about 55K view pairs over the released ScanNet scenes; within each scene the pairs
were split 1:10 into ViewSuite-5K (the benchmark, `data/scannet`) and ViewSuite-50K, with one scene split
for both. This plan gives the 50K corpus the benchmark's scene split and `--factor` (10) times the
benchmark's pairs in every benchmark scene. Released scenes outside the benchmark's split files get
`--extra_split` (train: the benchmark's dev and test scenes stay held out) and `--factor` times the number
of samples the release ships for them; a released scene without any sample has no camera to walk between
and is listed under "skipped".

Output: {"factor", "extra_split", "benchmark", "source", "benchmark_ivp_sha256", "totals",
"scenes": {scene: {"split", "target", "basis", "basis_count"}}, "skipped": {scene: reason}}.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

SPLITS = ("train", "dev", "test")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True, help="the benchmark corpus (its IVP files give split and counts)")
    ap.add_argument("--source", required=True, help="the released corpus re-rendered (scene and sample directories)")
    ap.add_argument("--factor", type=int, default=10)
    ap.add_argument("--extra_split", default="train", choices=SPLITS)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    bench, src = Path(args.benchmark), Path(args.source)
    split_of, count = {}, collections.Counter()
    ivp_sha = {}
    for sp in SPLITS:
        path = bench / f"interactive_view_planning_{sp}.jsonl"
        ivp_sha[sp] = sha256(path)
        for line in open(path, encoding="utf-8"):
            if line.strip():
                s = json.loads(line)["scene_id"]
                if split_of.setdefault(s, sp) != sp:
                    raise SystemExit(f"{s} is in two benchmark splits")
                count[s] += 1
    scenes, skipped = {}, {}
    for s in sorted(split_of):
        scenes[s] = {"split": split_of[s], "target": args.factor * count[s],
                     "basis": "benchmark_pairs", "basis_count": count[s]}
    for d in sorted(p for p in src.iterdir() if p.is_dir() and p.name.startswith("scene")):
        if d.name in scenes:
            continue
        n = len(list(d.glob("sample_*/meta.json")))
        if n == 0:
            skipped[d.name] = "no released sample (no camera to walk between)"
            continue
        scenes[d.name] = {"split": args.extra_split, "target": args.factor * n,
                          "basis": "released_samples", "basis_count": n}
    totals = {sp: {"scenes": sum(v["split"] == sp for v in scenes.values()),
                   "pairs": sum(v["target"] for v in scenes.values() if v["split"] == sp)} for sp in SPLITS}
    plan = {"factor": args.factor, "extra_split": args.extra_split, "benchmark": str(bench.resolve()),
            "source": str(src.resolve()), "benchmark_ivp_sha256": ivp_sha, "totals": totals,
            "scenes": scenes, "skipped": skipped}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(plan, indent=1) + "\n")
    n_bench = sum(v["basis"] == "benchmark_pairs" for v in scenes.values())
    print(f"{len(scenes)} scenes ({n_bench} benchmark, {len(scenes) - n_bench} more released), "
          f"{sum(v['target'] for v in scenes.values())} pairs; per split {json.dumps(totals)}; "
          f"skipped {sorted(skipped)}")


if __name__ == "__main__":
    main()
