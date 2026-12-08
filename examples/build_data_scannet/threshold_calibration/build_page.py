"""Build the single-file annotation page of the threshold-calibration study.

    python examples/build_data_scannet/threshold_calibration/build_page.py <study dir> [--repeats 10]

Reads <study dir>/items.json and images/ (sample.py's output), embeds every image as a data URI into
annotate_template.html and writes <study dir>/annotate.html (opens from disk in any current browser, no server,
no network) plus page_manifest.json (page version, per-image sha256, the repeated items).

The page shows no model, error or outcome: items are opaque ids. Each annotator gets the practice screens
first, then the study items in an order and with left/right sides drawn from their annotator ID (same ID, same
order), plus `--repeats` study items shown a second time, sides swapped, at least 20 screens later
(self-consistency). The repeats are drawn per stratum from key.json (40% passes, 30% near misses, 30% larger
errors). Answers are kept in the browser's local storage and downloaded as one JSON file.
"""
import argparse
import base64
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("study")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--template", default=str(HERE / "annotate_template.html"))
    args = ap.parse_args()
    study = Path(args.study)
    items = json.loads((study / "items.json").read_text())
    key = {it["item"]: it for it in json.loads((study / "key.json").read_text())["items"]}
    rng = random.Random(args.seed)
    by_stratum = {}
    for it in items:
        if not it["practice"]:
            by_stratum.setdefault(key[it["item"]]["stratum"], []).append(it["item"])
    n_pass = round(0.4 * args.repeats)
    n_near = round(0.3 * args.repeats)
    want = {"pass": n_pass, "near_miss": n_near, "far_miss": args.repeats - n_pass - n_near}
    repeats = []
    for stratum, n in want.items():
        pool = sorted(by_stratum.get(stratum, []))
        repeats += rng.sample(pool, min(n, len(pool)))
    h = hashlib.sha256()
    page_items, image_sha = [], {}
    for it in items:
        entry = {"id": it["item"], "practice": it["practice"]}
        for role in ("target", "answer"):
            data = (study / it[role]).read_bytes()
            image_sha[it[role]] = hashlib.sha256(data).hexdigest()
            h.update(it["item"].encode() + role.encode() + data)
            entry[role] = "data:image/png;base64," + base64.b64encode(data).decode()
        page_items.append(entry)
    template = Path(args.template).read_text(encoding="utf-8")
    h.update(json.dumps(sorted(repeats)).encode() + template.encode())
    version = h.hexdigest()[:12]
    data = {"version": version, "items": page_items, "repeats": sorted(repeats)}
    if template.count("/*__DATA__*/") != 1:
        raise SystemExit("template needs exactly one /*__DATA__*/ placeholder")
    html = template.replace("/*__DATA__*/", json.dumps(data, separators=(",", ":")))
    (study / "annotate.html").write_text(html, encoding="utf-8")
    manifest = {"version": version, "annotate_html_sha256": hashlib.sha256(html.encode("utf-8")).hexdigest(),
                "items": len(items), "practice": sum(it["practice"] for it in items), "repeats": sorted(repeats),
                "screens_per_annotator": len(items) + len(repeats), "image_sha256": image_sha}
    (study / "page_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"annotate.html: version {version}, {len(items)} items ({manifest['practice']} practice) + "
          f"{len(repeats)} repeats, {len(html) / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
