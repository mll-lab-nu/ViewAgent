"""Merge two builder outputs (same LLaMA-Factory layout) into one dataset.

    python -m view_agent.train.graphrl.sft_gen.mix --name her_final_filtered_b602020_graph \
        --parts exps/sft/own_half exps/sft/sibling_half --out exps/sft/her_final_filtered_b602020_graph_k1024

Rows are concatenated in part order and the sharegpt file, dataset_info.json, sft.json
(viewer form), images.txt and a stats.json with per-part counts are written.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _read_lf(part: Path) -> tuple[str, list[dict]]:
    info = json.loads((part / "dataset_info.json").read_text(encoding="utf-8"))
    name = next(iter(info))
    return name, json.loads((part / info[name]["file_name"]).read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--parts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records, sft_rows, stats = [], [], {"name": args.name, "parts": {}}
    for p in map(Path, args.parts):
        pname, recs = _read_lf(p)
        rows = json.loads((p / "sft.json").read_text(encoding="utf-8"))
        pstats = json.loads((p / "stats.json").read_text(encoding="utf-8")) if (p / "stats.json").is_file() else {}
        records.extend(recs)
        sft_rows.extend(rows)
        stats["parts"][str(p)] = {"dataset": pname, "rows": len(recs), "demos": pstats.get("chosen"),
                                  "bands": pstats.get("bands"), "s_hist": pstats.get("s_hist")}
    (out / f"{args.name}.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    (out / "dataset_info.json").write_text(json.dumps({args.name: {
        "file_name": f"{args.name}.json", "formatting": "sharegpt",
        "columns": {"messages": "messages", "images": "images"},
        "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user",
                 "assistant_tag": "assistant", "system_tag": "system"},
    }}, indent=2), encoding="utf-8")
    (out / "sft.json").write_text(json.dumps(sft_rows, ensure_ascii=False), encoding="utf-8")
    imgs = sorted({im for r in records for im in r["images"]})
    (out / "images.txt").write_text("\n".join(imgs) + "\n", encoding="utf-8")
    stats.update({"rows": len(records), "demos": sum((v["demos"] or 0) for v in stats["parts"].values()),
                  "distinct_images": len(imgs)})
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
