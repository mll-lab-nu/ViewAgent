"""Re-weight an SFT dataset by repeating rows: e.g. the submit turn of every ``reach`` demo.

    python -m view_agent.train.graphrl.sft_gen.relabel.reweight --src exps/sft/her_nemi_graph_sft_e3_k1536 \
        --out exps/sft/her_nemi_graph_sw_sft_e3_k1536 --name her_nemi_graph_sw_sft_e3 --submit-copies 3 [--kinds reach]

The all-reach run showed the failure mode: the policy learns to walk to the goal but almost never
submits (1.9% of episodes), because a reach demo's submit turn is one row among T+1. Repeating the
submit rows raises its share of the loss without changing the trajectories. Rows are copied from
``sft.json`` (which carries the per-row meta); images.txt / dataset_info.json are rewritten.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--submit-copies", type=int, default=3, help="total copies of each submit row of the selected kinds")
    ap.add_argument("--kinds", default="reach", help="comma-separated demo kinds whose submit rows are repeated (reach, near)")
    ap.add_argument("--root", default=".")
    args = ap.parse_args()
    src, out, root = Path(args.src), Path(args.out), Path(args.root).resolve()
    kinds = set(args.kinds.split(","))
    rows = json.loads((src / "sft.json").read_text(encoding="utf-8"))
    info = json.loads((src / "dataset_info.json").read_text(encoding="utf-8"))
    src_name = next(iter(info))
    records = json.loads((src / info[src_name]["file_name"]).read_text(encoding="utf-8"))
    assert len(records) == len(rows), "sft.json and the sharegpt file must align row by row"
    out_rows, out_recs, copied = [], [], Counter()
    for r, rec in zip(rows, records):
        m = r["meta"]
        is_submit = m["turn"] == m["T"] + 1
        n = args.submit_copies if (is_submit and m.get("kind") in kinds) else 1
        for _ in range(n):
            out_rows.append(r); out_recs.append(rec)
        if n > 1:
            copied[m.get("kind")] += n - 1
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(out_recs, ensure_ascii=False), encoding="utf-8")
    (out / "dataset_info.json").write_text(json.dumps({args.name: {**info[src_name], "file_name": f"{args.name}.json"}}, indent=2), encoding="utf-8")
    (out / "sft.json").write_text(json.dumps(out_rows, ensure_ascii=False), encoding="utf-8")
    imgs = sorted({im for rec in out_recs for im in rec["images"]})
    (out / "images.txt").write_text("\n".join(imgs) + "\n", encoding="utf-8")
    for f in ("demos.json", "rewrites.jsonl"):
        if (src / f).is_file():
            shutil.copyfile(src / f, out / f)
    stats = json.loads((src / "stats.json").read_text(encoding="utf-8")) if (src / "stats.json").is_file() else {}
    stats.update({"name": args.name, "reweighted_from": str(src), "submit_copies": args.submit_copies, "kinds": sorted(kinds),
                  "rows_src": len(rows), "rows": len(out_rows), "extra_rows_by_kind": dict(copied)})
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"{out}: {len(out_rows)} rows (from {len(rows)}), extra submit rows {dict(copied)}")


if __name__ == "__main__":
    main()
