"""Fixed 100-pair IVP dev subset for VGD checkpoint selection on Habitat-GS (same rule as
view_agent/train/graphrl/vgd/configs/scannet_dev100.json: random.Random(0).shuffle(range(n)); first 100; sorted by row
index). The committed result is view_agent/train/graphrl/vgd/configs/habitat_gs_dev100.json.

    python examples/build_data_habitat_gs/make_dev100.py <corpus>/interactive_view_planning_dev.jsonl <out.json>
"""
import collections
import json
import random
import sys

if len(sys.argv) != 3 or sys.argv[1] in ("-h", "--help"):
    sys.exit(__doc__)
src, out = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(src) if l.strip()]
order = list(range(len(rows)))
random.Random(0).shuffle(order)
idx = sorted(order[:100])
sel = [rows[i] for i in idx]
lens = [len(r["meta"]["gt_action_seq_letters"]) for r in sel]
fam = collections.Counter("interior" if r["scene_id"].startswith("interior_") else "sceneNN" for r in sel)
json.dump({
    "name": "habitat_gs_ivp_dev100",
    "purpose": "fixed IVP dev subset for RL checkpoint selection (App. C.7: 100 pairs), Habitat-GS",
    "source": "habitat_gs/interactive_view_planning_dev.jsonl", "source_rows": len(rows),
    "selection": f"random.Random(0).shuffle(list(range({len(rows)}))); first 100; sorted by row index",
    "seed": 0, "n": len(idx), "scenes": len({r['scene_id'] for r in sel}), "families": dict(fam),
    "short_le5": sum(n <= 5 for n in lens), "long_ge6": sum(n >= 6 for n in lens),
    "row_indices": idx, "sample_ids": [r["sample_id"] for r in sel],
}, open(out, "w"), indent=1)
print(f"{out}: {len(idx)} of {len(rows)} rows, {len({r['scene_id'] for r in sel})} scenes, {dict(fam)}, "
      f"S/L {sum(n <= 5 for n in lens)}/{sum(n >= 6 for n in lens)}")
