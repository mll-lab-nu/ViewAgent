"""Per-scene walkable camera positions from the released ViewSuite corpus (real ScanNet frame poses
and the targets derived from them): the SCANNET_WALK_POINTS input of the ScanNet corpus build.

    python examples/build_data_scannet/build_walk_points.py <ViewSuite-15K Habitat re-render> <out dir>

The input is the output of regen_viewsuite_habitat.py --stage base (its *_*.jsonl rows and pose_index_base.jsonl).

Output: <out>/<scene>.json {"positions": [[x,y,z],...]}"""
import json, glob, os, sys, collections, numpy as np
if len(sys.argv) != 3 or sys.argv[1] in ("-h", "--help"):
    sys.exit(__doc__)
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
pos = collections.defaultdict(list)
for f in glob.glob(f"{src}/*_*.jsonl"):
    if "pose_index" in f: continue
    for l in open(f):
        r = json.loads(l)
        for k, d in r["image_detail"].items():
            if k == "top_down_view": continue
            pos[r["scene_id"]].append(np.array(d["c2w_extrinsics"])[:3, 3])
for l in open(f"{src}/pose_index_base.jsonl"):
    r = json.loads(l); pos[r["scene_id"]].append(np.array(r["extrinsics_c2w"])[:3, 3])
n = []
for s, P in pos.items():
    P = np.unique(np.round(np.array(P), 3), axis=0)
    json.dump({"positions": P.tolist(), "source": "viewsuite15k camera positions"}, open(f"{out}/{s}.json", "w"))
    n.append(len(P))
print("scenes", len(n), "points/scene min/median/max", min(n), int(np.median(n)), max(n))
