"""Draw the rollouts of the threshold-calibration study and render what the annotators compare.

    python examples/build_data_scannet/threshold_calibration/sample.py \
        --dump gemini-3.1-pro=<eval dump dir> --dump gpt-5.1=<eval dump dir> \
        --corpus data/scannet --render_url http://127.0.0.1:10100 --out <study dir>

Paper App. A.4: test-split IVP rollouts of frontier models, about half passing and half failing the
0.5 m / 30 deg criterion; each rollout's submitted pose is rendered with the evaluation renderer and
intrinsics and shown next to the ground-truth target view; an annotator says whether the two depict the
same place. Here:

- per model `--per_model` rollouts (default 50): half from its successes, half from its failures; with
  `--fail_near_frac` f (default 0.5) a fraction f of the failures comes from near misses (position error
  <= 1 m and rotation error <= 90 deg, inside the loosest threshold of the sweep) and the rest from larger
  errors (f < 0: failures drawn uniformly). Episodes without a submitted pose are not eligible; no test
  pair appears twice in the study;
- `--practice` (4) more rollouts from other test pairs for the annotators' warm-up (not analysed);
- every submitted pose is parsed from the episode's last reply the way the environment parses it and must
  reproduce the logged position / rotation errors (1e-6), else the script stops;
- the submitted view is rendered by the ScanNet render service (one request at a time) at 256 x 256 with
  the calibration intrinsics x 0.5, i.e. what the environment would have shown at that pose; the target
  image is the corpus's stored target view. `--check_targets` (5) targets are also rendered at their
  stored pose and must equal the stored image bit for bit (same renderer and intrinsics as evaluation).

Output in --out: images/<item>_target.png, images/<item>_answer.png, items.json (what the page shows: item
ids, image files, practice flag; nothing about models, errors or outcomes) and key.json (per item: model,
episode, test pair, both poses, errors, criterion outcome, stratum).
"""
import argparse
import glob
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from view_agent.envs._common.geometry import (
    c2w_extrinsic_to_se3, c2w_se3_to_extrinsic, geodesic_angle_deg, parse_get_view_arg_deg,
)
from view_agent.envs.scannet._common.pose_utils import default_intrinsics

ANSWER_RE = re.compile(r"answer\(([^()]*)\)")
GUARD = 1e-6


def episodes(model: str, dump_dir: str, rows: list) -> list:
    """Every episode of one model's IVP test dump with a submitted pose, errors re-derived."""
    out = []
    for path in sorted(glob.glob(os.path.join(dump_dir, "*", "metrics.json"))):
        m = json.load(open(path))
        first, last = m["infos"][0], m["infos"][-1]
        if last.get("pos_err_m") is None:
            continue
        texts = json.load(open(os.path.join(os.path.dirname(path), "assistant_texts.json")))
        found = ANSWER_RE.findall(texts[-1]) if texts else []
        pose6 = parse_get_view_arg_deg(found[-1]) if found else None
        if pose6 is None:
            raise SystemExit(f"{path}: logged errors but no parsable answer in the last reply")
        row = rows[int(first["jsonl_idx"])]
        if row["sample_id"] != first["sample_id"]:
            raise SystemExit(f"{path}: test row {first['jsonl_idx']} is {row['sample_id']}, not {first['sample_id']}")
        target6 = c2w_extrinsic_to_se3(np.asarray(row["image_detail"]["target_view"]["c2w_extrinsics"]), degrees=True)
        pos = float(np.linalg.norm(np.asarray(pose6[:3]) - target6[:3]))
        ang = float(geodesic_angle_deg(np.asarray(pose6[3:]), target6[3:]))
        if abs(pos - last["pos_err_m"]) > 1e-6 or abs(ang - last["ang_err_deg"]) > 1e-6:
            raise SystemExit(f"{path}: re-derived errors {pos:.6f} m / {ang:.6f} deg differ from the logged "
                             f"{last['pos_err_m']:.6f} / {last['ang_err_deg']:.6f}")
        success = pos <= 0.5 + GUARD and ang <= 30.0 + GUARD
        if success != bool(m["success"]):
            raise SystemExit(f"{path}: criterion gives {success}, the episode logged {m['success']}")
        near = pos <= 1.0 + GUARD and ang <= 90.0 + GUARD
        out.append({"model": model, "rollout_id": m.get("rollout_id"), "jsonl_idx": int(first["jsonl_idx"]),
                    "sample_id": row["sample_id"], "scene_id": row["scene_id"], "answer_pose6": list(map(float, pose6)),
                    "target_pose6": [float(x) for x in target6], "pos_err_m": pos, "ang_err_deg": ang,
                    "passes_0.5m_30deg": success,
                    "stratum": "pass" if success else ("near_miss" if near else "far_miss"),
                    "target_path": row["image_detail"]["target_view"]["path"],
                    "target_c2w": row["image_detail"]["target_view"]["c2w_extrinsics"]})
    return out


def render(client, url: str, scene: str, K: np.ndarray, c2w: np.ndarray) -> Image.Image:
    from view_agent.envs._common.service.multipart import decode_multipart
    meta = {"scene_id": scene, "tasks": [{"mode": "cam_param", "intrinsics": K.tolist(), "extrinsics": c2w.tolist(),
                                          "size": [256, 256]}]}
    for attempt in range(3):
        r = client.post(f"{url}/render", data={"meta": json.dumps(meta)}, timeout=120)
        if r.status_code == 200 and r.headers.get("content-type", "").startswith("multipart/"):
            _, imgs = decode_multipart(r.headers["content-type"], r.content)
            if len(imgs) == 1:
                return imgs[0].convert("RGB")
        time.sleep(5 * (attempt + 1))
    raise SystemExit(f"render failed for {scene}: HTTP {r.status_code}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", action="append", required=True, metavar="MODEL=DIR",
                    help="a model's IVP test dump (one sub-directory per episode with metrics.json)")
    ap.add_argument("--corpus", required=True, help="corpus whose IVP test file the dumps were run on")
    ap.add_argument("--render_url", default="http://127.0.0.1:10100")
    ap.add_argument("--per_model", type=int, default=50)
    ap.add_argument("--fail_near_frac", type=float, default=0.5)
    ap.add_argument("--practice", type=int, default=4)
    ap.add_argument("--check_targets", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"--out {out} is not empty")
    (out / "images").mkdir(parents=True)
    corpus = Path(args.corpus)
    rows = [json.loads(l) for l in open(corpus / "interactive_view_planning_test.jsonl") if l.strip()]
    rng = random.Random(args.seed)
    used, chosen = set(), []
    pools = {}
    for spec in args.dump:
        model, _, d = spec.partition("=")
        pools[model] = episodes(model, d, rows)
        counts = {s: sum(e["stratum"] == s for e in pools[model]) for s in ("pass", "near_miss", "far_miss")}
        print(f"{model}: {len(pools[model])} episodes with a submitted pose {counts}", flush=True)
    n_pass = args.per_model // 2
    n_fail = args.per_model - n_pass
    near_total = round(args.fail_near_frac * n_fail * len(pools)) if args.fail_near_frac >= 0 else None
    for i, (model, eps) in enumerate(pools.items()):
        if near_total is None:
            want = {"pass": n_pass, "fail": n_fail}
        else:   # split the near misses evenly over the models, the odd one to the first
            n_near = near_total // len(pools) + (1 if i < near_total % len(pools) else 0)
            want = {"pass": n_pass, "near_miss": n_near, "far_miss": n_fail - n_near}
        for stratum, n in want.items():
            cand = [e for e in eps if (e["stratum"] != "pass" if stratum == "fail" else e["stratum"] == stratum)]
            rng.shuffle(cand)
            picked = [e for e in cand if e["sample_id"] not in used][:n]
            if len(picked) < n:
                raise SystemExit(f"{model}: only {len(picked)} {stratum} episodes for {n}")
            used.update(e["sample_id"] for e in picked)
            chosen += picked
    practice = []
    rest = [e for eps in pools.values() for e in eps if e["sample_id"] not in used]
    rng.shuffle(rest)
    for stratum in ["pass", "near_miss", "far_miss", "far_miss"][:args.practice]:
        e = next(e for e in rest if e["stratum"] == stratum and e["sample_id"] not in used)
        used.add(e["sample_id"])
        practice.append(e)
    rng.shuffle(chosen)
    items = [dict(e, item=f"s{k:03d}", practice=False) for k, e in enumerate(chosen)]
    items += [dict(e, item=f"p{k:02d}", practice=True) for k, e in enumerate(practice)]

    import httpx
    K = default_intrinsics()[:3, :3].copy()
    K[:2, :] *= 0.5
    client = httpx.Client(verify=False)
    checks = []
    for k, it in enumerate(items):
        scene = it["scene_id"]
        img = render(client, args.render_url, scene, K, c2w_se3_to_extrinsic(np.asarray(it["answer_pose6"]), degrees=True))
        img.save(out / "images" / f"{it['item']}_answer.png")
        with Image.open(corpus / it["target_path"]) as t:
            target = t.convert("RGB")
        target.save(out / "images" / f"{it['item']}_target.png")
        if len(checks) < args.check_targets:
            again = render(client, args.render_url, scene, K, np.asarray(it["target_c2w"], dtype=np.float64))
            checks.append({"item": it["item"], "bit_identical": bool(np.array_equal(np.asarray(again), np.asarray(target)))})
        print(f"[{k + 1}/{len(items)}] {it['item']} {it['stratum']}", flush=True)
    if not all(c["bit_identical"] for c in checks):
        raise SystemExit(f"stored targets differ from the service's render: {checks}")
    for it in items:
        it.pop("target_c2w")
    key = {"seed": args.seed, "per_model": args.per_model, "fail_near_frac": args.fail_near_frac,
           "corpus_ivp_test": str((corpus / "interactive_view_planning_test.jsonl").resolve()),
           "render": {"url_host": "local ScanNet render service", "size": [256, 256], "K": K.tolist()},
           "target_render_check": checks, "items": items}
    (out / "key.json").write_text(json.dumps(key, indent=1) + "\n")
    shown = [{"item": it["item"], "practice": it["practice"], "target": f"images/{it['item']}_target.png",
              "answer": f"images/{it['item']}_answer.png"} for it in items]
    (out / "items.json").write_text(json.dumps(shown, indent=1) + "\n")
    strata = {}
    for it in items:
        if not it["practice"]:
            strata[f"{it['model']}:{it['stratum']}"] = strata.get(f"{it['model']}:{it['stratum']}", 0) + 1
    print(json.dumps({"study_items": sum(not it["practice"] for it in items), "practice": len(practice),
                      "strata": strata, "target_render_check": checks}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
