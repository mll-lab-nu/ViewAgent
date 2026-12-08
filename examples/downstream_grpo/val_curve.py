"""Validation curve of a downstream GRPO run (run.sh in this directory) from its validation dumps.

    python3 val_curve.py <exp dir with final_rl/> [--json out.json]

Per validated step: accuracy on the held-out train slice (overall and per task: P2V seeds < offset <= V2P seeds),
format rate (reward > 0), mean reply length (characters of the output); plus the keeper's best step and any
early-stop request.
"""
import argparse
import json
import os
import sys


def score(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    by_seed = {}
    for r in rows:
        by_seed.setdefault(int(float(r.get("env_seed", -1))), r)
    seeds = sorted(by_seed)
    if not seeds:
        return None
    off = None
    big = [s for s in seeds if s >= 1_000_000]
    if big:                                     # V2P seeds are offset by 1000 x rows of the file
        off = min(big)
    out = {"n": len(seeds)}
    def agg(ss):
        rs = [by_seed[s] for s in ss]
        return {"n": len(rs), "acc": 100 * sum(float(r.get("traj_success") or 0) for r in rs) / len(rs),
                "format": 100 * sum(float(r.get("reward") or 0) > 0 for r in rs) / len(rs),
                "chars": sum(len(str(r.get("output") or "")) for r in rs) / len(rs)}
    out["all"] = agg(seeds)
    if off is not None:
        out["p2v"] = agg([s for s in seeds if s < off])
        out["v2p"] = agg([s for s in seeds if s >= off])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    st = os.path.join(a.exp, "final_rl")
    vdir = os.path.join(st, "validation")
    steps = sorted(int(f[:-6]) for f in os.listdir(vdir) if f.endswith(".jsonl") and f[:-6].isdigit()) if os.path.isdir(vdir) else []
    curve = {}
    for s in steps:
        sc = score(os.path.join(vdir, f"{s}.jsonl"))
        if sc:
            curve[s] = sc
    keeper = json.load(open(os.path.join(st, "keeper_state.json"))) if os.path.isfile(os.path.join(st, "keeper_state.json")) else {}
    early = json.load(open(os.path.join(st, "EARLY_STOP.json"))) if os.path.isfile(os.path.join(st, "EARLY_STOP.json")) else None
    tracker = os.path.join(st, "verl_checkpoints", "latest_checkpointed_iteration.txt")
    last = open(tracker).read().strip() if os.path.isfile(tracker) else None
    for s, sc in curve.items():
        parts = [f"all {sc['all']['acc']:.1f}"] + [f"{k} {sc[k]['acc']:.1f}" for k in ("p2v", "v2p") if k in sc]
        print(f"step {s:4d}: acc " + " / ".join(parts) + f" (n={sc['n']}), format {sc['all']['format']:.1f}%, "
              f"reply {sc['all']['chars']:.0f} chars")
    best = keeper.get("best")
    print(f"keeper best: {json.dumps({k: best.get(k) for k in ('step', 'success', 'reward', 'n')}) if best else None}; "
          f"last checkpoint step {last}; early stop {json.dumps(early) if early else None}")
    if a.json:
        json.dump({"curve": curve, "best": best, "last_checkpoint": last, "early_stop": early}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
