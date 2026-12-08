"""Data-parallel helpers of eval_data_parallel.sh: split the test rows over S evaluators, merge their dumps, audit them.

    python examples/eval_checkpoint/data_parallel_shards.py plan  --config CFG --corpus ROOT --shards S --shard K [--limit N]
        one override per line for evaluator K: envs.<i>.n_envs=<n> and envs.<i>.seed_list=[...] for every env of CFG.
        Seeds 1..N_i (N_i = rows of the env's jsonl, or the first --limit) go round-robin: evaluator K gets the seeds s
        with (s - 1) % S == K. The env reads row s % N_i, so the union over K is exactly the single-process run's
        `seed: [1, N, 1]` (every row once); only the order and the batching across servers differ.
    python examples/eval_checkpoint/data_parallel_shards.py merge OUT --config CFG --corpus ROOT --model NAME [--limit N]
        hard-link every finished episode of OUT/shards/s*/tag_*/ into OUT/rollouts/tag_*/ (shards stay intact, so a rerun
        resumes them), write each tag's summary.json with VAGEN's own writer (filtered on the served model NAME), check
        that every tag has each expected seed exactly once with no error rollouts, and write OUT/audit_summary.json with
        the counts of the base-model evaluation audit: finish reasons, turn histogram, env/render and runtime
        errors, episodes with an invalid (format-error) response, IVP episodes that exhausted the turn budget.
        Exit 1 if coverage is incomplete.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml

NORMAL = {"done", "max_turns", "no_room"}
ERRORS = {"error", "setup_error", "empty_generation", "env_error"}


def env_specs(config: str, corpus: str) -> list[dict]:
    cfg = yaml.safe_load(open(config))
    out = []
    for i, e in enumerate(cfg["envs"]):
        jsonl = e["config"]["jsonl_path"].replace("${corpus}", corpus)
        n = sum(1 for line in open(jsonl, encoding="utf-8") if line.strip())
        out.append({"index": i, "tag": f"tag_{e['tag_id']}", "jsonl": jsonl, "rows": n, "max_turns": e.get("max_turns")})
    return out


def seeds_for(rows: int, limit: int | None) -> list[int]:
    return list(range(1, (min(limit, rows) if limit else rows) + 1))


def cmd_plan(a: argparse.Namespace) -> int:
    for spec in env_specs(a.config, a.corpus):
        mine = [s for s in seeds_for(spec["rows"], a.limit) if (s - 1) % a.shards == a.shard]
        if not mine:
            raise SystemExit(f"shard {a.shard} of {a.shards} gets no seed of {spec['tag']}: use --limit >= {a.shards}")
        print(f"envs.{spec['index']}.n_envs={len(mine)}")
        print(f"envs.{spec['index']}.seed_list=[{','.join(map(str, mine))}]")
    return 0


def _invalid_turns(infos: list[dict]) -> list[dict]:
    # an invalid turn as the base-model evaluation audit defines it
    return [i for i in infos[1:] if i.get("format_correct") is False or i.get("error")
            or ("format_reward" in i and i["format_reward"] == 0)]


def cmd_merge(a: argparse.Namespace) -> int:
    from vagen.evaluation.summary import write_rollouts_summary_from_dump

    out = Path(a.out)
    merged = out / "rollouts"
    ok = True
    audit: dict = {}
    for spec in env_specs(a.config, a.corpus):
        tag = spec["tag"]
        dst = merged / tag
        if dst.exists():
            shutil.rmtree(dst)          # rebuilt from the shards every time
        dst.mkdir(parents=True)
        for shard in sorted(out.glob("shards/s*")):
            src = shard / tag
            if not src.is_dir():
                continue
            for ep in sorted(src.iterdir()):
                if ep.is_dir() and (ep / "metrics.json").is_file():
                    shutil.copytree(ep, dst / ep.name, copy_function=os.link)
        write_rollouts_summary_from_dump(dump_dir=str(dst), filename="summary.json", model=a.model)
        eps = json.loads((dst / "summary.json").read_text()).get("episodes") or []
        records = [json.loads(p.read_text()) for p in dst.glob("*/metrics.json")]
        records = [m for m in records if str(m.get("model") or "") == a.model]
        want = set(seeds_for(spec["rows"], a.limit))
        seeds = Counter(e.get("seed") for e in eps)
        missing, extra, dup = sorted(want - set(seeds)), sorted(set(seeds) - want), sorted(s for s, c in seeds.items() if c > 1)
        env_err, run_err, invalid, invalid_turns = [], [], [], Counter()
        for m in records:
            infos = m.get("infos") or []
            if m.get("finish_reason") == "env_error" or any(i.get("env_error") for i in infos):
                env_err.append(m.get("rollout_id"))
            if m.get("error_details") or m.get("finish_reason") in ERRORS - {"env_error"}:
                run_err.append({"rollout_id": m.get("rollout_id"), "finish_reason": m.get("finish_reason")})
            bad = _invalid_turns(infos)
            if bad:
                invalid.append(m.get("rollout_id"))
                invalid_turns["turns"] += len(bad)
        turns = Counter(int(e.get("num_turns") or 0) for e in eps)
        reasons = Counter(e.get("finish_reason") for e in eps)
        audit[tag] = {
            "n": len(eps), "expected": len(want), "missing_seeds": missing[:50], "n_missing": len(missing),
            "unexpected_seeds": extra[:50], "duplicate_seeds": dup[:50],
            "successes": sum(bool(e.get("success")) for e in eps),
            "finish_reason_hist": dict(reasons), "num_turns_hist": {str(k): v for k, v in sorted(turns.items())},
            "num_turns_max": max(turns) if turns else 0,
            "avg_turns": (sum(k * v for k, v in turns.items()) / len(eps)) if eps else 0.0,
            "exhausted_turn_budget": reasons.get("max_turns", 0),
            "env_render_error_episodes": len(env_err), "runtime_error_episodes": len(run_err),
            "runtime_errors": run_err[:20], "invalid_response_episodes": len(invalid),
            "invalid_response_turns": invalid_turns["turns"],
        }
        if missing or extra or dup or run_err or len(eps) != len(want):
            ok = False
            print(f"[data_parallel_shards] {tag}: {len(eps)}/{len(want)} episodes, missing {len(missing)}, unexpected {len(extra)}, "
                  f"duplicate {len(dup)}, runtime errors {len(run_err)}", file=sys.stderr)
        else:
            print(f"[data_parallel_shards] {tag}: {len(eps)}/{len(want)} episodes, {audit[tag]['successes']} successes, "
                  f"invalid-response episodes {len(invalid)}, exhausted budget {reasons.get('max_turns', 0)}, "
                  f"env/render errors {len(env_err)}")
    (out / "audit_summary.json").write_text(json.dumps(audit, indent=2))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--config", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--shards", type=int, required=True)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--limit", type=int, default=None)
    m = sub.add_parser("merge")
    m.add_argument("out")
    m.add_argument("--config", required=True)
    m.add_argument("--corpus", required=True)
    m.add_argument("--model", required=True)
    m.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.cmd == "plan":
        return cmd_plan(a)
    return cmd_merge(a)


if __name__ == "__main__":
    sys.exit(main())
