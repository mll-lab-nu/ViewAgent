"""Per-model diagnostic on eval pools: navigation (reach) vs submission behaviour."""
import sys, statistics as st
from pathlib import Path
from view_agent.train.graphrl.sft_gen._common.pool import read_pool
from view_agent.train.graphrl.sft_gen._common.nav import within_threshold, unified_distance, poses_close

def main() -> None:
    def band(n): return "short" if n <= 3 else ("medium" if n <= 6 else "long")   # by gt plan length (dataset letters)
    print(f"{'model':20s} {'eps':>4} {'pass@1':>7} {'reach@1':>8} {'submit':>7} {'sub=hist':>8} {'sub@reach':>9} {'d_sub':>6} {'d_min':>6} {'d_init':>6} {'turns':>5}  pass@1 by band s/m/l")
    for name in sys.argv[1:]:
        eps = list(read_pool(Path(name)))
        if not eps: continue
        succ = reach = sub = sub_hist = sub_at_reach = 0
        d_sub, d_min, d_init, turns = [], [], [], []
        bands = {b: [0, 0] for b in ("short", "medium", "long")}
        for e in eps:
            visited = [e.init_pose] + [t.pose_after for t in e.turns if t.pose_after is not None]
            reached = any(within_threshold(p, e.target_pose) for p in visited)
            reach += reached; succ += e.success; turns.append(len(e.turns))
            d_init.append(unified_distance(e.init_pose, e.target_pose)); d_min.append(min(unified_distance(p, e.target_pose) for p in visited))
            b = band(len(e.gt_action_seq)); bands[b][0] += 1; bands[b][1] += e.success
            s = next((t.submit for t in e.turns if t.submit is not None), None)
            if s is not None:
                sub += 1; d_sub.append(unified_distance(s, e.target_pose))
                sub_hist += any(poses_close(s, p) for p in visited)
                sub_at_reach += within_threshold(s, e.target_pose)
        n = len(eps)
        bs = "/".join(f"{v[1]/v[0]:.1%}" if v[0] else "-" for v in bands.values())
        print(f"{Path(name).stem:20s} {n:4d} {succ/n:7.2%} {reach/n:8.2%} {sub/n:7.1%} {sub_hist/max(1,sub):8.1%} {sub_at_reach/max(1,sub):9.1%} {st.median(d_sub) if d_sub else float('nan'):6.1f} {st.median(d_min):6.1f} {st.median(d_init):6.1f} {st.mean(turns):5.2f}  {bs}")
    print("sub=hist: submitted pose equals a visited pose; sub@reach: submitted pose within threshold; d_*: median unified distance to target (submitted / closest visited / initial)")



if __name__ == "__main__":
    main()
