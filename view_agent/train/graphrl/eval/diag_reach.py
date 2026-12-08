import sys, collections
from pathlib import Path
from view_agent.train.graphrl.sft_gen._common.pool import read_pool
from view_agent.train.graphrl.sft_gen._common.nav import within_threshold

def main() -> None:
    print(f"{'model':20s} {'eps':>5} {'reached':>7} | among reached: {'submitted':>9} {'sub_in_thr':>10} {'success':>8}  gap(sub_turn-first_reach_turn)  | first-reach-turn hist")
    for name in sys.argv[1:]:
        eps = list(read_pool(Path(name))); R = []
        for e in eps:
            vis = [(0, e.init_pose)] + [(t.turn, t.pose_after) for t in e.turns if t.pose_after is not None]
            hit = [k for k, p in vis if within_threshold(p, e.target_pose)]
            if not hit: continue
            st = next((t for t in e.turns if t.submit is not None), None)
            R.append((min(hit), st.turn if st else None, bool(st and within_threshold(st.submit, e.target_pose)), e.success))
        sub = sum(1 for r in R if r[1] is not None); sar = sum(r[2] for r in R); suc = sum(r[3] for r in R)
        g = collections.Counter(r[1] - r[0] for r in R if r[1] is not None); h = collections.Counter(r[0] for r in R)
        print(f"{Path(name).stem:20s} {len(eps):5d} {len(R):7d} | {sub:9d} {sar:10d} {suc:8d}  {dict(sorted(g.items()))}  | {dict(sorted(h.items()))}")



if __name__ == "__main__":
    main()
