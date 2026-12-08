"""pass@1 / pass@8 by band straight from eval dumps (metrics.json), both verdicts.

The strict column recomputes success from the stored errors (error < tolerance); the
inclusive column is whatever metrics.json says (the old <= verdict before rescore_strict,
identical to strict after it).

    python -m view_agent.train.graphrl.eval.pass_at_k base her_final    # exps/collect/eval_pass8_<name>
"""
import json, glob, collections, sys

def main() -> None:
    rows=[json.loads(l) for l in open("data/viewagent15k_scannet/interactive_view_planning_eval.jsonl")]
    N=560
    def band(d): return "short" if d<3.5 else ("medium" if d<=6.0 else "long")
    print(f"{'model':20s} {'eps':>5} {'p@1 incl':>8} {'p@1 strict':>10} | {'prompts8':>8} {'p@8 incl':>8} {'p@8 strict':>10}  strict p@8 short/medium/long (n)")
    for n in sys.argv[1:]:
        by=collections.defaultdict(list)
        for f in glob.glob(f"exps/collect/eval_pass8_{n}/scannet/tag_scannet_ivp_train/*/metrics.json"):
            try: m=json.load(open(f))
            except Exception: continue
            ans=next((i for i in m.get("infos",[]) if isinstance(i,dict) and "pos_err_m" in i),None)
            incl=bool(m.get("success")); strict=bool(ans and ans["pos_err_m"]<ans["pos_threshold_m"]-1e-6 and ans["ang_err_deg"]<ans["ang_threshold_deg"]-1e-6)
            by[m["seed"]%N].append((incl,strict))
        eps=[e for v in by.values() for e in v]
        full={k:v for k,v in by.items() if len(v)>=8}
        p8i=sum(any(e[0] for e in v) for v in full.values()); p8s=sum(any(e[1] for e in v) for v in full.values())
        bb=collections.defaultdict(lambda:[0,0])
        for k,v in full.items(): b=band(rows[k]["view_distance"]); bb[b][0]+=1; bb[b][1]+=any(e[1] for e in v)
        bs=" / ".join(f"{bb[b][1]/bb[b][0]:.1%}({bb[b][0]})" if bb[b][0] else "-" for b in ("short","medium","long"))
        print(f"{n:20s} {len(eps):5d} {sum(e[0] for e in eps)/len(eps):8.2%} {sum(e[1] for e in eps)/len(eps):10.2%} | {len(full):8d} {p8i/max(1,len(full)):8.1%} {p8s/max(1,len(full)):10.1%}  {bs}")



if __name__ == "__main__":
    main()
