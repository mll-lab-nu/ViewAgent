"""One distillation round's SFT dataset, for every variant (the ablation switch).

    python -m view_agent.train.graphrl.vgd.sft_build --config <exp>/resolved_config.yaml \
        --iteration 0 --out <exp>/iter_000/sft_data

Variants (``variant`` in the config):
  graph          the persistent merged graph built from the policy's RL rollouts (main)
  traj_relabel   no-graph relabel: the same samplers on per-trajectory chains (no merging),
                 same per-scene counts and auxiliary tasks
  random_graph   the merged graph built from random-action exploration episodes
  success_only   the main recipe on successful RL episodes only: the graph is built from them
                 (``<exp>/graph_success``) for the two auxiliary tasks, and the planning demos
                 are the successful episodes with their original targets, rendered through
                 the env like every planning demo (``sft_data.generate_success_planning``),
                 at most ``planning.per_scene`` per scene
  ground_truth   the SFT -> RL baseline: one planning demonstration per training pair, its
                 ground-truth action sequence run by the training env (``ground_truth_demos``);
                 no graph, no auxiliary tasks
Supervision (``distill.generators``): any of ``planning``, ``view_diff``, ``view_diff_mcq``, and
(extensions beyond the paper, off by default) ``action_dist``, ``action_dist_mcq``, ``arrival``. The
datasets are concatenated (every name in dataset_info.json goes to LLaMA-Factory, no mixing weights).

Every variant reads the graph root the controller maintains for it (``<exp>/graph``,
``graph_chain`` or ``graph_success``); ``success_only`` also reads the trajectory dirs.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from view_agent.train.graphrl.vgd.conversation import (
    DEFAULT_ENV_CLASS, ConversationBuilder, EnvFactory, EnvRenderer, ResponseStyle, SceneIndex,
)
from view_agent.train.graphrl.vgd.graph import ViewGraph
from view_agent.train.graphrl.vgd.replay import Replayer, edge_validity, path_validity
from view_agent.train.graphrl.vgd.images import FilterCache, FilterConfig
from view_agent.train.graphrl.vgd.sft_data import (
    DATASET_NAMES, ActionDistConfig, ArrivalBuilder, ArrivalConfig, LFDatasetWriter, PlanningConfig, ViewDiffConfig, _cfg,
    generate_action_dist, generate_arrival, generate_planning, generate_success_planning, generate_view_diff,
)
from view_agent.train.graphrl.vgd.trajectories import iter_records

VARIANTS = ("graph", "traj_relabel", "random_graph", "success_only", "ground_truth")


def build_sft_dataset(cfg: Dict[str, Any], iteration: int, out_dir: Path, graph_root: Optional[Path] = None,
                      traj_dirs: Sequence[Path] = (), work_dir: Optional[Path] = None) -> Dict[str, Any]:
    t0 = time.time()
    variant = cfg.get("variant", "graph")
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    if variant == "ground_truth":
        from view_agent.train.graphrl.vgd.ground_truth_demos import build_ground_truth_dataset

        return build_ground_truth_dataset(cfg, Path(out_dir), work_dir=work_dir)
    dist = cfg.get("distill") or {}
    gens: List[str] = list(dist.get("generators") or ["planning", "view_diff", "view_diff_mcq"])
    unknown = [g for g in gens if g not in DATASET_NAMES]
    if unknown:
        raise ValueError(f"distill.generators: unknown {unknown}; known: {sorted(DATASET_NAMES)}")
    seed = int(dist.get("seed", 42)) + 1000 * int(iteration)
    rng = random.Random(seed)
    env_cfg = dict((cfg.get("env") or {}).get("config") or {})
    env_class = (cfg.get("env") or {}).get("class", DEFAULT_ENV_CLASS)
    image_size = env_cfg.get("image_size", [256, 256])
    out_dir = Path(out_dir)
    work_dir = Path(work_dir or out_dir.parent / f"{out_dir.name}_work")
    writer = LFDatasetWriter(out_dir, image_size)
    stats: Dict[str, Any] = {"variant": variant, "iteration": iteration, "seed": seed, "generators": gens}

    if graph_root is None:
        raise ValueError("graph variants need graph_root")
    graph = ViewGraph.load(Path(graph_root))
    stats["graph"] = {k: v for k, v in graph.stats().items() if k != "counters"}
    data = cfg.get("data") or {}
    jsonls = [data["train_jsonl"]] + list(data.get("extra_scene_jsonls") or [])
    scenes = SceneIndex(jsonls, data.get("dataset_root"))
    factory = EnvFactory(env_class, env_cfg)
    style = ResponseStyle(think=str(dist.get("think", "template")))

    replayer: Optional[Replayer] = None
    if "planning" in gens or "action_dist" in gens or "action_dist_mcq" in gens or "arrival" in gens:
        renv = factory.make(_dummy(work_dir))
        # Scene steps come from the graph (path_exactness / edge_validity bind them); the
        # within-threshold check follows the env's tolerance rule (Habitat-GS: one step).
        replayer = Replayer(renv, scene_step_t=graph.cfg.scene_step_t,
                            tol_steps=1.0 if getattr(renv, "tol_scale_with_step", False) else None)
    if "planning" in gens:
        pcfg = _cfg(PlanningConfig, dist.get("planning"))
        builder = ConversationBuilder(factory, scenes, work_dir / "rows", style)
        if variant == "success_only":
            filt = FilterCache(FilterConfig.from_dict((dist.get("graph") or {}).get("filter")))
            records = (r for d in traj_dirs for r in iter_records(Path(d)))
            res = generate_success_planning(records, scenes, builder, pcfg, rng, filt=filt)
        else:
            renderer = None
            if pcfg.inexact == "render":
                renderer = EnvRenderer(env_class, env_cfg, work_dir=work_dir / "_render",
                                       client_url=data.get("client_url"), scenes=scenes)
            res = generate_planning(graph, scenes, replayer, builder, pcfg, rng, renderer=renderer,
                                    render_dir=out_dir / "images" / "_rendered_src")
        for c in res.conversations:
            writer.add(DATASET_NAMES["planning"], c)
        stats["planning"] = dict(res.stats)
        stats["planning"]["edge_validity"] = edge_validity(graph, replayer) if dist.get("edge_validity", True) else None
    for name in ("view_diff", "view_diff_mcq"):
        if name not in gens:
            continue
        vcfg = _cfg(ViewDiffConfig, dist.get(name) or dist.get("view_diff"))
        convs, st = generate_view_diff(graph, scenes, vcfg, name == "view_diff_mcq", rng)
        for c in convs:
            writer.add(DATASET_NAMES[name], c)
        stats[name] = dict(st)
    for name in ("action_dist", "action_dist_mcq"):      # extension beyond the paper (off by default)
        if name not in gens:
            continue
        # only scenes of the training rows (the graph holds nothing else; extra_scene_jsonls are not training rows)
        train_scenes = set(SceneIndex([data["train_jsonl"]], data.get("dataset_root")).scenes)
        acfg = _cfg(ActionDistConfig, dist.get(name) or dist.get("action_dist"))
        think = str(acfg.think or dist.get("think", "template"))
        # its own seeded stream: the paper-recipe datasets above stay identical with or without it
        convs, st = generate_action_dist(graph, scenes, replayer, acfg, name == "action_dist_mcq",
                                         random.Random(f"{seed}:{name}"), think=think, only_scenes=train_scenes)
        for c in convs:
            writer.add(DATASET_NAMES[name], c)
        stats[name] = dict(st)
    if "arrival" in gens:                                 # extension beyond the paper (off by default)
        if variant == "success_only":
            raise ValueError("arrival samples come from the graph walks of the graph variants, not success_only")
        renv = replayer.env                               # the training env's own success rule
        if renv.tol_per_action_len or getattr(renv, "tol_scale_with_step", False) or not renv.success_inclusive:
            raise ValueError("arrival needs the env's fixed, inclusive success tolerance (protocol paper); "
                             f"got per-length {renv.tol_per_action_len!r}, per-step {getattr(renv, 'tol_scale_with_step', None)}, "
                             f"inclusive {renv.success_inclusive}")
        slack = tuple(getattr(renv, "success_slack", (0.0, 0.0)))   # the env's region: thresholds + success_slack
        tol = (float(renv.tol_trans_l2_m) + slack[0], float(renv.tol_rot_l2_deg) + slack[1])
        train_scenes = set(SceneIndex([data["train_jsonl"]], data.get("dataset_root")).scenes)
        arcfg = _cfg(ArrivalConfig, dist.get("arrival"))
        think = str(arcfg.think or dist.get("think", "template"))
        abuilder = ArrivalBuilder(factory, scenes, work_dir / "arrival_rows", ResponseStyle(think=think))
        # its own seeded stream: the datasets above stay identical with or without it
        convs, st = generate_arrival(graph, scenes, replayer, abuilder, arcfg, random.Random(f"{seed}:arrival"),
                                     only_scenes=train_scenes, tol=tol)
        for c in convs:
            writer.add(DATASET_NAMES["arrival"], c)
        stats["arrival"] = {**dict(st), "tol": list(tol), "success_slack": list(slack), "config": vars(arcfg)}
    stats.update(writer.write(stats))
    stats["seconds"] = round(time.time() - t0, 1)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=1, default=str))
    return stats


def _dummy(work_dir: Path) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    p = work_dir / "_dummy.jsonl"
    if not p.is_file():
        p.write_text(json.dumps({"scene_id": "dummy", "image_detail": {}}) + "\n")
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="resolved experiment config (yaml/json)")
    ap.add_argument("--iteration", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--graph", default=None, help="graph root (graph variants)")
    ap.add_argument("--traj", action="append", default=[], help="trajectory dirs (success_only planning demos)")
    args = ap.parse_args()
    import yaml

    cfg = yaml.safe_load(Path(args.config).read_text())
    st = build_sft_dataset(cfg, args.iteration, Path(args.out), Path(args.graph) if args.graph else None,
                           [Path(t) for t in args.traj])
    print(json.dumps({k: st.get(k) for k in ("variant", "datasets", "images", "seconds")}, indent=1, default=str))


if __name__ == "__main__":
    main()
