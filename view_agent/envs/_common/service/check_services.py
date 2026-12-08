"""Check that each corpus's render service can actually render.

``GET /health`` only says a process is listening. A service can answer it while
being unable to produce a single frame -- a worker pool started in an interpreter
without the renderer's dependencies, a backend that loses its GL context and
returns black images without raising, a scene root pointing somewhere empty. Each
of those has happened here, and each looked identical from the outside: healthy
service, and every IVP episode failing while the MCQ tasks, which only read stored
images, scored normally.

So this drives the same path an evaluation does -- the environment class resets an
episode, which renders through the service -- and then checks the frame against the
picture the dataset stores for that pose. A service that renders the wrong thing
(wrong intrinsics, wrong scene) correlates poorly with the stored view even though
it returns a perfectly valid PNG.

    python -m view_agent.envs._common.service.check_services
    python -m view_agent.envs._common.service.check_services --corpora scannet --probes 8

``--probes`` repeats the check so that a balancer in front of several replicas is
likely to route to each of them; one broken replica out of four otherwise shows up
as an intermittent failure much later.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

#: corpus -> (env class path, corpus directory, client-url file)
CORPORA: Dict[str, Tuple[str, str, str]] = {
    "scannet": ("view_agent.envs.scannet.scannet_ivp.env:ScanNetIVPStructured",
                "viewagent15k_scannet", "client_url.txt"),
    "ai2thor": ("view_agent.envs.ai2thor.ai2thor_ivp.env:Ai2ThorIVPStructured",
                "viewagent15k_ai2thor", "client_url_ai2thor.txt"),
    "habitat_gs": ("view_agent.envs.habitat_gs.habitat_gs_ivp.env:HabitatGSIVPStructured",
                   "viewagent15k_habitat_gs", "client_url_habitat_gs.txt"),
}
#: A frame this dark is the classic symptom of a renderer that lost its GL context.
BLACK_MEAN = 1.0
#: Rendering the initial pose again should reproduce the stored view; anything well
#: below this means the service is rendering something else.
MIN_CORRELATION = 0.9
#: One action to force a live render, then its inverse to return to the pose the
#: dataset stores a view for.
STEP_ACTION = "<answer>turn_left</answer>"
UNDO_ACTION = "<answer>turn_right</answer>"


def _load(path: str):
    module, _, name = path.partition(":")
    import importlib

    return getattr(importlib.import_module(module), name)


def grey(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L"), dtype=np.float64).ravel()


def correlation(a: Image.Image, b: Image.Image) -> Optional[float]:
    if a.size != b.size:
        b = b.resize(a.size)
    x, y = grey(a), grey(b)
    if x.std() < 1e-6 or y.std() < 1e-6:
        return None
    return float(np.corrcoef(x, y)[0, 1])


async def probe(corpus: str, root: Path, probes: int) -> List[str]:
    """Reset an episode `probes` times; return a line per problem found."""
    cls_path, data_dir, url_file = CORPORA[corpus]
    corpus_dir = root / "data" / data_dir
    jsonl = corpus_dir / "interactive_view_planning_test.jsonl"
    url_path = root / url_file
    problems: List[str] = []
    if not jsonl.is_file():
        return [f"{corpus}: no test jsonl at {jsonl}"]
    if not url_path.is_file():
        return [f"{corpus}: no service address at {url_path}"]

    rows = [json.loads(l) for l in jsonl.open()]
    cls = _load(cls_path)
    env = cls({"jsonl_path": str(jsonl), "dataset_root": str(corpus_dir),
               "client_url_file_path": str(url_path), "image_size": [512, 512],
               "format": "answer", "max_turns": 10, "max_actions_per_turn": 4})
    seen_black = 0
    scores: List[float] = []
    try:
        for i in range(probes):
            seed = i + 1
            try:
                obs, _ = await env.reset(seed)
            except Exception as exc:                        # noqa: BLE001
                problems.append(f"{corpus}: reset(seed={seed}) raised "
                                f"{type(exc).__name__}: {str(exc)[:160]}")
                continue
            # reset only loads the dataset's stored views; the first live render
            # happens on the first action, so the service is not touched until here.
            try:
                obs, _, _, info = await env.step(STEP_ACTION)
            except Exception as exc:                        # noqa: BLE001
                problems.append(f"{corpus}: step(seed={seed}) raised "
                                f"{type(exc).__name__}: {str(exc)[:160]}")
                continue
            payload = obs.get("multi_modal_input") or obs.get("multi_modal_data") or {}
            images = [im for im in (payload.get("<image>") or []) if isinstance(im, Image.Image)]
            if not images:
                problems.append(f"{corpus}: step(seed={seed}) returned no rendered image")
                continue
            live = images[-1]
            if float(np.asarray(live.convert("L"), dtype=np.float64).mean()) < BLACK_MEAN:
                seen_black += 1
                continue
            # Compare like with like: step back to where the episode started and
            # render again. That pose is the one the dataset stores a view for, so a
            # service rendering the right scene with the right intrinsics reproduces
            # it almost exactly, while a wrong scene root, backend or focal length
            # gives a perfectly valid PNG that does not match.
            try:
                obs, _, _, _ = await env.step(UNDO_ACTION)
            except Exception as exc:                        # noqa: BLE001
                problems.append(f"{corpus}: step back raised {type(exc).__name__}: {str(exc)[:120]}")
                continue
            payload = obs.get("multi_modal_input") or obs.get("multi_modal_data") or {}
            back = [im for im in (payload.get("<image>") or []) if isinstance(im, Image.Image)]
            row = rows[seed % len(rows)]
            stored_rel = ((row.get("image_detail") or {}).get("init_view") or {}).get("path")
            if back and stored_rel and (corpus_dir / stored_rel).is_file():
                c = correlation(back[-1], Image.open(corpus_dir / stored_rel))
                if c is not None:
                    scores.append(c)
    finally:
        close = getattr(env, "close", None)
        if close:
            try:
                res = close()
                if asyncio.iscoroutine(res):
                    await res
            except Exception:                               # noqa: BLE001
                pass

    if seen_black:
        problems.append(f"{corpus}: {seen_black}/{probes} frames were black "
                        "(renderer answering but producing nothing)")
    if scores:
        worst = min(scores)
        if worst < MIN_CORRELATION:
            problems.append(f"{corpus}: a frame correlated {worst:.3f} with the view the "
                            "dataset stores for that pose (expected ~1.0); the service is "
                            "rendering something else -- check intrinsics, scene root, backend")
        else:
            print(f"  {corpus:11s} ok: {len(scores)} probes, "
                  f"correlation with stored views {min(scores):.4f}-{max(scores):.4f}")
    elif not problems:
        print(f"  {corpus:11s} ok: {probes} probes rendered (no stored view to compare)")
    return problems


async def main_async(corpora: List[str], root: Path, probes: int) -> int:
    problems: List[str] = []
    for corpus in corpora:
        problems += await probe(corpus, root, probes)
    if problems:
        print("\nproblems:")
        for p in problems:
            print(f"  {p}")
        return 1
    print("\nall services render correctly")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpora", nargs="*", default=sorted(CORPORA), choices=sorted(CORPORA))
    ap.add_argument("--root", default=".", help="repo root holding data/ and the url files")
    ap.add_argument("--probes", type=int, default=4,
                    help="episodes per corpus; raise it to cover every replica behind a balancer")
    args = ap.parse_args(argv)
    return asyncio.run(main_async(args.corpora, Path(args.root), args.probes))


if __name__ == "__main__":
    sys.exit(main())
