"""One public port in front of N render-service instances (least connections).

    python -m view_agent.envs._common.service.balancer --port 8086 \\
        --backends http://127.0.0.1:8767,http://127.0.0.1:8777,http://127.0.0.1:8787

Use it for either reason: a host that publishes only a few fixed ports cannot give every
replica its own, and the pool is sticky by scene, so one instance renders a given scene on
one worker and same-scene requests queue behind it. Each replica keeps its own scene map,
so N replicas serve a scene N ways. This forwards ``POST /render`` to the instance with the
fewest requests in flight (one retry on the next one) and answers ``GET /health`` when any
instance does. Bodies are relayed
whole: a render request is a few hundred KB of multipart, a response a few PNGs. The
token check (``UNIFIED_API_KEY``) is applied here as well as on the instances.
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from typing import Dict, List, Optional

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response

LOGGER = logging.getLogger("balancer")


#: A scene costs seconds to load and renders in milliseconds, so a request goes to an
#: instance that already holds its scene in preference to one that would have to load
#: it. Every instance may hold the scene -- that is what replicas are for, four workers
#: on one scene instead of one -- so this prefers the *least loaded holder*, and only
#: gives up affinity when every holder is this far behind the least-loaded instance.
AFFINITY_SLACK = int(os.getenv("BALANCER_AFFINITY_SLACK", "8"))

_SCENE_RE = re.compile(rb'"scene_id"\s*:\s*"([^"]+)"')


def scene_of(body: bytes) -> Optional[str]:
    """The scene a render request names, for routing only.

    Read straight out of the multipart body rather than by parsing it: this runs on
    every request, and a miss only costs the request its affinity.
    """
    m = _SCENE_RE.search(body, 0, 4096) or _SCENE_RE.search(body)
    return m.group(1).decode("utf-8", "replace") if m else None


def build_app(backends: List[str], api_key: str = "") -> FastAPI:
    backends = [b.rstrip("/") for b in backends]
    inflight: Dict[str, int] = {b: 0 for b in backends}
    #: scene -> the instances known to hold it in a worker (a scene may live on all of
    #: them; the point of replicas is that one scene gets one worker per instance)
    holders: Dict[str, set] = {}
    client = httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0), limits=httpx.Limits(max_connections=1024))
    app = FastAPI()

    def _authorized(request: Request) -> bool:
        if not api_key:
            return True
        return (request.query_params.get("token") or request.headers.get("x-api-key")) == api_key

    @app.get("/health")
    async def health():
        for b in backends:
            try:
                r = await client.get(f"{b}/health", timeout=3.0)
                if r.status_code == 200:
                    return {"ok": True, "backends": len(backends), "inflight": dict(inflight)}
            except Exception:
                continue
        return Response(status_code=503, content="no healthy backend")

    @app.post("/render")
    async def render(request: Request):
        if not _authorized(request):
            return Response(status_code=401, content="unauthorized")
        body = await request.body()
        headers = {k: v for k, v in request.headers.items() if k.lower() in ("content-type", "x-api-key")}
        params = dict(request.query_params)
        last_error = "no backends"
        scene = scene_of(body)
        order = sorted(backends, key=lambda x: inflight[x])
        # Spread a scene over the instances that already hold it, least loaded first,
        # and only reach for a fresh instance when they are all well behind.
        have = sorted((holders.get(scene) or ()), key=lambda x: inflight[x]) if scene else []
        if have and inflight[have[0]] <= inflight[order[0]] + AFFINITY_SLACK:
            order = have + [b for b in order if b not in have]
        for b in order[:2]:
            inflight[b] += 1
            try:
                r = await client.post(f"{b}/render", content=body, headers=headers, params=params)
                if r.status_code == 503:          # that instance is full: try the next one
                    last_error = "server busy"
                    continue
                if scene and r.status_code == 200:
                    holders.setdefault(scene, set()).add(b)
                return Response(content=r.content, status_code=r.status_code,
                                headers={"content-type": r.headers.get("content-type", "application/octet-stream")})
            except Exception as e:  # noqa: BLE001
                last_error = repr(e)
                LOGGER.warning("backend %s failed: %s", b, last_error)
            finally:
                inflight[b] -= 1
        return Response(status_code=502, content=f"all backends failed: {last_error}")

    @app.on_event("shutdown")
    async def _close():
        await client.aclose()

    return app


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--backends", required=True, help="comma-separated instance URLs")
    ap.add_argument("--log-level", default="warning")
    args = ap.parse_args(argv)
    app = build_app(args.backends.split(","), os.environ.get("UNIFIED_API_KEY", ""))
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    sys.exit(main())
