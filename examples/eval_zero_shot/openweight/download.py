#!/usr/bin/env python3
"""Download one pinned Hugging Face model revision to a local directory, with timing (for the open-weight evals).

    python openweight/download.py HF_ID REVISION DEST [--workers 32]
        DEST/<files>, DEST/.ow_download.json (repo, revision, files, bytes, seconds, MB/s). An existing complete download
        of the same revision is reused. Media files (pdf/png/jpg/gif/mp4) are skipped. Needs network access: unsets
        HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE for itself and enables the Xet backend.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

IGNORE = ["*.pdf", "*.png", "*.jpg", "*.jpeg", "*.gif", "*.mp4", "*.webp", "*.gguf"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hf_id")
    ap.add_argument("revision")
    ap.add_argument("dest")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_XET"):
        os.environ.pop(k, None)
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    from huggingface_hub import HfApi, snapshot_download

    stamp = os.path.join(a.dest, ".ow_download.json")
    if os.path.isfile(stamp):
        old = json.load(open(stamp))
        if old.get("revision") == a.revision and old.get("complete"):
            print(f"[ow_download] {a.hf_id}@{a.revision[:12]} already in {a.dest}", flush=True)
            return 0
    info = HfApi().model_info(a.hf_id, revision=a.revision, files_metadata=True)
    import fnmatch
    want = {s.rfilename: (s.size or 0) for s in info.siblings
            if not any(fnmatch.fnmatch(s.rfilename, p) for p in IGNORE)}
    total = sum(want.values())
    print(f"[ow_download] {a.hf_id}@{a.revision[:12]}: {len(want)} files, {total / 1e9:.1f} GB -> {a.dest}", flush=True)
    os.makedirs(a.dest, exist_ok=True)
    t0 = time.time()
    snapshot_download(a.hf_id, revision=a.revision, local_dir=a.dest, max_workers=a.workers, ignore_patterns=IGNORE)
    dt = time.time() - t0
    missing = [f for f, n in want.items()
               if not os.path.isfile(os.path.join(a.dest, f)) or (n and os.path.getsize(os.path.join(a.dest, f)) != n)]
    rec = {"repo": a.hf_id, "revision": a.revision, "files": len(want), "bytes": total, "seconds": round(dt, 1),
           "MBps": round(total / 1e6 / max(dt, 1e-6), 1), "complete": not missing, "missing_or_wrong_size": missing[:20]}
    json.dump(rec, open(stamp, "w"), indent=1)
    print(f"[ow_download] done: {total / 1e9:.1f} GB in {dt:.0f} s ({rec['MBps']} MB/s); complete={not missing}", flush=True)
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
