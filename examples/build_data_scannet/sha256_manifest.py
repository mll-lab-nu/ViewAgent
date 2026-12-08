"""SHA256SUMS for a corpus directory (sha256sum -c format, sorted relative paths).

    python examples/build_data_scannet/sha256_manifest.py data/scannet_50k [--exclude _shards]

Writes <root>/SHA256SUMS over every file except the excluded top-level directories (default: _shards, the
build's per-scene intermediates) and SHA256SUMS itself; prints the file count, total bytes and the sha256
of SHA256SUMS (one digest for the whole corpus). Check later with: cd <root> && sha256sum -c SHA256SUMS
"""
import argparse
import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--exclude", action="append", default=None, help="top-level directory to skip (repeatable)")
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    root = Path(args.root)
    skip = set(args.exclude or ["_shards"])
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root)
        if rel_dir == Path("."):
            dirnames[:] = [d for d in dirnames if d not in skip]
        for name in filenames:
            rel = (rel_dir / name).as_posix()
            if rel != "SHA256SUMS" and not name.startswith("."):
                files.append(rel)
    files.sort()
    with ThreadPoolExecutor(args.threads) as pool:
        sums = list(pool.map(lambda rel: digest(root / rel), files))
    text = "".join(f"{s}  {rel}\n" for s, rel in zip(sums, files))
    tmp = root / ".SHA256SUMS.tmp"
    tmp.write_text(text)
    os.replace(tmp, root / "SHA256SUMS")
    total = sum((root / rel).stat().st_size for rel in files)
    print(f"{len(files)} files, {total} bytes; sha256(SHA256SUMS) = {hashlib.sha256(text.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
