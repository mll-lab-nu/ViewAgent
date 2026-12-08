"""Build the P2V / V2P / IVP data for the scannet corpus.

    python -m view_agent.envs.scannet._common.data_processing.build_dataset \
        --src_root data/<source corpus> --out_root data/<new corpus> \\
        --gpus 0,1,2,3 --workers 96 --plan_len_min 2 --plan_len_max 15

Thin wrapper over `view_agent.envs._common.data_processing.build_dataset`, which
documents the three stages (pairs -> options -> merge), how difficulty is
controlled and what `--src_root` supplies.  Run it with `--help` for the full
flag list, including the camera and view-quality overrides
(`--render_size`, `--fov_deg`, `--eye_height_m`, `--min_edge_density`, ...)
that would otherwise be constants in this package's `generate_data.py`.

Assets:
  SCANNET_SCANS        ScanNet `scans/` holding <scene>/<scene>_vh_clean.ply
  SCANNET_WALK_POINTS  per-scene released camera positions, as
                       {\scene\: ..., \positions\: [[x, y, z], ...]} JSON

No keys, hosts or account-specific paths are read by this script; everything is a
flag or one of the environment variables named above.
"""
from __future__ import annotations

import sys

from view_agent.envs._common.data_processing.generate_view_pairs import main

if __name__ == "__main__":
    if "--corpus" not in sys.argv:
        sys.argv += ["--corpus", "scannet"]
    sys.exit(main())
