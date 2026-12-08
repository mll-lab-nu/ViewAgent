"""Build the P2V / V2P / IVP data for the habitat_gs corpus.

    python -m view_agent.envs.habitat_gs._common.data_processing.build_dataset \
        --src_root data/<source corpus> --out_root data/<new corpus> \\
        --gpus 0,1,2,3 --workers 32

Thin wrapper over `view_agent.envs._common.data_processing.build_dataset`, which
documents the three stages (pairs -> options -> merge), how difficulty is
controlled and what `--src_root` supplies.  Run it with `--help` for the full
flag list, including the camera and view-quality overrides
(`--render_size`, `--fov_deg`, `--eye_height_m`, `--min_edge_density`, ...)
that would otherwise be constants in this package's `generate_data.py`.

Assets:
  HABITAT_GS_SOURCE_ROOT  the Gaussian-splat scene corpus
  HABITAT_GS_WALKS        optional precomputed walkable positions per scene

No keys, hosts or account-specific paths are read by this script; everything is a
flag or one of the environment variables named above.
"""
from __future__ import annotations

import sys

from view_agent.envs._common.data_processing.generate_view_pairs import main

if __name__ == "__main__":
    if "--corpus" not in sys.argv:
        sys.argv += ["--corpus", "habitat_gs"]
    sys.exit(main())
