from __future__ import annotations

import sys

from vagen.evaluation.cli import main as _vagen_main

import view_agent.harness  # noqa: F401  registers the ivp_history harness
from view_agent.envs import register_with_vagen


def main() -> None:
    register_with_vagen()
    _vagen_main()


if __name__ == "__main__":
    sys.exit(main())
