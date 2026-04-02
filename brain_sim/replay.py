"""CLI entrypoint for deterministic replay.

Usage:
  python -m brain_sim.replay <run_dir>
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .science.replay import replay_run


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Replay a saved run directory without rerunning simulation.")
    p.add_argument("--allow-legacy-unsafe-load", action="store_true", help="Allow unsafe legacy numpy artifact loading (discouraged)")
    p.add_argument("run_dir", type=str, help="Path to run folder")
    args = p.parse_args(argv)
    if getattr(args, "allow_legacy_unsafe_load", False):
        os.environ["BRAIN_SIM_ALLOW_LEGACY_UNSAFE_LOAD"] = "1"
    out = replay_run(Path(args.run_dir))
    print(str(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
