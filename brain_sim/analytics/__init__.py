"""Analytics framework (stage 1 foundation).

This package provides:
  - A lightweight analysis registry
  - A single orchestrator entrypoint: :func:`run_analytics`
  - Safe artifact writers (JSON + NPZ) that never use object arrays / pickle

Notes:
  - This project is a schematic/proxy hypothesis generator only.
  - Analytics outputs are exploratory and must not be interpreted clinically.
"""

from .orchestrator import run_analytics  # noqa: F401
