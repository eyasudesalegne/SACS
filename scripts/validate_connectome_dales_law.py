"""Validate the built-in typed connectome for Dale's law and basic ranges.

Usage (from repo root):
  python scripts/validate_connectome_dales_law.py

This is a lightweight developer script (Set 1 deliverable).
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly from the repo without installing the package.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from brain_sim.config import load_config
from brain_sim.connectome_data import get_builtin_typed_connectome
from brain_sim.validate_connectome import validate_typed_connectome


def main() -> int:
    _cfg = load_config("default")  # config keys validated at load time
    edges = get_builtin_typed_connectome()
    node_keys = {e.pre_region for e in edges} | {e.post_region for e in edges}

    errors, warnings = validate_typed_connectome(edges, valid_regions=node_keys, emit_logs=False)

    print("Typed connectome validation (Dale's law):")
    print(f"  edges: {len(edges)}")
    print(f"  errors: {len(errors)}")
    print(f"  warnings: {len(warnings)}")

    if errors:
        for i, e in enumerate(errors[:10], start=1):
            print(f"  ERROR {i:02d}: {e}")
        if len(errors) > 10:
            print(f"  ... {len(errors) - 10} more")
        return 1

    if warnings:
        for i, w in enumerate(warnings[:10], start=1):
            print(f"  WARN  {i:02d}: {w}")
        if len(warnings) > 10:
            print(f"  ... {len(warnings) - 10} more")

    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
