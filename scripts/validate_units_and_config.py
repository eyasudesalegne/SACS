#!/usr/bin/env python3

from brain_sim.config import load_config
from brain_sim.validate_config import validate_run_config, compute_config_hash
from brain_sim.units import UNITS_VERSION


def main() -> int:
    cfg = load_config("default")
    errors, warnings = validate_run_config(cfg)
    print(f"units_version: {UNITS_VERSION}")
    print(f"config_hash: {compute_config_hash(cfg)}")
    print(f"errors: {len(errors)}")
    if errors:
        for e in errors:
            print(f"  - {e}")
    print(f"warnings: {len(warnings)}")
    if warnings:
        for w in warnings:
            print(f"  - {w}")

    if errors:
        print("FAIL")
        return 1

    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
