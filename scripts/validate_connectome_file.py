#!/usr/bin/env python
"""Validate a connectome file (CSV or JSON) and print a short report."""

from __future__ import annotations

import argparse
import sys

from brain_sim.connectome_loader import (
    ConductionVelocityParams,
    DelayClip,
    VelocityClip,
    load_connectome,
)
from brain_sim.validate_connectome import validate_typed_connectome


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("path", help="CSV or JSON connectome file")
    p.add_argument("--v_mean", type=float, default=3.0, help="Conduction velocity mean (m/s)")
    p.add_argument("--v_std", type=float, default=1.0, help="Conduction velocity std (m/s)")
    p.add_argument("--v_min", type=float, default=0.2, help="Velocity clip min (m/s)")
    p.add_argument("--v_max", type=float, default=10.0, help="Velocity clip max (m/s)")
    p.add_argument("--d_min", type=float, default=0.5, help="Delay clip min (ms)")
    p.add_argument("--d_max", type=float, default=50.0, help="Delay clip max (ms)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    params = ConductionVelocityParams(
        mean_mps=args.v_mean,
        std_mps=args.v_std,
        v_clip=VelocityClip(min_mps=args.v_min, max_mps=args.v_max),
        delay_clip=DelayClip(min_ms=args.d_min, max_ms=args.d_max),
    )

    try:
        edges = load_connectome(args.path, delay_params=params)
    except Exception as e:
        print(f"LOAD FAIL: {e}")
        return 2

    node_keys = {e.pre_region for e in edges} | {e.post_region for e in edges}
    errors, warnings = validate_typed_connectome(
        edges,
        valid_regions=node_keys,
        delay_ms_clip=(args.d_min, args.d_max),
        emit_logs=False,
    )

    if errors:
        print(f"FAIL: {len(errors)} error(s)")
        for msg in errors[:10]:
            print(f"  - {msg}")
        return 1

    print(f"PASS: {len(edges)} edges")
    if warnings:
        print(f"Warnings ({len(warnings)}):")
        for msg in warnings[:10]:
            print(f"  - {msg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
