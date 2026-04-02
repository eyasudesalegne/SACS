#!/usr/bin/env python
"""Normalize a CSV connectome into the canonical JSON edge list format.

Canonical JSON format
---------------------
The output is a JSON array where each element is a dict with at least:

  pre_region: str (e.g. "LA_E")
  post_region: str (e.g. "BLA_I")
  pre_cell_type: "E"|"I"
  synapse_type: "AMPA_NMDA"|"GABA_A"
  w_mean: float
  w_std: float
  p_conn: float
  delay_ms_mean: float
  delay_ms_std: float

If the input contains tract_length_mm without explicit delay fields, delays are derived
from tract length and conduction velocity parameters.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from brain_sim.connectome_loader import (
    ConductionVelocityParams,
    DelayClip,
    VelocityClip,
    load_connectome_csv,
)
from brain_sim.connectome_schema import as_dict
from brain_sim.validate_connectome import validate_typed_connectome


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to CSV connectome")
    ap.add_argument("--out_json", required=True, help="Output JSON path")
    ap.add_argument("--v_mean", type=float, default=3.0, help="Conduction velocity mean (m/s)")
    ap.add_argument("--v_std", type=float, default=1.0, help="Conduction velocity std (m/s)")
    ap.add_argument("--v_min", type=float, default=0.2, help="Conduction velocity clip min (m/s)")
    ap.add_argument("--v_max", type=float, default=10.0, help="Conduction velocity clip max (m/s)")
    ap.add_argument("--d_min", type=float, default=0.5, help="Delay clip min (ms)")
    ap.add_argument("--d_max", type=float, default=50.0, help="Delay clip max (ms)")
    args = ap.parse_args()

    delay_params = ConductionVelocityParams(
        mean_mps=args.v_mean,
        std_mps=args.v_std,
        v_clip=VelocityClip(min_mps=args.v_min, max_mps=args.v_max),
        delay_clip=DelayClip(min_ms=args.d_min, max_ms=args.d_max),
    )

    edges = load_connectome_csv(args.csv, delay_params=delay_params)
    node_keys = {e.pre_region for e in edges} | {e.post_region for e in edges}
    errors, warnings = validate_typed_connectome(edges, valid_regions=node_keys, delay_ms_clip=(args.d_min, args.d_max))
    if errors:
        print("FAIL: connectome invalid")
        for e in errors:
            print("  -", e)
        raise SystemExit(2)
    if warnings:
        print("WARNINGS:")
        for w in warnings:
            print("  -", w)

    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = [as_dict(e) for e in edges]
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    delays = [e.delay_ms_mean for e in edges]
    print(f"OK: wrote {len(edges)} edges -> {out}")
    if delays:
        print(
            "delay_ms_mean stats: min=%.3f max=%.3f mean=%.3f"
            % (min(delays), max(delays), sum(delays) / len(delays))
        )


if __name__ == "__main__":
    main()
