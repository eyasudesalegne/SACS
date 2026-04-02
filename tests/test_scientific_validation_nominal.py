
from __future__ import annotations

import os
from pathlib import Path
import json
import numpy as np

from brain_sim.science.validation import write_validation_report


def _write_seed_sweep_table(run_dir: Path) -> None:
    import csv
    rows = []
    for i in range(10):
        rows.append(
            {
                "seed": i,
                "anxiety_lo": 0.4,
                "anxiety_hi": 0.5,
                "severity_effect": 0.1,  # positive
                "anxiety_off": 0.45,
                "anxiety_on": 0.40,
                "treatment_effect": -0.05,  # negative
            }
        )
    p = run_dir / "seed_sweep_table.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)


def test_scientific_validation_nominal_pass_or_warn(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    # Minimal required artifacts for validation module; create placeholders
    np.savez(run_dir / "records.npz",
             t=np.linspace(0, 10, 50),
             anxiety_index=np.clip(np.random.default_rng(0).normal(0.5, 0.02, 50), 0, 1),
             amy_rate_hz=np.full(50, 50.0),
             pfc_rate_hz=np.full(50, 40.0))
    np.savez(run_dir / "metrics.npz", dummy=np.array([1.0]))
    (run_dir / "science_meta.json").write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
    (run_dir / "priors_used.json").write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
    (run_dir / "params_resolved.json").write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
    (run_dir / "connectome_provenance.json").write_text(json.dumps({"schema_version": 1, "edges": []}), encoding="utf-8")
    (run_dir / "plasticity_model.json").write_text(json.dumps({"schema_version": 1, "bounds": {"default_w_min": 0.0, "default_w_max": 1.0}}), encoding="utf-8")
    (run_dir / "functional_connectivity.json").write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
    (run_dir / "run_summary.json").write_text(json.dumps({"run": {"duration": 5.0, "dt": 0.5, "seed": 0, "neuron_scale": 1.0}}), encoding="utf-8")

    _write_seed_sweep_table(run_dir)

    os.environ["BRAIN_SIM_DISABLE_NEGATIVE_PROBES"] = "1"
    try:
        out = write_validation_report(run_dir, make_plots=False)
        report = json.loads(out.read_text(encoding="utf-8"))
        assert "scientific" in report
        sci = report["scientific"]
        assert sci["overall_status"] in ("pass", "warn", "skip")
        # Directionality checks should exist
        ids = {c["id"] for c in sci.get("checks", [])}
        assert "severity_increases_anxiety" in ids
        assert "treatment_decreases_anxiety" in ids
    finally:
        os.environ.pop("BRAIN_SIM_DISABLE_NEGATIVE_PROBES", None)
