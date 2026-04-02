from __future__ import annotations

import json
from pathlib import Path

from brain_sim.science.sweeps import SweepConfig, run_seed_sweep


def test_seed_sweep_produces_n_rows(tmp_path: Path):
    # Minimal run_summary.json fixture so the sweep can infer base config.
    (tmp_path / "run_summary.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "run": {"dt": 0.001, "duration": 0.1, "seed": 0, "neuron_scale": 0.05},
                "severity": 0.4,
                "treatment": {"active": False},
            }
        ),
        encoding="utf-8",
    )

    rep_path, csv_path, _sens_path = run_seed_sweep(tmp_path, cfg=SweepConfig(n_seeds=7, backend="synthetic"))
    assert rep_path.exists()
    assert csv_path.exists()

    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1 + 7  # header + N

    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep.get("schema_version") == 1
    assert "badges" in rep
    assert "severity_increases_anxiety" in rep["badges"]
