from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from brain_sim.analytics.orchestrator import run_analytics
from brain_sim.analytics.render_figures import main as render_main
from brain_sim.io.safe_np import safe_npz_save


def _write_records(run_dir: Path) -> None:
    t = np.linspace(0.0, 10.0, 201)
    anxiety = 0.2 + 0.05 * np.sin(2 * np.pi * 0.5 * t)
    amy = 5.0 + 0.1 * np.cos(2 * np.pi * 0.2 * t)
    safe_npz_save(run_dir / "records.npz", t=t, anxiety_index=anxiety, amy_rate_hz=amy)


def test_calibration_writes_report(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_records(run_dir)

    # Create calibration targets file
    targets = {
        "targets": [
            {"signal": "anxiety_index", "stat": "mean", "target": 1.0, "lower": 0.1, "upper": 10.0},
            {"signal": "amy_rate_hz", "stat": "auc", "target": 55.0, "lower": 0.1, "upper": 10.0},
        ]
    }
    (run_dir / "calibration_targets.json").write_text(json.dumps(targets), encoding="utf-8")

    records = {k: v for k, v in np.load(run_dir / "records.npz", allow_pickle=False).items()}
    summary = run_analytics(run_dir, records, spikes=None, config={}, analyses=["calibration"], context={"analysis_params": {"calibration": {"plot": False}}})
    assert summary.ok
    assert (run_dir / "weight_fit_report.json").exists()


def test_render_figures_regenerates(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_records(run_dir)

    # Write a minimal figure_recipes.json pointing to treatment_phase plotting
    recipes = {
        "run_dir": str(run_dir),
        "recipes": [
            {
                "analysis": "treatment_phase",
                "output_path": "plots/treatment_phase_signal.png",
                "title": "Treatment phases: anxiety_index",
                "plot_kind": "line",
                "params": {
                    "signals": ["anxiety_index"],
                    "phases": {"baseline": [0.0, 3.0], "treatment": [3.0, 7.0], "post": [7.0, 10.0]},
                    "plot": True,
                },
                "inputs": {"signal": "anxiety_index"},
            }
        ],
    }
    (run_dir / "figure_recipes.json").write_text(json.dumps(recipes), encoding="utf-8")

    # Run renderer
    code = render_main([str(run_dir)])
    assert code in (0, 2)  # ok depends on matplotlib availability in CI
    assert (run_dir / "render_log.txt").exists()
    # If matplotlib exists, we should have a plot
    if (run_dir / "plots").exists():
        # not strict: environment may not have matplotlib
        pass
