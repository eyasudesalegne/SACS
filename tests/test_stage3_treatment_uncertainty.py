from __future__ import annotations

from pathlib import Path

import numpy as np

from brain_sim.analytics.orchestrator import run_analytics


def _records_step(t, t_on=3.0, t_off=7.0):
    y = np.zeros_like(t)
    y[(t >= t_on) & (t <= t_off)] = 1.0
    y[t > t_off] = 0.5
    return {"t": t, "signal": y}


def test_treatment_phase_explicit_phases(tmp_path: Path):
    t = np.linspace(0.0, 10.0, 201)
    records = _records_step(t)
    phases = {"baseline": (0.0, 3.0), "treatment": (3.0, 7.0), "post": (7.0, 10.0)}
    summary = run_analytics(
        tmp_path,
        records=records,
        spikes=None,
        config={},
        analyses=["treatment_phase"],
        context={"analysis_params": {"treatment_phase": {"signals": ["signal"], "phases": phases, "plot": False}}},
    )
    assert summary.ok
    rep = (tmp_path / "analysis_treatment_phase.json").read_text(encoding="utf-8")
    assert "phases" in rep


def test_treatment_phase_skips_without_phases(tmp_path: Path):
    t = np.linspace(0.0, 5.0, 51)
    records = {"t": t, "signal": np.sin(t)}
    summary = run_analytics(tmp_path, records=records, spikes=None, config={}, analyses=["treatment_phase"], context={})
    # analysis should be ok (orchestrator ok) but report is skipped
    assert (tmp_path / "analysis_treatment_phase.json").exists()
    txt = (tmp_path / "analysis_treatment_phase.json").read_text(encoding="utf-8")
    assert "skipped" in txt


def test_uncertainty_replicates_and_sensitivity(tmp_path: Path):
    t = np.linspace(0.0, 10.0, 101)
    base = _records_step(t)
    reps = []
    for i in range(5):
        r = {"t": t, "signal": base["signal"] + 0.05 * np.random.default_rng(i).standard_normal(size=t.size)}
        reps.append(r)

    sens = {
        "samples": [{"p1": float(i), "p2": float(5 - i)} for i in range(5)],
        "outcomes": [float(i) for i in range(5)],
    }

    summary = run_analytics(
        tmp_path,
        records=base,
        spikes=None,
        config={},
        analyses=["uncertainty"],
        context={"replicates": reps, "replicate_ids": [f"s{i}" for i in range(5)], "sensitivity": sens},
    )
    assert summary.ok
    # CSV written
    assert (tmp_path / "sweep_results.csv").exists()
    rep_txt = (tmp_path / "analysis_uncertainty.json").read_text(encoding="utf-8")
    assert "sensitivity" in rep_txt
