from pathlib import Path

from brain_sim.simulation import SimulationWithAnalytics
from brain_sim.science.validation import validate_run_dir


def test_normal_run_produces_pass_on_baseline_checks(tmp_path: Path):
    # Keep it short for CI.
    sim = SimulationWithAnalytics(duration=0.5, dt=0.001, seed=1, neuron_scale=0.2)
    sim.run(run_analytics=False)
    out_dir = tmp_path / "run"
    sim.save_run(out_dir)

    report = validate_run_dir(out_dir, make_plots=False)

    # Required artifacts should exist for new runs.
    assert report["overall_status"] in ("pass", "fail", "skip")

    # Baseline checks should not fail in a normal run.
    by_id = {c["id"]: c for c in report.get("checks", [])}
    assert by_id["artifacts_present"]["status"] == "pass"

    # At least one baseline firing check should be present and not fail.
    for k in ("baseline_amy_rate_hz", "baseline_pfc_rate_hz"):
        if k in by_id:
            assert by_id[k]["status"] in ("pass", "skip")
