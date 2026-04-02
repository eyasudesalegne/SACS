import json

from brain_sim.reporting import compute_run_summary, format_summary_for_llm
from brain_sim.simulation import SimulationWithAnalytics


def test_run_summary_is_json_serializable_and_has_keys():
    sim = SimulationWithAnalytics(duration=0.05, dt=0.001, seed=0)
    sim.run(run_analytics=False)
    summary = compute_run_summary(sim, patient_inputs={"baseline_anxiety": 0.3}, severity=0.3)

    # Must be JSON serializable (this is what an external API would ingest).
    json.dumps(summary)

    assert "schema_version" in summary
    assert "run" in summary and "dt" in summary["run"]
    assert "outcome_end" in summary and "anxiety_index" in summary["outcome_end"]

    txt = format_summary_for_llm(summary)
    assert isinstance(txt, str) and len(txt) > 10
