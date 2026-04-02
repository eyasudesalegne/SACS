import json
from pathlib import Path


def test_run_writes_science_meta_and_validates(tmp_path: Path):
    from brain_sim.simulation import SimulationWithAnalytics
    from brain_sim.science.schema import validate_science_meta

    sim = SimulationWithAnalytics(duration=0.05, dt=0.001, seed=123, neuron_scale=0.05, record_weights_every_steps=10)
    sim.run(run_analytics=False)
    out = sim.save_run(tmp_path / "run")

    p = out / "science_meta.json"
    assert p.exists(), "science_meta.json must be written for new runs"
    meta = json.loads(p.read_text(encoding="utf-8"))
    validate_science_meta(meta)


def test_run_writes_priors_and_params_resolved(tmp_path: Path):
    from brain_sim.simulation import SimulationWithAnalytics

    sim = SimulationWithAnalytics(duration=0.03, dt=0.001, seed=1, neuron_scale=0.05, record_weights_every_steps=10)
    sim.run(run_analytics=False)
    out = sim.save_run(tmp_path / "run")

    pri = json.loads((out / "priors_used.json").read_text(encoding="utf-8"))
    prm = json.loads((out / "params_resolved.json").read_text(encoding="utf-8"))

    assert "priors" in pri and "connectome.conduction_velocity_mps" in pri["priors"]
    v_prior = float(pri["priors"]["connectome.conduction_velocity_mps"]["value"])
    assert abs(float(prm["connectome"]["conduction_velocity_mps"]) - v_prior) < 1e-9


def test_export_bundle_includes_disclaimer_from_science_meta(tmp_path: Path):
    from brain_sim.simulation import SimulationWithAnalytics
    from brain_sim.analytics_core import AnalyticsResult
    from brain_sim.analytics_io import save_analytics
    from brain_sim.science.schema import PERSISTENT_UI_DISCLAIMER

    sim = SimulationWithAnalytics(duration=0.02, dt=0.001, seed=7, neuron_scale=0.05, record_weights_every_steps=10)
    sim.run(run_analytics=False)
    run_dir = sim.save_run(tmp_path / "run")

    res = AnalyticsResult(schema_version=AnalyticsResult.DEFAULT_SCHEMA_VERSION, sim_metadata={"run_dir": str(run_dir)})
    out = save_analytics(res, tmp_path / "export")

    disc = (out / "DISCLAIMER.txt").read_text(encoding="utf-8").strip()
    assert PERSISTENT_UI_DISCLAIMER in disc


def test_magic_number_policy_no_legacy_constants():
    root = Path(__file__).resolve().parents[1] / "brain_sim"
    txt = (root / "simulation.py").read_text(encoding="utf-8")
    assert "NEURON_COUNTS" not in txt
    assert "CONDUCTION_VELOCITY_MPS" not in txt
    assert "LAMBDA_DIST_MM" not in txt
    assert "NOISE =" not in txt
