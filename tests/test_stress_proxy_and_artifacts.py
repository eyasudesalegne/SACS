import json
from pathlib import Path

import numpy as np


def test_stress_proxy_monotonicity():
    from brain_sim.science.stress import compute_stress_proxy, StressProxyConfig

    cfg = StressProxyConfig(w_amy=1.0, w_bnst=1.0, w_pfc=1.0, w_event=1.0, midpoint=0.5, slope=6.0)

    low = compute_stress_proxy(amy=0.1, bnst=0.1, pfc=0.9, event=0.0, cfg=cfg)
    hi_amy = compute_stress_proxy(amy=0.9, bnst=0.1, pfc=0.9, event=0.0, cfg=cfg)
    hi_bnst = compute_stress_proxy(amy=0.1, bnst=0.9, pfc=0.9, event=0.0, cfg=cfg)
    low_pfc = compute_stress_proxy(amy=0.1, bnst=0.1, pfc=0.1, event=0.0, cfg=cfg)

    assert 0.0 <= low <= 1.0
    assert hi_amy > low
    assert hi_bnst > low
    assert low_pfc > low


def test_hpa_acute_stress_protocol_shape():
    """Tier B sanity: rapid rise (during stress) + slower recovery."""
    from brain_sim.neuromodulator import HPAAxis

    hpa = HPAAxis(enabled=True, tau_rise_s=10.0, tau_decay_s=200.0, gain=0.12, decay=0.003, feedback=0.8)
    dt = 1.0
    c0 = float(hpa.Cort)

    # Acute pulse: 60s of strong stress
    for _ in range(int(60 / dt)):
        hpa.step_dt(1.0, dt)
    c_peak = float(hpa.Cort)
    assert c_peak > c0

    # Recovery: 600s no stress
    vals = []
    for _ in range(int(600 / dt)):
        hpa.step_dt(0.0, dt)
        vals.append(float(hpa.Cort))

    c_end = float(vals[-1])
    assert c_end < c_peak
    # Ensure recovery is not instantaneous (slower tail): after 60s recovery, still elevated.
    assert float(vals[int(60 / dt) - 1]) > c_end


def test_stress_model_artifact_written(tmp_path: Path):
    from brain_sim.simulation import SimulationWithAnalytics

    sim = SimulationWithAnalytics(duration=0.5, dt=0.001, seed=123, neuron_scale=0.1)
    sim.run(run_analytics=False)
    out = sim.save_run(tmp_path)
    p = Path(out) / "stress_model.json"
    assert p.exists(), "stress_model.json should be written for new runs"

    d = json.loads(p.read_text(encoding="utf-8"))
    assert d.get("schema_version") is not None
    assert d.get("tier") in ("A", "B")

    # Regression: stress_proxy series exists and stays finite/bounded.
    rec = np.load(Path(out) / "records.npz")
    assert "stress_proxy" in rec.files
    x = np.asarray(rec["stress_proxy"], dtype=float)
    assert np.isfinite(x).all()
    assert (x >= -1e-6).all() and (x <= 1.0 + 1e-6).all()
