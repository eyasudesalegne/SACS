import numpy as np
from brain_sim.simulation import SimulationWithAnalytics


def test_protocol_outcomes_and_artifacts_without_full_run(tmp_path):
    # Build a minimal simulation instance (small network) but avoid running long loops.
    sim = SimulationWithAnalytics(
        dt=0.01,
        duration=0.1,
        seed=1,
        neuron_scale=0.01,
        protocol_name="phasic_threat",
        baseline_bias_exc=12.0,
        baseline_bias_inh=6.0,
        log_every_steps=100_000,
        record_weights_every_steps=100_000,
    )

    # Provide synthetic records that satisfy the expected directional signature:
    # baseline low, then AMY spike during the event window.
    t = np.linspace(0.0, 2.0, 201)
    amy = np.zeros_like(t)
    bnst = np.zeros_like(t)
    pfc = np.zeros_like(t)
    cort = np.full_like(t, 0.2)
    ne = np.full_like(t, 0.2)
    ht = np.full_like(t, 0.2)
    # Protocol event window is 1.0-1.25s
    amy[(t >= 1.0) & (t <= 1.25)] = 5.0
    bnst[(t >= 1.0) & (t <= 1.25)] = 2.0
    sim.records["t"] = t.tolist()
    sim.records["amy_rate_hz"] = amy.tolist()
    sim.records["bnst_rate_hz"] = bnst.tolist()
    sim.records["pfc_rate_hz"] = pfc.tolist()
    sim.records["cort"] = cort.tolist()
    sim.records["ne"] = ne.tolist()
    sim.records["ht"] = ht.tolist()

    out = sim._evaluate_protocol_outcomes()
    assert out["name"] == "phasic_threat"
    assert out["passed"] is True

    # Ensure protocol artifacts are written on save (including outcomes if present)
    sim._protocol_outcomes = out
    run_dir = tmp_path / "run_proto"
    sim.save_run(run_dir)
    assert (run_dir / "protocol.json").exists()
    assert (run_dir / "protocol_outcomes.json").exists()
