import json
from pathlib import Path

import numpy as np

from brain_sim.simulation import SimulationWithAnalytics
from brain_sim.plasticity import PlasticityConfig


def _snapshot_weights(sim: SimulationWithAnalytics) -> np.ndarray:
    mats = []
    for blk in getattr(sim, "synapse_blocks", []) or []:
        m = blk.matrix
        if getattr(m, "w", None) is None or getattr(m, "w", np.array([])).size == 0:
            continue
        mats.append(np.asarray(m.w, dtype=float).copy())
    if not mats:
        return np.zeros(0, dtype=float)
    return np.concatenate(mats)


def test_learning_mode_off_prevents_weight_change(tmp_path: Path):
    # Force a plasticity mode that would normally update weights.
    pcfg = PlasticityConfig.from_dict({"mode": "three_factor", "three_factor": {"lr": 1e-2}})

    sim = SimulationWithAnalytics(
        duration=0.05,
        dt=0.001,
        seed=0,
        neuron_scale=0.05,
        plasticity_enabled=True,
        learning_mode=False,
        plasticity=pcfg,
        record_weights_every_steps=5,
        log_every_steps=0,
    )

    w0 = _snapshot_weights(sim)
    sim.run(run_analytics=False)
    w1 = _snapshot_weights(sim)

    # If synapses exist, they must be identical when learning mode is OFF.
    assert w0.shape == w1.shape
    assert np.allclose(w0, w1, atol=0.0, rtol=0.0)


def test_plasticity_model_artifact_written(tmp_path: Path):
    sim = SimulationWithAnalytics(duration=0.02, dt=0.001, seed=1, neuron_scale=0.03, learning_mode=False)
    sim.run(run_analytics=False)
    out = tmp_path / "run"
    sim.save_run(out)

    p = out / "plasticity_model.json"
    assert p.exists(), "plasticity_model.json should be written for saved runs"
    payload = json.loads(p.read_text(encoding="utf-8"))
    assert "learning_mode" in payload
    assert "gate_definition" in payload
