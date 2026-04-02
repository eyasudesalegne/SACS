from __future__ import annotations

import numpy as np

from brain_sim.plasticity import PlasticityConfig, PlasticityController
from brain_sim.simulation import SimulationWithAnalytics


def test_learning_mode_forces_plasticity_off_by_default():
    # Even if legacy plasticity_enabled is True, learning_mode=False should force updates OFF.
    sim = SimulationWithAnalytics(
        duration=0.01,
        dt=0.001,
        seed=0,
        plasticity_enabled=True,
        learning_mode=False,
    )
    assert sim.learning_mode is False
    assert sim.plasticity_enabled is False


def test_phasic_gate_is_deterministic_and_decays():
    cfg = PlasticityConfig.from_dict(
        {
            "mode": "three_factor",
            "three_factor": {
                "phasic": {
                    "enabled": True,
                    "drive": "amyg_rate_hz",
                    "threshold": 10.0,
                    "amp": 1.0,
                    "tau_s": 0.2,
                    "refractory_s": 0.5,
                }
            },
        }
    )
    ctl = PlasticityController(cfg)

    dt = 0.1
    # Trigger once
    g0 = ctl.update_phasic_gate(drive_value=20.0, dt=dt)
    # Should be positive after trigger and decay step
    assert g0 > 0.0

    # During refractory, additional triggers should not stack immediately
    g1 = ctl.update_phasic_gate(drive_value=20.0, dt=dt)
    assert g1 <= g0

    # After enough time, gate decays toward 0
    for _ in range(30):
        ctl.update_phasic_gate(drive_value=0.0, dt=dt)
    assert ctl.update_phasic_gate(drive_value=0.0, dt=dt) < 1e-3

    # Determinism: reset and replay same sequence -> same first value
    ctl.reset_phasic()
    g0b = ctl.update_phasic_gate(drive_value=20.0, dt=dt)
    assert np.isclose(g0, g0b, rtol=0, atol=1e-9)
