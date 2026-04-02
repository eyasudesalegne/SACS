import numpy as np

from brain_sim.neuromodulator import Neuromodulator
from brain_sim.region import NeuronSubclass


def test_nmda_mgblock_increases_with_depolarization():
    dt = 1e-3
    nm = Neuromodulator(dt, duration=0.01)

    pop = NeuronSubclass(
        "excitatory",
        1,
        {
            "noise_amp": 0.0,
            "noise_rate": 0.0,
            "tau_ampa_rise": 0.001,
            "tau_ampa_decay": 0.005,
            "tau_nmda_rise": 0.005,
            "tau_nmda_decay": 0.1,
            "tau_gaba_rise": 0.001,
            "tau_gaba_decay": 0.01,
            "nmda_mg_mM": 1.0,
        },
        nm,
        0,
        [0],
    )

    b = pop._nmda_gate(np.array([-70.0, -30.0], dtype=float))
    assert float(b[1]) > float(b[0])
    assert 0.0 < float(b[0]) <= 1.0
    assert 0.0 < float(b[1]) <= 1.0
