import numpy as np

from brain_sim.neuromodulator import Neuromodulator
from brain_sim.region import NeuronSubclass


def test_two_compartment_spiking_sanity_no_nans():
    dt = 1e-3
    steps = 300
    rng = np.random.default_rng(1)
    neuromod = Neuromodulator(dt, dt * steps, rng=rng)

    base_params = {
        "noise_amp": 0.0,
        "noise_rate": 0.0,
        "bg_mode": "off",
        "neuron_model": "two_compartment",
        "two_compartment_coupling_g": 0.05,
        "two_compartment_dend_tau_s": 0.02,
        "two_compartment_substeps": 5,
        "two_compartment_nmda_nl_enabled": False,
        "I_bias": 24.0,
        "E_ampa": 0.0,
        "E_nmda": 0.0,
        "E_gaba": -70.0,
        "tau_ampa_rise": 1e-3,
        "tau_ampa_decay": 5e-3,
        "tau_nmda_rise": 5e-3,
        "tau_nmda_decay": 0.1,
        "tau_gaba_rise": 1e-3,
        "tau_gaba_decay": 1e-2,
        "nmda_mg_mM": 1.0,
        "saturation_enabled": False,
        "subtype": "RS",
        "subtype_min_isi_ms": 15.0,
        "subtype_abs_refractory_ms": 10.0,
        "subtype_na_inact_tau_ms": 30.0,
        "subtype_na_spike_drop": 0.6,
        "subtype_na_min": 0.1,
    }

    pop = NeuronSubclass("excitatory", 32, base_params, neuromod, compartment_idx=0, rng=rng)

    total = 0
    for k in range(steps):
        fired = pop.step(dt, k * dt)
        total += int(np.asarray(fired).size)

    assert total > 0
    assert np.isfinite(pop.v).all()
    assert np.isfinite(pop.v_dend).all()
    assert np.isfinite(pop.u).all()
