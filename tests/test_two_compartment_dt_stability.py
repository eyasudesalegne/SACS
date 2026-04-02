import numpy as np

from brain_sim.neuromodulator import Neuromodulator
from brain_sim.region import NeuronSubclass


def _run(dt: float, steps: int, seed: int):
    rng = np.random.default_rng(seed)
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
        "I_bias": 22.0,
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

    pop = NeuronSubclass("excitatory", 16, base_params, neuromod, compartment_idx=0, rng=rng)

    total = 0
    vs = []
    vd = []
    for k in range(steps):
        fired = pop.step(dt, k * dt)
        total += int(np.asarray(fired).size)
        vs.append(float(np.mean(pop.v)))
        vd.append(float(np.mean(pop.v_dend)))

    duration = dt * steps
    rate_hz = total / (pop.count * duration)
    return rate_hz, float(np.mean(vs)), float(np.mean(vd))


def test_two_compartment_dt_stability_bounded_drift():
    # Compare dt vs dt/2 with same parameters; results should be broadly similar.
    r1, v1s, v1d = _run(dt=1e-3, steps=300, seed=2)
    r2, v2s, v2d = _run(dt=5e-4, steps=600, seed=2)

    assert np.isfinite([r1, r2, v1s, v2s, v1d, v2d]).all()
    # Rate within a reasonable tolerance (substepping should keep this close).
    if r1 > 0:
        assert abs(r2 - r1) / r1 < 0.5
    # Mean voltages should not drift wildly.
    assert abs(v2s - v1s) < 10.0
    assert abs(v2d - v1d) < 10.0
