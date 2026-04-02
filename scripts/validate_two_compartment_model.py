#!/usr/bin/env python3
import numpy as np

from brain_sim.neuromodulator import Neuromodulator
from brain_sim.region import NeuronSubclass


def main():
    dt = 1e-3
    steps = 250
    rng = np.random.default_rng(0)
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

    pop = NeuronSubclass("excitatory", 32, base_params, neuromod, compartment_idx=0, rng=rng)

    spikes = 0
    vs = []
    vd = []
    for k in range(steps):
        fired = pop.step(dt, k * dt)
        spikes += int(np.asarray(fired).size)
        vs.append(float(np.mean(pop.v)))
        vd.append(float(np.mean(pop.v_dend)))

    dur = dt * steps
    rate_hz = spikes / (pop.count * dur)

    print("two_compartment validation")
    print(f"duration_s: {dur:.3f} | dt_s: {dt:.4f} | n: {pop.count}")
    print(f"spikes: {spikes} | rate_hz: {rate_hz:.2f}")
    print(f"soma mean(V): {np.mean(vs):.3f} mV | var(V): {np.var(vs):.3f}")
    print(f"dend mean(V): {np.mean(vd):.3f} mV | var(V): {np.var(vd):.3f}")
    print(f"finite check: soma={np.isfinite(pop.v).all()} dend={np.isfinite(pop.v_dend).all()} u={np.isfinite(pop.u).all()}")


if __name__ == "__main__":
    main()
