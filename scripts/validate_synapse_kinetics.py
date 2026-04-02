#!/usr/bin/env python3
"""Quick sanity checks for Set 2 synapse kinetics.

Runs in <2s:
- AMPA bi-exponential PSP shape: rise then decay
- NMDA Mg-block voltage dependence
"""

from __future__ import annotations

import numpy as np

import sys
from pathlib import Path

# Allow running from a source checkout without installation
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain_sim.config import load_config
from brain_sim.neuromodulator import Neuromodulator
from brain_sim.region import NeuronSubclass


def main() -> int:
    cfg = load_config("default")
    dt = float(getattr(cfg, "dt", 1e-3))
    syn = getattr(cfg, "synapses", None)

    # Build a single-neuron population with synapse kinetics from config
    nm = Neuromodulator(dt, duration=0.5)

    base_params = {
        "noise_amp": 0.0,
        "noise_rate": 0.0,
    }
    if syn is not None:
        base_params.update(
            {
                "tau_ampa_rise": float(syn.ampa.tau_rise_s),
                "tau_ampa_decay": float(syn.ampa.tau_decay_s),
                "tau_nmda_rise": float(syn.nmda.tau_rise_s),
                "tau_nmda_decay": float(syn.nmda.tau_decay_s),
                "tau_gaba_rise": float(syn.gaba.tau_rise_s),
                "tau_gaba_decay": float(syn.gaba.tau_decay_s),
                "nmda_mg_mM": float(syn.nmda.mg_mM),
                "saturation_enabled": bool(syn.saturation.enabled),
                "g_max_ampa": float(syn.saturation.g_max_ampa),
                "g_max_nmda": float(syn.saturation.g_max_nmda),
                "g_max_gaba": float(syn.saturation.g_max_gaba),
            }
        )

    pop = NeuronSubclass("excitatory", 1, base_params, nm, compartment_idx=0)

    # Inject one "spike arrival" into AMPA rise state
    pop.x_ampa[0] += 1.0

    n_steps = 201
    g = np.zeros(n_steps, dtype=float)
    # Record baseline at t=0 (before any integration)
    g[0] = float(pop.g_ampa[0])
    for t in range(1, n_steps):
        pop._update_conductances_biexp(dt)
        g[t] = float(pop.g_ampa[0])

    peak_idx = int(np.argmax(g))
    peak_t = peak_idx * dt
    peak = float(g[peak_idx])
    decay_ratio = float(g[-1] / peak) if peak > 0 else float("inf")

    print("[AMPA] peak_time_s=%.6f peak=%.6g decay_ratio(end/peak)=%.6g" % (peak_t, peak, decay_ratio))

    # NMDA Mg block at two voltages
    b = pop._nmda_gate(np.array([-70.0, -30.0], dtype=float))
    print("[NMDA] Mg_block B(-70mV)=%.6g  B(-30mV)=%.6g" % (float(b[0]), float(b[1])))

    ok = True
    if not (peak_idx > 0 and peak > 0.0 and decay_ratio < 1.0):
        ok = False
    if not (float(b[1]) > float(b[0]) and 0.0 < float(b[0]) <= 1.0 and 0.0 < float(b[1]) <= 1.0):
        ok = False

    print("PASS" if ok else "FAIL")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
