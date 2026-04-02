#!/usr/bin/env python3
"""
Set 3 validation: conductance-based OU background noise + correlated component.

Runs a tiny scenario (<2s):
- Excitatory population (N=8), no synapses.
- Computes mean/variance of V with bg_mode=off vs bg_mode=conductance_ou.
- Computes pairwise correlation for corr_frac=0 vs corr_frac=0.7.
"""
from __future__ import annotations

import numpy as np

from brain_sim.config import load_default_config
from brain_sim.neuromodulator import Neuromodulator
from brain_sim.region import NeuronSubclass


def _run_pop(bg_mode: str, corr_frac: float, seed: int = 0, steps: int = 800, I_bias: float | None = None) -> np.ndarray:
    cfg = load_default_config()
    dt = float(cfg.dt)

    rng = np.random.default_rng(seed)
    nm = Neuromodulator(dt=dt, duration=dt * steps, rng=rng)

    base = {
        "noise_amp": 0.0,
        "noise_rate": 0.0,
        "bg_mode": bg_mode,
        "bg_ou_mu_E": float(cfg.bg_ou.mu_E),
        "bg_ou_sigma_E": float(cfg.bg_ou.sigma_E),
        "bg_ou_tau_E_s": float(cfg.bg_ou.tau_E_s),
        "bg_ou_mu_I": float(cfg.bg_ou.mu_I),
        "bg_ou_sigma_I": float(cfg.bg_ou.sigma_I),
        "bg_ou_tau_I_s": float(cfg.bg_ou.tau_I_s),
        "bg_ou_corr_frac": float(corr_frac),
    }

    pop = NeuronSubclass(
        neuron_type="excitatory",
        count=8,
        base_params=base,
        neuromodulator=nm,
        compartment_idx=0,
        region_centroid=[0, 0, 0],
        rng=rng,
    )
    pop.I_bias = float(cfg.baseline_bias_exc) if I_bias is None else float(I_bias)

    t = 0.0
    vs = []
    for _ in range(steps):
        pop.step(dt, t)
        t += dt
        vs.append(pop.v.copy())
    return np.stack(vs, axis=0)  # [T, N]


def main() -> int:
    v_off = _run_pop(bg_mode="off", corr_frac=0.0, seed=1, steps=700)[150:]
    v_ou = _run_pop(bg_mode="conductance_ou", corr_frac=0.0, seed=1, steps=700)[150:]

    var_off = float(np.mean(np.var(v_off, axis=0)))
    var_ou = float(np.mean(np.var(v_ou, axis=0)))
    mean_off = float(np.mean(v_off))
    mean_ou = float(np.mean(v_ou))

    print("=== Background OU variance check ===")
    print(f"V mean(off)={mean_off:.3f} mV | var(off)={var_off:.6f}")
    print(f"V mean(ou) ={mean_ou:.3f} mV | var(ou) ={var_ou:.6f}")
    print(f"variance gain: {var_ou/(var_off+1e-12):.2f}x")

    v0 = _run_pop(bg_mode="conductance_ou", corr_frac=0.0, seed=2, steps=800, I_bias=2.0)[200:]
    v1 = _run_pop(bg_mode="conductance_ou", corr_frac=0.7, seed=2, steps=800, I_bias=2.0)[200:]

    c0 = float(np.corrcoef(v0[:, 0], v0[:, 1])[0, 1])
    c1 = float(np.corrcoef(v1[:, 0], v1[:, 1])[0, 1])

    print("\n=== Correlated component check ===")
    print(f"corr_frac=0.0: corr(V0,V1)={c0:.3f}")
    print(f"corr_frac=0.7: corr(V0,V1)={c1:.3f}")

    ok = (var_ou > var_off + 1e-4) and (c1 > c0 + 0.1)
    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
