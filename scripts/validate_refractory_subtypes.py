"""Set 4 validation: subtype-specific dynamic refractory.

Runs two tiny single-neuron scenarios (RS vs FS) with strong constant drive.
Prints achieved firing rates, observed minimum ISI, and summary of the sodium
availability proxy (h_na).

Expected:
- FS (inhibitory) can exceed 100 Hz under strong drive
- RS (excitatory) remains more limited

Runtime: < 2 seconds
"""

from __future__ import annotations

import numpy as np

from brain_sim.config import load_config
from brain_sim.region import NeuronSubclass


class DummyNeuromod:
    def get_receptor_activation(self, *args, **kwargs):
        return np.array([0.0])


def _run(neuron_type: str, base: dict, duration_s: float = 1.0, dt: float = 1e-3, seed: int = 0):
    rng = np.random.default_rng(seed)
    pop = NeuronSubclass(neuron_type, 1, base, DummyNeuromod(), compartment_idx=0, rng=rng)
    t = 0.0
    spike_times = []
    steps = int(round(duration_s / dt))
    for _ in range(steps):
        fired = pop.step(dt, t)
        if fired.size:
            spike_times.append(t)
        t += dt

    spike_times = np.asarray(spike_times, dtype=float)
    rate = float(spike_times.size) / duration_s if duration_s > 0 else 0.0
    min_isi = float(np.min(np.diff(spike_times))) if spike_times.size >= 2 else float('nan')
    h_mean = float(np.mean(pop.h_na)) if hasattr(pop, 'h_na') else float('nan')
    h_min = float(np.min(pop.h_na)) if hasattr(pop, 'h_na') else float('nan')
    return rate, min_isi, h_mean, h_min


def main():
    cfg = load_config("default")
    sub = cfg.run.subtypes

    rs_name = str(sub.mapping.get("E", "RS"))
    fs_name = str(sub.mapping.get("I", "FS"))
    rs = sub.params.get(rs_name)
    fs = sub.params.get(fs_name)

    I_bias = 50.0

    rs_base = {
        "I_bias": I_bias,
        "noise_amp": 0.0,
        "noise_rate": 0.0,
        "bg_mode": "off",
        "subtype": rs_name,
        "subtype_min_isi_ms": rs.min_isi_ms,
        "subtype_abs_refractory_ms": rs.abs_refractory_ms,
        "subtype_na_inact_tau_ms": rs.na_inact_tau_ms,
        "subtype_na_spike_drop": rs.na_spike_drop,
        "subtype_na_min": rs.na_min,
    }

    fs_base = {
        "I_bias": I_bias,
        "noise_amp": 0.0,
        "noise_rate": 0.0,
        "bg_mode": "off",
        "subtype": fs_name,
        "subtype_min_isi_ms": fs.min_isi_ms,
        "subtype_abs_refractory_ms": fs.abs_refractory_ms,
        "subtype_na_inact_tau_ms": fs.na_inact_tau_ms,
        "subtype_na_spike_drop": fs.na_spike_drop,
        "subtype_na_min": fs.na_min,
    }

    rs_rate, rs_min_isi, rs_h_mean, rs_h_min = _run("excitatory", rs_base)
    fs_rate, fs_min_isi, fs_h_mean, fs_h_min = _run("inhibitory", fs_base)

    print("=== Set 4: refractory subtype validation ===")
    print(f"RS subtype='{rs_name}': rate={rs_rate:.1f} Hz | min_isi={rs_min_isi*1000:.2f} ms | h_mean={rs_h_mean:.3f} h_min={rs_h_min:.3f}")
    print(f"FS subtype='{fs_name}': rate={fs_rate:.1f} Hz | min_isi={fs_min_isi*1000:.2f} ms | h_mean={fs_h_mean:.3f} h_min={fs_h_min:.3f}")

    if fs_rate <= 100.0:
        raise SystemExit("FAIL: FS did not exceed 100 Hz under strong drive")
    print("PASS")


if __name__ == "__main__":
    main()
