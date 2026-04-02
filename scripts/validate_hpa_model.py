#!/usr/bin/env python3
"""Validate Set 10 HPA model quickly (<2s).

Runs:
- circadian baseline range check
- stress pulse shape summary (peak time/magnitude, decay)
- dt invariance check (1ms vs 2ms outer dt)
"""
from __future__ import annotations

import numpy as np

# Allow running as a script without installation
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from brain_sim.neuromodulator import HPAAxis  # noqa: E402


def circadian_range_demo():
    hpa = HPAAxis(enabled=False, circadian_base=0.2, circadian_amp=0.05, circadian_phase_h=8.0)
    dt = 600.0  # 10 minutes
    T = 24 * 3600.0
    vals = []
    t = 0.0
    while t < T:
        vals.append(hpa.circadian(t))
        t += dt
    vals = np.asarray(vals)
    print(f"Circadian baseline: min={vals.min():.4f} max={vals.max():.4f} (base=0.2 amp=0.05)")


def pulse_demo():
    hpa = HPAAxis(
        enabled=True,
        hpa_substep_s=0.5,
        circadian_base=0.2,
        circadian_amp=0.0,
        tau_rise_s=10.0,
        tau_decay_s=60.0,
        gain=0.08,
        decay=0.005,
        feedback=0.5,
    )
    dt = 1.0
    T = 400.0
    pulse_on = 50.0
    pulse_off = 70.0

    cort = []
    t = 0.0
    while t < T:
        s = 1.0 if (pulse_on <= t < pulse_off) else 0.0
        cort.append(hpa.step_dt(s, dt))
        t += dt

    cort = np.asarray(cort)
    baseline = float(np.mean(cort[: int(pulse_on / dt)]))
    peak_idx = int(np.argmax(cort))
    peak_t = peak_idx * dt
    peak_val = float(cort[peak_idx])
    end_idx = int(pulse_off / dt)
    later_idx = min(len(cort) - 1, end_idx + 120)
    print(f"Stress pulse: baseline={baseline:.4f} peak={peak_val:.4f} at t={peak_t:.1f}s (on={pulse_on}s off={pulse_off}s)")
    print(f"Post-pulse decay: value at t={later_idx*dt:.1f}s is {float(cort[later_idx]):.4f} (ratio={float(cort[later_idx]/peak_val):.3f})")


def dt_invariance_demo():
    def stress(t):
        return 1.0 if 2.0 <= t < 4.0 else 0.0

    cfg = dict(
        enabled=True,
        hpa_substep_s=0.5,
        circadian_base=0.2,
        circadian_amp=0.02,
        circadian_phase_h=8.0,
        tau_rise_s=5.0,
        tau_decay_s=20.0,
        gain=0.08,
        decay=0.01,
        feedback=0.75,
    )
    hpa1 = HPAAxis(**cfg)
    hpa2 = HPAAxis(**cfg)

    T = 8.0
    dt1 = 0.001
    dt2 = 0.002

    c1 = []
    t = 0.0
    while t < T - 1e-12:
        c1.append(hpa1.step_dt(stress(t), dt1))
        t += dt1
    c1 = np.asarray(c1)

    c2 = []
    t = 0.0
    while t < T - 1e-12:
        c2.append(hpa2.step_dt(stress(t), dt2))
        t += dt2
    c2 = np.asarray(c2)

    c1_ds = c1[::2][: len(c2)]
    mae = float(np.mean(np.abs(c1_ds - c2)))
    final_diff = float(abs(c1_ds[-1] - c2[-1]))
    print(f"DT invariance: MAE={mae:.6f} final_diff={final_diff:.6f} (dt=1ms vs 2ms)")


if __name__ == "__main__":
    circadian_range_demo()
    pulse_demo()
    dt_invariance_demo()
