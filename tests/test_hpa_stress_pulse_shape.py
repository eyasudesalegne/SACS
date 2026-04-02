import numpy as np

from brain_sim.neuromodulator import HPAAxis


def test_hpa_stress_pulse_shape():
    hpa = HPAAxis(
        enabled=True,
        hpa_substep_s=0.5,
        circadian_base=0.2,
        circadian_amp=0.0,  # isolate pulse shape
        circadian_phase_h=8.0,
        tau_rise_s=10.0,
        tau_decay_s=60.0,
        gain=0.08,
        decay=0.005,
        feedback=0.5,
    )

    dt = 1.0
    T = 400.0
    n = int(T / dt)

    pulse_on = 50.0
    pulse_off = 70.0

    cort = np.zeros(n, dtype=float)
    t = 0.0
    for i in range(n):
        s = 1.0 if (pulse_on <= t < pulse_off) else 0.0
        cort[i] = hpa.step_dt(s, dt)
        t += dt

    baseline = float(np.mean(cort[: int(pulse_on / dt)]))
    onset_idx = int(pulse_on / dt)
    peak_idx = int(np.argmax(cort))

    # No instantaneous jump at onset (kernel filters stress)
    assert cort[onset_idx] < baseline + 0.005

    # Cortisol rises after onset
    assert float(np.max(cort[onset_idx:onset_idx + 30])) > baseline + 0.005

    # Peak occurs after pulse begins (not instantaneous)
    assert peak_idx > onset_idx

    # After pulse ends, cortisol should begin to decay
    end_idx = int(pulse_off / dt)
    # Compare later value to peak
    later_idx = min(n - 1, end_idx + 120)
    assert cort[later_idx] < cort[peak_idx] - 0.005
