import numpy as np

from brain_sim.neuromodulator import HPAAxis


def test_hpa_dt_invariance():
    # Deterministic HPA model: no noise terms exist in HPAAxis; dt invariance is achieved via internal substepping.
    hpa_a = HPAAxis(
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
    hpa_b = HPAAxis(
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

    # Stress input: brief pulse.
    def stress(t):
        return 1.0 if 2.0 <= t < 4.0 else 0.0

    T = 8.0

    dt1 = 0.001
    dt2 = 0.002

    n1 = int(np.round(T / dt1))
    n2 = int(np.round(T / dt2))

    c1 = np.zeros(n1, dtype=float)
    c2 = np.zeros(n2, dtype=float)

    t = 0.0
    for i in range(n1):
        c1[i] = hpa_a.step_dt(stress(t), dt1)
        t += dt1

    t = 0.0
    for i in range(n2):
        c2[i] = hpa_b.step_dt(stress(t), dt2)
        t += dt2

    # Compare at common timestamps (every dt2 step corresponds to 2 dt1 steps)
    c1_ds = c1[::2][: len(c2)]
    mae = float(np.mean(np.abs(c1_ds - c2)))
    final_diff = float(abs(c1_ds[-1] - c2[-1]))

    # Tight tolerances because internal substep dominates the dynamics.
    assert mae < 1e-4
    assert final_diff < 2e-4
