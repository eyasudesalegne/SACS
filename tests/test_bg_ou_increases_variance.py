import numpy as np

from brain_sim.region import NeuronSubclass


class _DummyNeuromodulator:
    def __init__(self):
        self.concentrations = {"DA": np.array([0.2], dtype=float), "5-HT": np.array([0.2], dtype=float)}
    def get_receptor_activation(self, neuromod: str, receptor: str):
        return np.array([0.0], dtype=float)


def _run_trace(bg_mode: str, seed: int, steps: int = 600, dt: float = 1e-3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    nm = _DummyNeuromodulator()

    base = {
        "noise_amp": 0.0,
        "noise_rate": 0.0,
        "bg_mode": bg_mode,
        "bg_ou_mu_E": 0.0,
        "bg_ou_sigma_E": 0.0030,
        "bg_ou_tau_E_s": 0.05,
        "bg_ou_mu_I": 0.0,
        "bg_ou_sigma_I": 0.0020,
        "bg_ou_tau_I_s": 0.05,
        "bg_ou_corr_frac": 0.0,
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
    # Use a low bias to avoid spiking-driven variance dominating the OU effect
    pop.I_bias = 2.0

    t = 0.0
    vs = []
    for _ in range(steps):
        pop.step(dt, t)
        t += dt
        vs.append(pop.v.copy())
    return np.stack(vs, axis=0)  # [T, N]


def test_bg_ou_increases_voltage_variance_without_large_mean_shift():
    v_off = _run_trace("off", seed=123, steps=600)
    v_ou = _run_trace("conductance_ou", seed=123, steps=600)

    # Use a short burn-in
    v_off = v_off[100:]
    v_ou = v_ou[100:]

    var_off = float(np.mean(np.var(v_off, axis=0)))
    var_ou = float(np.mean(np.var(v_ou, axis=0)))

    mean_off = float(np.mean(v_off))
    mean_ou = float(np.mean(v_ou))

    # Variance should clearly increase with OU background
    assert var_ou > var_off + 1e-3

    # Mean should not shift unrealistically (keep within 20 mV)
    assert abs(mean_ou - mean_off) < 20.0
