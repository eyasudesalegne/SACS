import numpy as np

from brain_sim.region import NeuronSubclass


class _DummyNeuromodulator:
    def __init__(self):
        self.concentrations = {"DA": np.array([0.2], dtype=float), "5-HT": np.array([0.2], dtype=float)}
    def get_receptor_activation(self, neuromod: str, receptor: str):
        return np.array([0.0], dtype=float)


def _corr_for(corr_frac: float, seed: int = 0, steps: int = 700, dt: float = 1e-3) -> float:
    rng = np.random.default_rng(seed)
    nm = _DummyNeuromodulator()

    base = {
        "noise_amp": 0.0,
        "noise_rate": 0.0,
        "bg_mode": "conductance_ou",
        "bg_ou_mu_E": 0.0,
        "bg_ou_sigma_E": 0.0030,
        "bg_ou_tau_E_s": 0.05,
        "bg_ou_mu_I": 0.0,
        "bg_ou_sigma_I": 0.0020,
        "bg_ou_tau_I_s": 0.05,
        "bg_ou_corr_frac": float(corr_frac),
    }

    pop = NeuronSubclass(
        neuron_type="excitatory",
        count=2,
        base_params=base,
        neuromodulator=nm,
        compartment_idx=0,
        region_centroid=[0, 0, 0],
        rng=rng,
    )
    pop.I_bias = 2.0

    t = 0.0
    v0 = []
    v1 = []
    for _ in range(steps):
        pop.step(dt, t)
        t += dt
        v0.append(float(pop.v[0]))
        v1.append(float(pop.v[1]))

    v0 = np.asarray(v0)[150:]
    v1 = np.asarray(v1)[150:]
    c = float(np.corrcoef(v0, v1)[0, 1])
    return c


def test_bg_ou_corr_increases_pairwise_corr():
    c0 = _corr_for(0.0, seed=7)
    c1 = _corr_for(0.7, seed=7)

    assert np.isfinite(c0) and np.isfinite(c1)
    # Correlation should be meaningfully higher with correlated component
    assert c1 > c0 + 0.15
