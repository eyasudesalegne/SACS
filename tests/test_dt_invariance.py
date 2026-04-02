import numpy as np

from brain_sim.neuromodulator import Neuromodulator
from brain_sim.region import NeuronSubclass


def _run_pop(dt: float, seed: int = 0, T: float = 0.5) -> float:
    nm = Neuromodulator(dt=dt, duration=T, rng=np.random.default_rng(seed))
    pop = NeuronSubclass(
        neuron_type="excitatory",
        count=200,
        base_params={"noise_amp": 0.0, "noise_rate": 0.0},
        neuromodulator=nm,
        compartment_idx=0,
        region_centroid=[0, 0, 0],
        rng=np.random.default_rng(seed),
    )
    # Provide a tonic bias to elicit stable spiking.
    pop.I_bias = 10.0
    t = 0.0
    steps = int(np.ceil(T / dt))
    for _ in range(steps):
        pop.step(dt, t)
        t += dt
    return float(pop.rate_ema)


def test_neuron_rate_is_reasonably_dt_invariant():
    # With substep integration, dt up to ~2ms should be close to dt=1ms for the same physical time.
    r1 = _run_pop(0.001, seed=42, T=0.5)
    r2 = _run_pop(0.002, seed=42, T=0.5)
    # Allow a moderate tolerance; we only require model meaning not to change drastically with dt.
    assert np.isfinite(r1) and np.isfinite(r2)
    if r1 > 1e-6:
        rel = abs(r2 - r1) / r1
        assert rel < 0.20


def test_neuromod_5ht_does_not_collapse():
    # Under nominal conditions 5-HT should not be multiplicatively driven to ~0.
    dt = 0.05
    nm = Neuromodulator(dt=dt, duration=10.0, rng=np.random.default_rng(1))
    ext = {k: np.zeros(nm.N, dtype=float) for k in nm.concentrations.keys() if k != "Cort"}
    for _ in range(80):  # 4 seconds
        nm.step_dt(ext, stress_input=0.2, dt=dt)
    ht = float(np.mean(nm.concentrations["5-HT"]))
    assert 0.05 <= ht <= 0.95
