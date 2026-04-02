import numpy as np

from brain_sim.region import NeuronSubclass


class DummyNeuromod:
    def get_receptor_activation(self, *args, **kwargs):
        # Single compartment
        return np.array([0.0])


def _run_spike_count(neuron_type: str, base_params: dict, duration_s: float = 1.0, dt: float = 1e-3, seed: int = 0) -> int:
    rng = np.random.default_rng(seed)
    pop = NeuronSubclass(neuron_type, 1, base_params, DummyNeuromod(), compartment_idx=0, rng=rng)
    t = 0.0
    spikes = 0
    n_steps = int(round(duration_s / dt))
    for _ in range(n_steps):
        fired = pop.step(dt, t)
        spikes += int(fired.size)
        t += dt
    return spikes


def test_fs_can_exceed_100_hz_under_strong_drive():
    """FS inhibitory should allow >100 Hz when driven strongly (Set 4)."""
    base = {
        "I_bias": 50.0,
        "noise_amp": 0.0,
        "noise_rate": 0.0,
        "bg_mode": "off",
        # Set 4: subtype params
        "subtype": "FS",
        "subtype_min_isi_ms": 5.0,
        "subtype_abs_refractory_ms": 2.0,
        "subtype_na_inact_tau_ms": 10.0,
        "subtype_na_spike_drop": 0.2,
        "subtype_na_min": 0.2,
    }

    spikes = _run_spike_count("inhibitory", base, duration_s=1.0, dt=1e-3, seed=0)
    rate = spikes / 1.0
    assert rate > 100.0, f"Expected >100 Hz for FS under strong drive, got {rate:.1f} Hz"
