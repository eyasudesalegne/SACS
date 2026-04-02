import numpy as np

from brain_sim.simulation import SimulationWithAnalytics


def _run_small(seed: int) -> SimulationWithAnalytics:
    """Fast deterministic run used for regression tests."""
    sim = SimulationWithAnalytics(
        dt=0.005,
        duration=0.2,
        neuron_scale=0.02,
        max_synapses_per_pre=3,
        max_post_samples=12,
        log_every_steps=0,
        record_weights_every_steps=1,
        homeo_every_steps=10,
        plasticity_enabled=True,
        seed=seed,
    )
    sim.run(run_analytics=False)
    return sim


def test_stability_and_bounds_under_fixed_seed():
    sim = _run_small(123)

    # Rates are finite and within a broad physiological sanity range.
    for region in sim.regions.values():
        for pop in region.populations:
            assert np.isfinite(pop.rate_ema)
            assert 0.0 <= float(pop.rate_ema) < 500.0

    # Weights remain clipped to configured bounds under STDP + homeostasis.
    wmin = float(sim.synapse_params.w_min)
    wmax = float(sim.synapse_params.w_max)
    for blk in sim.synapse_blocks:
        w = blk.matrix.w
        assert np.all(w >= wmin - 1e-6)
        assert np.all(w <= wmax + 1e-6)


def test_deterministic_metrics_same_seed():
    s1 = _run_small(123)
    s2 = _run_small(123)

    assert s1.metrics["spike_count"] == s2.metrics["spike_count"]
    assert np.allclose(
        np.asarray(s1.metrics["mean_weight"], dtype=float),
        np.asarray(s2.metrics["mean_weight"], dtype=float),
        atol=0.0,
        rtol=0.0,
    )


def test_seed_changes_outputs():
    s1 = _run_small(123)
    s3 = _run_small(124)

    same_spikes = s1.metrics["spike_count"] == s3.metrics["spike_count"]
    same_w = np.allclose(
        np.asarray(s1.metrics["mean_weight"], dtype=float),
        np.asarray(s3.metrics["mean_weight"], dtype=float),
        atol=0.0,
        rtol=0.0,
    )
    if same_spikes and same_w:
        raise AssertionError(
            "Different seeds produced identical spike_count and mean_weight sequences; expected divergence."
        )
