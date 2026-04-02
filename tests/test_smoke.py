from brain_sim.simulation import SimulationWithAnalytics


def test_smoke_run_small():
    sim = SimulationWithAnalytics(
        dt=0.005,
        duration=0.05,
        neuron_scale=0.02,
        max_synapses_per_pre=3,
        max_post_samples=10,
        log_every_steps=0,
        record_weights_every_steps=1,
        plasticity_enabled=False,
        seed=0,
    )
    sim.run(run_analytics=False)
    assert len(sim.regions) > 0
    assert len(sim.synapses) > 0
    assert isinstance(sim.spikes, list)
    assert "mean_weight" in sim.metrics
