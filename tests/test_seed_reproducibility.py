import numpy as np


def _run_spikes(seed: int) -> np.ndarray:
    from brain_sim.config import load_default_config
    from brain_sim.simulation import SimulationWithAnalytics

    cfg = load_default_config()
    cfg.duration = 0.05
    cfg.neuron_scale = 0.02
    cfg.seed = seed
    cfg.plasticity_enabled = False

    sim = SimulationWithAnalytics(
        dt=cfg.dt,
        duration=cfg.duration,
        seed=cfg.seed,
        neuron_scale=cfg.neuron_scale,
        plasticity_enabled=False,
        plasticity=cfg.plasticity,
        neuromod=cfg.neuromod,
        hpa=cfg.hpa,
        index=cfg.index,
        treatment=cfg.treatment,
        cell_types=cfg.cell_types,
        bg_mode=cfg.bg_mode,
        bg_ou=cfg.bg_ou,
        subtypes_cfg=cfg.subtypes,
        neuron_model=cfg.neuron_model,
        two_compartment=cfg.two_compartment,
        synapse_routing=cfg.synapse_routing,
        connectome_mode=cfg.connectome_mode,
        connectome_path=cfg.connectome_path,
        connectome_cfg=cfg.connectome,
        synapses_cfg=cfg.synapses,
        baseline_bias_exc=cfg.baseline_bias_exc,
        baseline_bias_inh=cfg.baseline_bias_inh,
        max_synapses_per_pre=6,
        max_post_samples=40,
    )
    sim.run(run_analytics=False)
    if not sim.spikes:
        return np.zeros((0, 2), dtype=float)
    return np.asarray(sim.spikes, dtype=float)


def test_seed_reproducibility_same_seed_identical_spikes():
    """Set 13 sanity: same seed should reproduce identical spike events."""

    s1 = _run_spikes(seed=202)
    s2 = _run_spikes(seed=202)
    assert s1.shape == s2.shape
    assert np.allclose(s1, s2)
