import numpy as np


def _run_short(seed: int, dt: float):
    from brain_sim.config import load_default_config
    from brain_sim.simulation import SimulationWithAnalytics

    cfg = load_default_config()
    cfg.duration = 0.05
    cfg.neuron_scale = 0.02
    cfg.seed = seed
    cfg.dt = dt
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
    # Summary: mean network firing rate
    total_n = sum(int(ref.pop.count) for ref in sim.nodes.values())
    sp = np.asarray(sim.spikes, dtype=float) if sim.spikes else np.zeros((0, 2), dtype=float)
    mean_hz = float(sp.shape[0]) / max(1, total_n) / float(sim.duration)
    return mean_hz


def test_dt_invariance_biology_summary_metric_close():
    """Set 13 sanity: halving dt should not radically change short-run mean firing."""

    hz1 = _run_short(seed=7, dt=0.002)
    hz2 = _run_short(seed=7, dt=0.001)
    # Allow modest differences; neuron dynamics are substepped, synapses are outer-dt.
    if max(hz1, hz2) < 1e-6:
        # If the network is essentially silent, treat as a failure elsewhere.
        assert False, "network produced ~zero spikes in dt invariance test"
    rel = abs(hz1 - hz2) / max(hz1, hz2)
    assert rel < 0.35, f"dt sensitivity too high: 2ms={hz1:.3f}Hz, 1ms={hz2:.3f}Hz, rel={rel:.3f}"
