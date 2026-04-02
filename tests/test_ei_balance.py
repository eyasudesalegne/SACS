import numpy as np


def _ei_spike_rates(sim) -> tuple[float, float]:
    """Return (E_hz, I_hz) computed from sim.spikes and population maps."""
    if not sim.spikes:
        return 0.0, 0.0
    sp = np.asarray(sim.spikes, dtype=float)
    gids = sp[:, 1].astype(int)
    dur = float(sim.duration)

    total_n = sum(int(ref.pop.count) for ref in sim.nodes.values())
    e_mask_total = np.zeros(int(total_n), dtype=bool)
    i_mask_total = np.zeros(int(total_n), dtype=bool)
    for node_key, ref in sim.nodes.items():
        start = int(ref.global_offset)
        end = start + int(ref.pop.count)
        if ref.pop_kind == "E":
            e_mask_total[start:end] = True
        else:
            i_mask_total[start:end] = True

    e_spk = np.sum(e_mask_total[gids])
    i_spk = np.sum(i_mask_total[gids])

    n_e = int(np.sum(e_mask_total))
    n_i = int(np.sum(i_mask_total))
    e_hz = float(e_spk) / max(1, n_e) / dur
    i_hz = float(i_spk) / max(1, n_i) / dur
    return e_hz, i_hz


def test_ei_balance_short_run_within_bounds():
    """Set 13 sanity: E/I activity should remain bounded over a short run."""

    from brain_sim.config import load_default_config
    from brain_sim.simulation import SimulationWithAnalytics

    cfg = load_default_config()
    cfg.duration = 0.05
    cfg.neuron_scale = 0.02
    cfg.seed = 123
    cfg.bg_mode = "conductance_ou"  # keep default noise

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

    e_hz, i_hz = _ei_spike_rates(sim)
    # Avoid silent collapse (both should fire) and runaway inhibition.
    assert e_hz > 0.01
    assert i_hz > 0.01
    ratio = e_hz / max(1e-9, i_hz)
    assert 0.1 < ratio < 10.0
