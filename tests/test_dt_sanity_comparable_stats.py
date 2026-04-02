import numpy as np

from brain_sim.config import load_config
from brain_sim.simulation import SimulationWithAnalytics


def _run_short(dt: float, seed: int = 123):
    cfg = load_config("default")
    duration = 0.12

    sim = SimulationWithAnalytics(
        dt=dt,
        duration=duration,
        seed=seed,
        neuron_scale=0.08,
        max_synapses_per_pre=6,
        max_post_samples=40,
        plasticity_enabled=False,
        log_every_steps=0,
        record_weights_every_steps=0,
        homeo_every_steps=1000,
        connectome_mode=cfg.connectome_mode,
        connectome_path=cfg.connectome_path,
        physiology_time_scale=cfg.physiology_time_scale,
        baseline_bias_exc=cfg.baseline_bias_exc,
        baseline_bias_inh=cfg.baseline_bias_inh,
        synapses_cfg=cfg.synapses,
        bg_mode="off",  # remove stochastic OU term for dt comparability
        bg_ou=cfg.bg_ou,
        subtypes_cfg=cfg.subtypes,
        neuron_model=cfg.neuron_model,
        two_compartment=cfg.two_compartment,
        synapse_routing=cfg.synapse_routing,
    )

    sim.run(run_analytics=False)

    total_neurons = sum(int(p.count) for r in sim.regions.values() for p in r.populations)
    total_spikes = len(sim.spikes)
    spike_rate_hz = total_spikes / max(1, total_neurons) / duration

    # Mean soma voltage at end (across all populations)
    vs = []
    for r in sim.regions.values():
        for p in r.populations:
            vs.append(np.mean(p.v))
    mean_v = float(np.mean(vs)) if vs else 0.0

    return spike_rate_hz, mean_v


def test_dt_halving_yields_comparable_summary_stats():
    cfg = load_config("default")
    dt = float(cfg.dt)

    r1, v1 = _run_short(dt, seed=123)
    r2, v2 = _run_short(dt / 2.0, seed=123)

    # Spike-rate agreement: allow moderate drift, but not orders of magnitude.
    # Tolerance chosen to be robust across platforms while still catching unit mistakes.
    tol_rate = max(5.0, 0.25 * max(abs(r1), 1e-9))
    assert abs(r2 - r1) <= tol_rate

    # Mean voltage agreement: should not drift dramatically with dt halving.
    assert abs(v2 - v1) <= 5.0
