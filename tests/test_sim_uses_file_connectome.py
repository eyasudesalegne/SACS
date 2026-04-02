from __future__ import annotations

import json
from pathlib import Path

from brain_sim.config import load_default_config
from brain_sim.simulation import SimulationWithAnalytics


def test_simulation_uses_file_connectome(tmp_path: Path) -> None:
    # Minimal connectome file with a single typed edge.
    conn = [
        {
            "pre_region": "LA_E",
            "post_region": "LA_I",
            "pre_cell_type": "E",
            "synapse_type": "AMPA_NMDA",
            "w_mean": 0.5,
            "w_std": 0.1,
            "p_conn": 1.0,
            "delay_ms_mean": 2.0,
            "delay_ms_std": 0.1,
        }
    ]
    p = tmp_path / "conn.json"
    p.write_text(json.dumps(conn), encoding="utf-8")

    cfg = load_default_config()
    cfg.duration = 0.01
    cfg.neuron_scale = 0.0  # ensure very fast build (0-neuron populations)
    cfg.connectome.source = "file"
    cfg.connectome.path = str(p)

    sim = SimulationWithAnalytics(
        dt=cfg.dt,
        duration=cfg.duration,
        seed=cfg.seed,
        neuron_scale=cfg.neuron_scale,
        max_synapses_per_pre=cfg.max_synapses_per_pre,
        max_post_samples=cfg.max_post_samples,
        plasticity_enabled=False,
        log_every_steps=0,
        record_weights_every_steps=0,
        homeo_every_steps=0,
        connectome_mode=cfg.connectome_mode,
        connectome_path=cfg.connectome_path,
        connectome_cfg=cfg.connectome,
        physiology_time_scale=cfg.physiology_time_scale,
        baseline_bias_exc=cfg.baseline_bias_exc,
        baseline_bias_inh=cfg.baseline_bias_inh,
        synapses_cfg=cfg.synapses,
        bg_mode=cfg.bg_mode,
        bg_ou=cfg.bg_ou,
        subtypes_cfg=cfg.subtypes,
        neuron_model=cfg.neuron_model,
        two_compartment=cfg.two_compartment,
        synapse_routing=cfg.synapse_routing,
    )

    assert len(sim.connectome_edges) == 1
    assert sim.connectome_edges[0].pre_region == "LA_E"