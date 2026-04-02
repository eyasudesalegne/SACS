from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np


def test_simulationdata_from_sim_synthetic():
    from brain_sim.analytics_core import SimulationData

    # Minimal synthetic object with the attributes SimulationData.from_sim expects.
    sim = SimpleNamespace()
    sim.dt = 0.1
    sim.duration = 1.0
    sim.seed = 123
    sim.neuron_scale = 0.5
    sim.plasticity_enabled = False
    sim.connectome_mode = "builtin_typed"
    sim.record_weights_every_steps = 10
    sim.log_every_steps = 0
    sim.physiology_time_scale = 1.0

    class _R:
        def __init__(self, go, n):
            self.global_offset = go
            self._n = n

        @property
        def neuron_count(self):
            return self._n

    sim.regions = {"A": _R(0, 2), "B": _R(2, 1)}
    sim.spikes = [(0.1, 0), (0.2, 1), (0.3, 2)]
    sim.metrics = {"t": [0.0, 1.0], "step": [0, 10], "spike_count": [0, 3], "mean_weight": [0.2, 0.21]}
    sim.records = {"t": [0.0, 1.0], "anxiety_index": [0.4, 0.45]}
    sim.neuromodulators = None

    data = SimulationData.from_sim(sim)
    assert data.spikes.shape[1] == 2
    assert set(data.regions.keys()) == {"A", "B"}
    assert data.duration == 1.0


def test_simulationdata_from_run_dir_example():
    from brain_sim.analytics_core import SimulationData

    p = Path(__file__).resolve().parent / "data" / "example_run"
    data = SimulationData.from_run_dir(p)
    assert data.spikes.ndim == 2
    assert "t" in data.metrics
    assert set(data.regions.keys()) == {"A", "B"}


def test_run_analytics_deterministic():
    from brain_sim.analytics_runner import run_analytics
    from brain_sim.analytics_core import SimulationData

    p = Path(__file__).resolve().parent / "data" / "example_run"
    data = SimulationData.from_run_dir(p)
    metrics = [
        "simple_firing_rates",
        "simple_spike_counts",
        "intermediate_fano_factor",
        "advanced_spike_entropy",
    ]
    r1 = run_analytics(data, metrics=metrics)
    r2 = run_analytics(data, metrics=metrics)
    d1 = r1.to_dict()
    d2 = r2.to_dict()
    assert d1["schema_version"] == d2["schema_version"]
    assert d1["region_metrics"]["simple_firing_rates"]["values"] == d2["region_metrics"]["simple_firing_rates"]["values"]


def test_registry_contains_legacy_metrics():
    from brain_sim.analytics_registry import list_metrics

    names = {m["name"] for m in list_metrics()}
    assert "simple_firing_rates" in names
    assert "advanced_burst_detection" in names
