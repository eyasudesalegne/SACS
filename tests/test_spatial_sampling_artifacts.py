from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from brain_sim.simulation import SimulationWithAnalytics
from brain_sim.science.schema import validate_spatial_sampling, SPATIAL_SAMPLING_SCHEMA_VERSION


def test_spatial_sampling_json_exists_and_valid(tmp_path: Path):
    sim = SimulationWithAnalytics(duration=0.2, dt=0.001, seed=123, neuron_scale=0.05)
    sim.run(run_analytics=False)
    out = sim.save_run(tmp_path / "run")
    p = out / "spatial_sampling.json"
    assert p.exists(), "spatial_sampling.json must be written for new runs"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d.get("schema_version") == SPATIAL_SAMPLING_SCHEMA_VERSION
    validate_spatial_sampling(d)


def test_population_coordinates_finite(tmp_path: Path):
    sim = SimulationWithAnalytics(duration=0.1, dt=0.001, seed=7, neuron_scale=0.05)
    sim.run(run_analytics=False)
    # Coordinates live on populations
    for ref in sim.nodes.values():
        c = np.asarray(ref.pop.coordinates, dtype=float)
        assert c.ndim == 2 and c.shape[1] == 3
        assert np.all(np.isfinite(c)), "coordinates must not contain NaN/inf"
