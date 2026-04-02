
import numpy as np
import pytest

from brain_sim.analytics_core import SimulationData
from brain_sim.network_viz import NetworkVizData, VizCaps, load_viz_artifacts


def test_network_viz_from_simdata_fallback_is_deterministic():
    spikes = np.array([[0.1, 0], [0.2, 11], [0.21, 11]], dtype=float)
    regions = {
        "Amygdala": {"global_offset": 0, "neuron_count": 10},
        "PFC": {"global_offset": 10, "neuron_count": 10},
    }
    sd = SimulationData(
        spikes=spikes,
        metrics={"t": np.array([0.0, 0.1])},
        records=None,
        regions=regions,
        neuromod_history=None,
        config={"seed": 1, "dt": 0.001, "duration": 1.0, "neuron_scale": 1.0},
    )

    # Truthful 3D viz forbids procedural fallbacks from SimulationData.
    # Without a run_dir + exported viz artifacts, we must fail loudly.
    with pytest.raises(Exception):
        NetworkVizData.from_simdata(sd)


def test_network_viz_connectivity_sampling_is_deterministic():
    pytest.importorskip("pyvista")
    # Minimal fake objects to exercise structural connectivity extraction.
    class _Mat:
        def __init__(self, w, w0, edge_pre, edge_post):
            self.w = w
            self.w0 = w0
            self.edge_pre = edge_pre
            self.edge_post = edge_post

    class _Node:
        def __init__(self, region_name, pop_kind, global_offset):
            self.region_name = region_name
            self.pop_kind = pop_kind
            self.global_offset = global_offset

    class _Block:
        def __init__(self, src, tgt, mat, gain=1.0):
            self.src = src
            self.tgt = tgt
            self.matrix = mat
            self.gain = gain

    class _Sim:
        def __init__(self, seed):
            self.seed = seed
            self.dt = 0.001
            self.duration = 1.0
            self.neuron_scale = 1.0
            self.spikes = np.zeros((0, 2), dtype=float)
            self.regions = {
                "A": {"global_offset": 0, "neuron_count": 5},
                "B": {"global_offset": 5, "neuron_count": 5},
            }
            src = _Node("A", "E", 0)
            tgt = _Node("B", "E", 5)
            w = np.linspace(0.1, 1.0, 2000, dtype=np.float32)
            w0 = w * 0.9
            edge_pre = np.arange(2000, dtype=np.int64) % 5
            edge_post = (np.arange(2000, dtype=np.int64) * 2) % 5
            self.synapse_blocks = [_Block(src, tgt, _Mat(w, w0, edge_pre, edge_post), gain=1.0)]
            self.nodes = {}  # no coords -> centroid fallback

    sim1 = _Sim(seed=123)
    sim2 = _Sim(seed=123)

    v1 = NetworkVizData.from_sim(sim1, caps=VizCaps(max_edges_saved=500))
    v2 = NetworkVizData.from_sim(sim2, caps=VizCaps(max_edges_saved=500))

    assert v1.edge_src_gid is not None and v2.edge_src_gid is not None
    assert v1.edge_src_gid.shape == v2.edge_src_gid.shape
    assert np.array_equal(v1.edge_src_gid, v2.edge_src_gid)
    assert np.allclose(v1.edge_weight, v2.edge_weight)
