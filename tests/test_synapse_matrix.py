import numpy as np

from brain_sim.neuromodulator import Neuromodulator
from brain_sim.region import NeuronSubclass
from brain_sim.synapse_matrix import SynapseMatrix, SynapseParams


def test_synapse_matrix_delivers_conductance():
    dt = 0.001
    nm = Neuromodulator(dt, duration=0.01)

    # postsynaptic population (3 neurons)
    post = NeuronSubclass(
        "excitatory",
        3,
        {"noise_amp": 0.0, "noise_rate": 0.0, "tau_ampa": 0.005, "tau_nmda": 0.1, "tau_gaba": 0.01},
        nm,
        0,
        [0, 0, 0],
    )

    params = SynapseParams(ampa_frac=1.0, nmda_frac=0.0)  # simplify
    edges = [(0, 1, 1.0, 0)]  # (pre, post, w, delay_steps)
    mat = SynapseMatrix.from_edges(pre_n=1, post_n=3, edges=edges, is_inhibitory=False, params=params)

    # schedule a presynaptic spike at neuron 0
    mat.enqueue_spikes(np.array([0], dtype=np.int64))
    delivered = mat.deliver(post, dt=dt, plasticity_enabled=False)

    assert delivered == 1
    # Set 2: events increment rise-state x_*, then g_* is updated on step/update
    assert float(post.x_ampa[1]) > 0.0
    post._update_conductances_biexp(dt)
    assert float(post.g_ampa[1]) > 0.0
