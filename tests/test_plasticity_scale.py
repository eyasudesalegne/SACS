import numpy as np

from brain_sim.synapse_matrix import SynapseMatrix, SynapseParams


class DummyPost:
    def __init__(self, n: int):
        # Set 2: SynapseMatrix.deliver increments rise-state x_* (not directly g_*)
        self.x_ampa = np.zeros(n, dtype=float)
        self.x_nmda = np.zeros(n, dtype=float)
        self.x_gaba = np.zeros(n, dtype=float)
        self.post_trace = np.zeros(n, dtype=float)

    def x_ampa_add(self, idx: np.ndarray, val: np.ndarray) -> None:
        np.add.at(self.x_ampa, idx, val)

    def x_nmda_add(self, idx: np.ndarray, val: np.ndarray) -> None:
        np.add.at(self.x_nmda, idx, val)

    def x_gaba_add(self, idx: np.ndarray, val: np.ndarray) -> None:
        np.add.at(self.x_gaba, idx, val)


def _make_matrix(scale_delay: int = 1) -> SynapseMatrix:
    params = SynapseParams(A_plus=0.1, A_minus=0.1, p_release=1.0, w_min=0.0, w_max=10.0, ampa_frac=1.0, nmda_frac=0.0)
    edges = [(0, 0, 0.5, int(scale_delay))]
    return SynapseMatrix.from_edges(1, 1, edges, is_inhibitory=False, params=params, rng=np.random.default_rng(0))


def test_plasticity_scale_disables_stdp_without_affecting_transmission():
    m = _make_matrix(scale_delay=1)
    post = DummyPost(1)
    post.post_trace[0] = 1.0

    m.enqueue_spikes(np.array([0], dtype=int))
    # step 0: nothing delivered yet (delay=1)
    m.deliver(post, dt=1e-3, plasticity_enabled=True, gain=1.0, plasticity_scale=0.0)
    # step 1: deliver occurs, transmission should happen, weights should not
    m.deliver(post, dt=1e-3, plasticity_enabled=True, gain=1.0, plasticity_scale=0.0)

    assert post.x_ampa[0] > 0.0
    assert float(m.w[0]) == 0.5


def test_plasticity_scale_applies_to_ltp_and_ltd():
    m = _make_matrix(scale_delay=1)
    post = DummyPost(1)
    post.post_trace[0] = 1.0

    m.enqueue_spikes(np.array([0], dtype=int))
    m.deliver(post, dt=1e-3, plasticity_enabled=True, gain=1.0, plasticity_scale=1.0)
    m.deliver(post, dt=1e-3, plasticity_enabled=True, gain=1.0, plasticity_scale=1.0)

    # LTP increases weight by A_plus * post_trace
    assert np.isclose(float(m.w[0]), 0.6, atol=1e-6)

    # LTD on post spike should decrement by A_minus * pre_trace
    m.ltd_on_post_spikes(np.array([0], dtype=int), plasticity_enabled=True, plasticity_scale=1.0)
    assert np.isclose(float(m.w[0]), 0.5, atol=1e-6)
