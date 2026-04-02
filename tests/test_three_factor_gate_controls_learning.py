import numpy as np

from brain_sim.synapse_matrix import SynapseMatrix, SynapseParams
from brain_sim.plasticity import ThreeFactorConfig


def _make_dense_block(pre_n: int, post_n: int, is_inhibitory: bool):
    # all-to-all CSR
    edges = []
    pre_indptr = [0]
    edge_post = []
    for pre in range(pre_n):
        for post in range(post_n):
            edge_post.append(post)
            edges.append((pre, post))
        pre_indptr.append(len(edge_post))
    pre_indptr = np.array(pre_indptr, dtype=np.int64)
    edge_post = np.array(edge_post, dtype=np.int64)
    w = np.ones(edge_post.shape[0], dtype=np.float32)
    delay_steps = np.zeros(edge_post.shape[0], dtype=np.int32)
    return SynapseMatrix(
        pre_n=pre_n,
        post_n=post_n,
        pre_indptr=pre_indptr,
        edge_post=edge_post,
        w=w,
        delay_steps=delay_steps,
        is_inhibitory=is_inhibitory,
        params=SynapseParams(),
        rng=np.random.default_rng(0),
    )


def test_three_factor_gate_controls_learning():
    dt = 1e-3
    cfg = ThreeFactorConfig(elig_tau_s=0.05, lr=0.5)  # aggressive for tiny unit test
    steps = 200

    # Controlled spiking pattern: one pre spike and one post spike per step.
    pre_spikes = 1
    post_spikes = 1

    def run(gate: float) -> float:
        mat = _make_dense_block(pre_n=2, post_n=2, is_inhibitory=False)
        w0 = float(np.mean(mat.w))
        for _ in range(steps):
            mat.update_eligibility_from_spike_counts(pre_spikes, post_spikes, dt=dt, tau_e_s=cfg.elig_tau_s)
            mat.apply_three_factor_update(gate=gate, dt=dt, lr=cfg.lr)
        w1 = float(np.mean(mat.w))
        # eligibility should have built up deterministically
        assert mat.elig > 0.0
        return w1 - w0

    dw_gated = run(gate=1.0)
    dw_ungated = run(gate=0.0)

    assert dw_gated > 1e-3, f"expected potentiation with gate; got Δw={dw_gated}"
    assert abs(dw_ungated) < 1e-6, f"expected ~no change without gate; got Δw={dw_ungated}"
