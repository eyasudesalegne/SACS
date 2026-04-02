import numpy as np

from brain_sim.synapse_matrix import SynapseMatrix, SynapseParams
from brain_sim.plasticity import InhibitoryPlasticityConfig


def _make_inhib_block(pre_n: int, post_n: int, w_init: float = 0.5) -> SynapseMatrix:
    # all-to-all CSR
    pre_indptr = [0]
    edge_post = []
    for _pre in range(pre_n):
        for post in range(post_n):
            edge_post.append(post)
        pre_indptr.append(len(edge_post))
    pre_indptr = np.array(pre_indptr, dtype=np.int64)
    edge_post = np.array(edge_post, dtype=np.int64)
    w = np.full(edge_post.shape[0], w_init, dtype=np.float32)
    delay_steps = np.zeros(edge_post.shape[0], dtype=np.int32)
    return SynapseMatrix(
        pre_n=pre_n,
        post_n=post_n,
        pre_indptr=pre_indptr,
        edge_post=edge_post,
        w=w,
        delay_steps=delay_steps,
        is_inhibitory=True,
        params=SynapseParams(w_min=0.0, w_max=5.0),
        rng=np.random.default_rng(0),
    )


def test_istdp_stabilizes_toward_target():
    # Deterministic proxy harness: postsynaptic firing rate decreases with mean inhibition.
    dt = 1e-2
    steps = 400
    cfg = InhibitoryPlasticityConfig(enabled=True, target_hz=2.0, lr=5e-3, ema_tau_s=0.1)

    pre_n, post_n = 2, 10
    pre_spk_idx = np.array([0, 1], dtype=np.int64)  # both inhibitory neurons spike every step

    base_rate_hz = 12.0
    k = 1.5  # rate suppression per unit mean inhibitory weight

    def simulate(enable_plasticity: bool) -> float:
        mat = _make_inhib_block(pre_n=pre_n, post_n=post_n, w_init=0.5)
        for _ in range(steps):
            mean_w = float(np.mean(mat.w))
            # deterministic 'rate model' proxy for a network with inhibition
            post_rate_hz = max(0.0, base_rate_hz - k * mean_w)
            post_spk_count = int(round(post_rate_hz * post_n * dt))

            mat.update_inhibitory_post_rate_ema(post_spike_count=post_spk_count, dt=dt, ema_tau_s=cfg.ema_tau_s)
            if enable_plasticity:
                mat.apply_istdp_on_pre_spikes(
                    pre_spk_idx,
                    dt=dt,
                    lr=cfg.lr,
                    target_hz=cfg.target_hz,
                )
        return float(mat.inhib_post_rate_ema_hz)

    r_enabled = simulate(True)
    r_disabled = simulate(False)

    # With iSTDP enabled, the EMA should end closer to target than without.
    err_enabled = abs(r_enabled - cfg.target_hz)
    err_disabled = abs(r_disabled - cfg.target_hz)

    assert err_enabled < err_disabled * 0.6, (r_enabled, r_disabled, err_enabled, err_disabled)
