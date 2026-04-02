"""Quick validation for Set 8 plasticity.

Runs in <2s:
- Demonstrates three-factor neuromodulator gating: weight changes only when gate is high.
- Prints eligibility statistics.
- Demonstrates inhibitory stabilization proxy harness (iSTDP).

Usage:
    python scripts/validate_three_factor_plasticity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running as a script from the repo root or scripts/ directory
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from brain_sim.synapse_matrix import SynapseMatrix, SynapseParams
from brain_sim.plasticity import ThreeFactorConfig, InhibitoryPlasticityConfig


def make_dense_exc_block(pre_n: int, post_n: int) -> SynapseMatrix:
    pre_indptr = [0]
    edge_post = []
    for _pre in range(pre_n):
        for post in range(post_n):
            edge_post.append(post)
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
        is_inhibitory=False,
        params=SynapseParams(),
        rng=np.random.default_rng(0),
    )


def make_dense_inhib_block(pre_n: int, post_n: int, w_init: float = 0.5) -> SynapseMatrix:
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


def main() -> None:
    # --- three-factor gating demo ---
    dt = 1e-3
    steps = 200
    cfg = ThreeFactorConfig(elig_tau_s=0.05, lr=0.5)

    pre_spikes = 1
    post_spikes = 1

    def run(gate: float) -> tuple[float, float]:
        mat = make_dense_exc_block(2, 2)
        w0 = float(np.mean(mat.w))
        for _ in range(steps):
            mat.update_eligibility_from_spike_counts(pre_spikes, post_spikes, dt=dt, tau_e_s=cfg.elig_tau_s)
            mat.apply_three_factor_update(gate=gate, dt=dt, lr=cfg.lr)
        w1 = float(np.mean(mat.w))
        return (w1 - w0), float(mat.elig)

    dw_gated, elig_gated = run(gate=1.0)
    dw_ungated, elig_ungated = run(gate=0.0)

    print("=== Three-factor gating ===")
    print(f"Δmean_w (gate=1.0): {dw_gated:.6f}")
    print(f"Δmean_w (gate=0.0): {dw_ungated:.6f}")
    print(f"eligibility final (gate=1.0): {elig_gated:.6f}")
    print(f"eligibility final (gate=0.0): {elig_ungated:.6f}")

    # --- inhibitory stabilization proxy demo ---
    inh_cfg = InhibitoryPlasticityConfig(enabled=True, target_hz=2.0, lr=5e-3, ema_tau_s=0.1)
    matI = make_dense_inhib_block(pre_n=2, post_n=10, w_init=0.5)
    pre_spk_idx = np.array([0, 1], dtype=np.int64)

    base_rate_hz = 12.0
    k = 1.5

    for _ in range(400):
        mean_w = float(np.mean(matI.w))
        post_rate_hz = max(0.0, base_rate_hz - k * mean_w)
        post_spk_count = int(round(post_rate_hz * matI.post_n * 1e-2))
        matI.update_inhibitory_post_rate_ema(post_spike_count=post_spk_count, dt=1e-2, ema_tau_s=inh_cfg.ema_tau_s)
        matI.apply_istdp_on_pre_spikes(pre_spk_idx, dt=1e-2, lr=inh_cfg.lr, target_hz=inh_cfg.target_hz)

    print("\n=== Inhibitory stabilization (proxy) ===")
    print(f"final post rate EMA (Hz): {matI.inhib_post_rate_ema_hz:.3f} (target={inh_cfg.target_hz:.3f})")
    print(f"final mean inhibitory weight: {float(np.mean(matI.w)):.3f}")


if __name__ == "__main__":
    main()
