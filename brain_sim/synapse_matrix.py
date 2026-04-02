from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple, Optional

import numpy as np


@dataclass
class SynapseParams:
    """Conductance-based synapse + plasticity parameters.

    Notes
    -----
    This is intentionally lightweight and stable:
    - Conductance-based AMPA/NMDA/GABA with exponential decay.
    - Trace-based STDP (pair rule) with bounded weights.
    - Optional homeostatic scaling applied at the *postsynaptic population*.
    """

    # Reversal potentials (mV)
    E_ampa: float = 0.0
    E_nmda: float = 0.0
    E_gaba: float = -70.0

    # Conductance decay constants (s)
    tau_ampa: float = 5e-3
    tau_nmda: float = 100e-3
    tau_gaba: float = 10e-3

    # Excitatory split
    ampa_frac: float = 0.7
    nmda_frac: float = 0.3

    # STDP
    tau_plus: float = 20e-3
    tau_minus: float = 20e-3
    A_plus: float = 0.008
    A_minus: float = 0.010
    w_min: float = 0.0
    w_max: float = 5.0

    # Release probability (toy)
    # Default to deterministic delivery; stochastic release can be enabled explicitly.
    p_release: float = 1.0

    # Homeostatic scaling (applied per-post population)
    homeo_target_hz: float = 2.0
    homeo_eta: float = 1e-4
    homeo_clip: Tuple[float, float] = (0.3, 3.0)


class EventRingBuffer:
    """Ring buffer of scheduled synaptic events.

    Each slot stores a list of (edge_idx_array,) batches.
    We schedule by **edge indices** (not posts directly) so we can apply STDP
    using both pre/post indices and update weights.
    """

    def __init__(self, size: int):
        if size < 2:
            raise ValueError("ring buffer size must be >= 2")
        self.size = int(size)
        self._buf: List[List[np.ndarray]] = [[] for _ in range(self.size)]
        self._cursor = 0

    def push(self, delay_steps: int, edge_idx: np.ndarray) -> None:
        d = int(delay_steps)
        if d < 0:
            return
        slot = (self._cursor + d) % self.size
        self._buf[slot].append(edge_idx)

    def pop_current(self) -> List[np.ndarray]:
        batches = self._buf[self._cursor]
        self._buf[self._cursor] = []
        self._cursor = (self._cursor + 1) % self.size
        return batches


class SynapseMatrix:
    """Sparse synapse block between two populations.

    Representation
    --------------
    - CSR for outgoing edges (per presynaptic neuron).
    - CSC-like structure for incoming edges (per postsynaptic neuron).
    - Per-edge delay (integer steps), per-edge weight.
    - Event ring buffer stores **edge indices** scheduled for delivery.

    This avoids per-synapse Python objects while keeping event-driven execution.
    """

    def __init__(
        self,
        pre_n: int,
        post_n: int,
        pre_indptr: np.ndarray,
        edge_post: np.ndarray,
        w: np.ndarray,
        delay_steps: np.ndarray,
        is_inhibitory: bool,
        params: SynapseParams,
        rng: Optional[np.random.Generator] = None,
        ampa_target: str = "soma",
        nmda_target: str = "soma",
        gaba_soma_frac: float = 1.0,
    ):
        self.pre_n = int(pre_n)
        self.post_n = int(post_n)
        self.pre_indptr = np.asarray(pre_indptr, dtype=np.int64)
        self.edge_post = np.asarray(edge_post, dtype=np.int64)
        self.w = np.asarray(w, dtype=np.float32)
        self.delay_steps = np.asarray(delay_steps, dtype=np.int32)
        # Immutable baseline weights for Δw tracking / visualization.
        self.w0 = self.w.copy()
        self.is_inhibitory = bool(is_inhibitory)
        self.params = params
        self.rng = rng

        # Set 5: compartment routing hints (used when post_pop supports compartments)
        self.ampa_target = str(ampa_target).lower()
        self.nmda_target = str(nmda_target).lower()
        try:
            self.gaba_soma_frac = float(gaba_soma_frac)
        except Exception:
            self.gaba_soma_frac = 1.0
        self.gaba_soma_frac = float(np.clip(self.gaba_soma_frac, 0.0, 1.0))

        if self.pre_indptr.ndim != 1 or self.pre_indptr.size != self.pre_n + 1:
            raise ValueError("pre_indptr must be 1D of length pre_n+1")
        if self.edge_post.shape != self.w.shape or self.w.shape != self.delay_steps.shape:
            raise ValueError("edge_post, w, delay_steps must have same shape")

        self.num_edges = int(self.w.size)
        self.edge_pre = self._build_edge_pre(self.pre_indptr, self.num_edges)
        self.post_indptr, self.post_edges = self._build_incoming(self.post_n, self.edge_post)

        # Pre-synaptic trace for LTD on post spikes.
        self.pre_trace = np.zeros(self.pre_n, dtype=np.float32)

        # Ring buffer size: max delay + 2 (safe)
        max_d = int(self.delay_steps.max()) if self.num_edges else 1
        self.events = EventRingBuffer(size=max(2, max_d + 2))

        # Homeostatic scaling multiplier for this block (applied to weights)
        self.homeo_scale = 1.0

        # Set 8: three-factor eligibility trace (per block) and inhibitory plasticity state
        self.elig = 0.0  # scalar eligibility trace for three-factor updates
        self.inhib_post_rate_ema_hz = 0.0  # block-level postsynaptic firing estimate for iSTDP

    @staticmethod
    def _build_edge_pre(pre_indptr: np.ndarray, num_edges: int) -> np.ndarray:
        edge_pre = np.empty(num_edges, dtype=np.int64)
        for pre in range(pre_indptr.size - 1):
            s, e = int(pre_indptr[pre]), int(pre_indptr[pre + 1])
            if e > s:
                edge_pre[s:e] = pre
        return edge_pre

    @staticmethod
    def _build_incoming(post_n: int, edge_post: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Build CSC-like structure: post_indptr and post_edges (indices into edge arrays)
        counts = np.bincount(edge_post, minlength=post_n).astype(np.int64)
        post_indptr = np.zeros(post_n + 1, dtype=np.int64)
        np.cumsum(counts, out=post_indptr[1:])
        post_edges = np.empty(edge_post.size, dtype=np.int64)
        cursor = post_indptr[:-1].copy()
        for ei, p in enumerate(edge_post):
            idx = cursor[p]
            post_edges[idx] = ei
            cursor[p] += 1
        return post_indptr, post_edges

    @classmethod
    def from_edges(
        cls,
        pre_n: int,
        post_n: int,
        edges: Sequence[Tuple[int, int, float, int]],
        is_inhibitory: bool,
        params: SynapseParams,
        rng: Optional[np.random.Generator] = None,
        ampa_target: str = "soma",
        nmda_target: str = "soma",
        gaba_soma_frac: float = 1.0,
    ) -> "SynapseMatrix":
        # edges: (pre, post, w, delay_steps)
        if not edges:
            pre_indptr = np.zeros(pre_n + 1, dtype=np.int64)
            return cls(pre_n, post_n, pre_indptr, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), is_inhibitory, params, rng=rng, ampa_target=ampa_target, nmda_target=nmda_target, gaba_soma_frac=gaba_soma_frac)

        edges_sorted = sorted(edges, key=lambda x: (x[0], x[1]))
        pre_indptr = np.zeros(pre_n + 1, dtype=np.int64)
        for pre, _, _, _ in edges_sorted:
            pre_indptr[pre + 1] += 1
        np.cumsum(pre_indptr, out=pre_indptr)

        edge_post = np.empty(len(edges_sorted), dtype=np.int64)
        w = np.empty(len(edges_sorted), dtype=np.float32)
        d = np.empty(len(edges_sorted), dtype=np.int32)
        for i, (_, post, ww, dd) in enumerate(edges_sorted):
            edge_post[i] = int(post)
            w[i] = float(ww)
            d[i] = int(dd)

        return cls(pre_n, post_n, pre_indptr, edge_post, w, d, is_inhibitory, params, rng=rng, ampa_target=ampa_target, nmda_target=nmda_target, gaba_soma_frac=gaba_soma_frac)

    def decay_traces(self, dt: float) -> None:
        if self.params.tau_minus > 0:
            self.pre_trace *= math.exp(-dt / self.params.tau_minus)

    def enqueue_spikes(self, spike_pre_idx: np.ndarray) -> int:
        """Schedule all outgoing edges from given presynaptic indices."""
        if self.num_edges == 0 or spike_pre_idx.size == 0:
            return 0

        # Update presynaptic trace (for LTD on post spikes). This is the
        # timing reference for the pre-before-post pairing in a standard
        # pair-based STDP formulation.
        np.add.at(self.pre_trace, spike_pre_idx.astype(np.int64), 1.0)
        # Gather outgoing edge indices for spiking presyn neurons
        batches: List[np.ndarray] = []
        for pre in spike_pre_idx.tolist():
            s, e = int(self.pre_indptr[pre]), int(self.pre_indptr[pre + 1])
            if e > s:
                batches.append(np.arange(s, e, dtype=np.int64))
        if not batches:
            return 0
        edge_idx = np.concatenate(batches)

        # Apply probabilistic release by masking edges (toy). This models failures.
        p = float(self.params.p_release)
        if p < 1.0:
            rr = self.rng.random(edge_idx.size)
            mask = rr < p
            edge_idx = edge_idx[mask]
            if edge_idx.size == 0:
                return 0

        # Schedule by each edge delay (group by delay value)
        delays = self.delay_steps[edge_idx]
        # Group by delay: sort then split
        order = np.argsort(delays, kind="stable")
        edge_idx = edge_idx[order]
        delays = delays[order]
        # Find boundaries
        uniq, idx0 = np.unique(delays, return_index=True)
        for j, dly in enumerate(uniq.tolist()):
            start = int(idx0[j])
            end = int(idx0[j + 1]) if j + 1 < idx0.size else int(edge_idx.size)
            self.events.push(int(dly), edge_idx[start:end])
        return int(edge_idx.size)

    def deliver(
        self,
        post_pop,
        dt: float,
        plasticity_enabled: bool = True,
        gain: float = 1.0,
        plasticity_scale: float = 1.0,
        plasticity_mode: str = "stdp_pair",
    ) -> int:
        """Deliver all events scheduled for current timestep into postsynaptic conductances.

        Notes
        -----
        `plasticity_scale` allows per-connection/per-block scaling of STDP magnitude
        without affecting synaptic transmission. Use 0.0 to disable STDP for a block.
        """
        batches = self.events.pop_current()
        if not batches or self.num_edges == 0:
            return 0
        edge_idx = np.concatenate(batches) if len(batches) > 1 else batches[0]
        if edge_idx.size == 0:
            return 0

        post = self.edge_post[edge_idx]
        ww = (self.w[edge_idx] * float(self.homeo_scale) * float(gain)).astype(np.float32)

        if self.is_inhibitory:
            # GABA conductance increments (compartment routing when supported)
            if bool(getattr(post_pop, "supports_compartments", False)) and hasattr(post_pop, "x_gaba_soma_add") and hasattr(post_pop, "x_gaba_dend_add"):
                frac = float(self.gaba_soma_frac)
                if frac >= 1.0:
                    post_pop.x_gaba_soma_add(post, ww)
                elif frac <= 0.0:
                    post_pop.x_gaba_dend_add(post, ww)
                else:
                    post_pop.x_gaba_soma_add(post, ww * frac)
                    post_pop.x_gaba_dend_add(post, ww * (1.0 - frac))
            else:
                post_pop.x_gaba_add(post, ww)
        else:
            # AMPA/NMDA split (compartment routing when supported)
            am = ww * float(self.params.ampa_frac)
            nm = ww * float(self.params.nmda_frac)
            if bool(getattr(post_pop, "supports_compartments", False)):
                at = str(self.ampa_target).lower()
                nt = str(self.nmda_target).lower()
                # AMPA
                if at in {"dend", "dendrite"} and hasattr(post_pop, "x_ampa_dend_add"):
                    post_pop.x_ampa_dend_add(post, am)
                elif hasattr(post_pop, "x_ampa_soma_add"):
                    post_pop.x_ampa_soma_add(post, am)
                else:
                    post_pop.x_ampa_add(post, am)
                # NMDA
                if nt in {"dend", "dendrite"} and hasattr(post_pop, "x_nmda_dend_add"):
                    post_pop.x_nmda_dend_add(post, nm)
                elif hasattr(post_pop, "x_nmda_soma_add"):
                    post_pop.x_nmda_soma_add(post, nm)
                else:
                    post_pop.x_nmda_add(post, nm)
            else:
                post_pop.x_ampa_add(post, am)
                post_pop.x_nmda_add(post, nm)

            # LTP on arrival (pre->post pairing) using post trace (legacy pair-STDP only)
            if (
                plasticity_mode == "stdp_pair"
                and plasticity_enabled
                and float(plasticity_scale) > 0.0
                and hasattr(post_pop, "post_trace")
            ):
                post_tr = post_pop.post_trace[post].astype(np.float32)
                self.w[edge_idx] = np.clip(
                    self.w[edge_idx] + (float(self.params.A_plus) * float(plasticity_scale)) * post_tr,
                    float(self.params.w_min),
                    float(self.params.w_max),
                )
        return int(edge_idx.size)

    def ltd_on_post_spikes(
        self,
        spike_post_idx: np.ndarray,
        plasticity_enabled: bool = True,
        plasticity_scale: float = 1.0,
        plasticity_mode: str = "stdp_pair",
    ) -> int:
        """Apply LTD to incoming edges of spiking postsyn neurons (legacy pair-STDP only)."""
        if plasticity_mode != "stdp_pair":
            return 0
        if (not plasticity_enabled) or float(plasticity_scale) <= 0.0 or self.num_edges == 0 or spike_post_idx.size == 0:
            return 0
        # gather incoming edges for spiking posts
        batches: List[np.ndarray] = []
        for post in spike_post_idx.tolist():
            s, e = int(self.post_indptr[post]), int(self.post_indptr[post + 1])
            if e > s:
                batches.append(self.post_edges[s:e])
        if not batches:
            return 0
        edge_idx = np.concatenate(batches)
        pre = self.edge_pre[edge_idx]
        pre_tr = self.pre_trace[pre]
        self.w[edge_idx] = np.clip(
            self.w[edge_idx] - (float(self.params.A_minus) * float(plasticity_scale)) * pre_tr,
            float(self.params.w_min),
            float(self.params.w_max),
        )
        return int(edge_idx.size)

    def homeostatic_update(self, post_rate_hz: float) -> None:
        """Update multiplicative scaling based on target firing rate."""
        tgt = float(self.params.homeo_target_hz)
        eta = float(self.params.homeo_eta)
        if eta <= 0:
            return
        # If post_rate > target -> decrease; if lower -> increase
        self.homeo_scale *= math.exp(eta * (tgt - float(post_rate_hz)))
        lo, hi = self.params.homeo_clip
        self.homeo_scale = float(np.clip(self.homeo_scale, lo, hi))


    # -------------------------
    # Set 8: Plasticity extensions
    # -------------------------

    def decay_eligibility(self, dt: float, tau_e_s: float) -> None:
        """Exponential decay of eligibility trace."""
        tau = float(tau_e_s)
        if tau <= 0:
            self.elig = 0.0
            return
        self.elig *= math.exp(-float(dt) / tau)

    def update_eligibility_from_spike_counts(
        self,
        pre_spike_count: int,
        post_spike_count: int,
        dt: float,
        tau_e_s: float,
    ) -> None:
        """Update eligibility trace from pre/post spike counts.

        Deterministic, dt-aware update:
            de/dt = -e/tau_e + (pre_rate * post_rate)

        where rates are population-averaged (Hz) within this block.
        """
        self.decay_eligibility(dt, tau_e_s)
        if pre_spike_count <= 0 or post_spike_count <= 0:
            return
        # population-averaged rates (Hz)
        pre_rate = float(pre_spike_count) / max(1, int(self.pre_n)) / float(dt)
        post_rate = float(post_spike_count) / max(1, int(self.post_n)) / float(dt)
        self.elig += (pre_rate * post_rate) * float(dt)

    def apply_three_factor_update(
        self,
        effective_gate: float | None = None,
        dt: float = 0.0,
        lr: float = 0.0,
        *,
        # Backwards-compatible alias (older callers use gate=...)
        gate: float | None = None,
        strict: bool = False,
    ) -> None:
        """Apply three-factor weight update (excitatory blocks only).

        Set 8 semantics
        ---------------
        - The update is controlled by an *effective* gate in [0, 1].
        - Hard weight bounds are always enforced.
        - Sanity checks:
          - lr < 0 is invalid (raises in strict mode, otherwise disables update).

        Backwards compatibility
        -----------------------
        Older callers may have passed a generic ``gate`` value.
        In Set 8 the caller is responsible for mapping tonic/phasic sources into
        a bounded ``effective_gate``.
        """
        if self.is_inhibitory or self.num_edges == 0:
            return
        eta = float(lr)
        if eta < 0.0:
            if strict:
                raise ValueError("Plasticity learning rate must be >= 0")
            return
        if eta == 0.0:
            return

        # Accept legacy keyword ``gate``.
        if effective_gate is None and gate is not None:
            effective_gate = gate

        g = float(np.clip(float(effective_gate or 0.0), 0.0, 1.0))
        dw = eta * g * float(self.elig) * float(dt)
        if dw == 0.0:
            return
        # Bounds are enforced at the lowest level.
        self.w[:] = np.clip(self.w + dw, float(self.params.w_min), float(self.params.w_max))

    def update_inhibitory_post_rate_ema(self, post_spike_count: int, dt: float, ema_tau_s: float) -> None:
        """Update postsynaptic rate EMA (Hz) used by iSTDP."""
        tau = float(ema_tau_s)
        if tau <= 0.0:
            self.inhib_post_rate_ema_hz = 0.0
            return
        alpha = 1.0 - math.exp(-float(dt) / tau)
        inst_rate = float(post_spike_count) / max(1, int(self.post_n)) / float(dt)
        self.inhib_post_rate_ema_hz = (1.0 - alpha) * float(self.inhib_post_rate_ema_hz) + alpha * inst_rate

    def apply_istdp_on_pre_spikes(self, spike_pre_idx: np.ndarray, dt: float, lr: float, target_hz: float) -> int:
        """Vogels-like inhibitory plasticity, applied on inhibitory presynaptic spikes."""
        if (not self.is_inhibitory) or self.num_edges == 0 or spike_pre_idx.size == 0:
            return 0
        eta = float(lr)
        if eta == 0.0:
            return 0

        delta = eta * (float(self.inhib_post_rate_ema_hz) - float(target_hz))
        if delta == 0.0:
            return 0

        batches: List[np.ndarray] = []
        for pre in spike_pre_idx.tolist():
            s, e = int(self.pre_indptr[pre]), int(self.pre_indptr[pre + 1])
            if e > s:
                batches.append(np.arange(s, e, dtype=np.int64))
        if not batches:
            return 0
        edge_idx = np.concatenate(batches)
        self.w[edge_idx] = np.clip(self.w[edge_idx] + delta, float(self.params.w_min), float(self.params.w_max))
        return int(edge_idx.size)

    def mean_weight(self) -> float:
        if self.w.size == 0:
            return 0.0
        return float(np.mean(self.w * float(self.homeo_scale)))
