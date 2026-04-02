from __future__ import annotations

import math

import numpy as np
from typing import Optional

from ..logger import logger


class Synapse:
    """Single neuron-to-neuron synapse with explicit delay line, short-term plasticity, and optional STDP.

    Notes
    -----
    - Delays are implemented as a ring buffer (list of lists). Each event carries the presynaptic spike time.
    - Currents are delivered into `post_population.I[post_neuron]` and are consumed on the next neuron step.
    - STDP is intentionally lightweight: LTP occurs on presynaptic arrivals using a postsynaptic trace;
      LTD occurs on postsynaptic spikes using a synapse-local presynaptic trace.
    """

    def __init__(
        self,
        pre_region,
        post_region,
        weight: float,
        delay_steps: int,
        is_inhibitory: bool = False,
        neuromod=None,
        plasticity_factor: float = 1.0,
        pre_neuron: int | None = None,
        post_neuron: int | None = None,
        pre_population=None,
        post_population=None,
        w_min: float = 0.0,
        w_max: float = 5.0,
        rng: Optional[np.random.Generator] = None,
    ):
        self.pre = pre_region
        self.post = post_region
        self.delay_steps = max(1, int(delay_steps))
        self.queue: list[list[float]] = [[] for _ in range(self.delay_steps + 1)]
        self.is_inhibitory = bool(is_inhibitory)
        self.neuromod = neuromod
        self.plasticity_factor = float(plasticity_factor)

        self.pre_neuron = int(pre_neuron) if pre_neuron is not None else None
        self.post_neuron = int(post_neuron) if post_neuron is not None else None
        self.pre_population = pre_population
        self.post_population = post_population
        self.rng = rng if rng is not None else np.random.default_rng()

        # Base weight (mu) with small variability
        weight_variation = float(self.rng.uniform(0.9, 1.1))
        self.mu = float(abs(weight) * weight_variation)
        self.w_min = float(w_min)
        self.w_max = float(w_max)

        # Split into receptor-like components (simple current-based approximation)
        if not self.is_inhibitory:
            self.w_AMPA = 0.7 * self.mu
            self.w_NMDA = 0.3 * self.mu
            # Legacy synapse is used mainly for compatibility tests.
            # Keep release deterministic by default (no random failures) to ensure
            # repeatable behavior; SynapseMatrix is the stochastic/production path.
            self.release_prob_base = 1.0
        else:
            self.w_GABA = self.mu
            self.release_prob_base = 1.0

        # Short-term plasticity (toy)
        self.syn_depression = 1.0
        self.syn_facilitation = 1.0
        self.depression_decay = 0.9
        self.recovery_rate = 0.1
        self.facilitation_increment = 0.05
        self.facilitation_max = 2.0

        # STDP (optional)
        self.tau_plus = 20e-3
        self.tau_minus = 20e-3
        self.A_plus = 0.01 * self.plasticity_factor
        self.A_minus = 0.012 * self.plasticity_factor

        # Synapse-local presynaptic trace (lazy decay)
        self._pre_trace = 0.0
        self._pre_trace_t = 0.0

    def enqueue(self, pre_spike_time: float) -> None:
        """Schedule a presynaptic spike to arrive after the configured delay."""
        self.queue[-1].append(float(pre_spike_time))

    def _decayed_pre_trace(self, t: float) -> float:
        if self.tau_minus <= 0:
            return 0.0
        dt = float(t - self._pre_trace_t)
        if dt <= 0:
            return self._pre_trace
        self._pre_trace *= math.exp(-dt / self.tau_minus)
        self._pre_trace_t = float(t)
        return self._pre_trace

    def _clip_weight(self) -> None:
        self.mu = float(np.clip(self.mu, self.w_min, self.w_max))
        if not self.is_inhibitory:
            self.w_AMPA = 0.7 * self.mu
            self.w_NMDA = 0.3 * self.mu
        else:
            self.w_GABA = self.mu

    def apply_ltd_on_post_spike(self, t: float, enabled: bool = True) -> None:
        """Apply LTD to this synapse on a postsynaptic spike."""
        if not enabled:
            return
        pre_tr = self._decayed_pre_trace(t)
        self.mu -= self.A_minus * pre_tr
        self._clip_weight()

    def propagate(self, t: float, enabled_plasticity: bool = True) -> int:
        """Deliver spikes arriving at this timestep; returns number of delivered events."""
        arrivals = self.queue.pop(0)
        self.queue.append([])

        delivered = 0
        if not arrivals:
            # Passive recovery of depression variable
            self.syn_depression += self.recovery_rate * (1.0 - self.syn_depression)
            self.syn_depression = float(np.clip(self.syn_depression, 0.0, 1.0))
            return 0

        if self.post_population is None or self.pre_population is None:
            logger.warning("Synapse missing population references; skipping propagation.")
            return 0
        if self.post_neuron is None:
            logger.warning("Synapse missing post_neuron; skipping propagation.")
            return 0

        for pre_t in arrivals:
            # Update synapse-local presynaptic trace
            self._decayed_pre_trace(t)
            self._pre_trace += 1.0

            release_prob = self.release_prob_base
            if self.neuromod is not None:
                try:
                    D1, D2 = self.neuromod.get_dopamine_receptors()
                    # Use mean if vector; safe for N=1
                    d1 = float(np.atleast_1d(D1)[0])
                    d2 = float(np.atleast_1d(D2)[0])
                    mod_factor = 1.0 + 0.3 * d1 - 0.2 * d2
                    release_prob *= float(np.clip(mod_factor, 0.0, 1.0))
                except Exception:
                    pass

            if self.rng.random() >= release_prob:
                continue

            eff_amp = float(self.syn_depression * self.syn_facilitation)

            # Optional LTP: presynaptic arrival gates potentiation by postsynaptic trace
            if enabled_plasticity and hasattr(self.post_population, "post_trace"):
                post_tr = float(self.post_population.post_trace[self.post_neuron])
                self.mu += self.A_plus * post_tr
                self._clip_weight()

            # Deliver current to postsynaptic neuron
            if self.is_inhibitory:
                self.post_population.I[self.post_neuron] -= self.w_GABA * eff_amp
            else:
                self.post_population.I[self.post_neuron] += self.w_AMPA * eff_amp
                v_post = float(self.post_population.v[self.post_neuron])
                nmda_factor = self.w_NMDA / (1.0 + math.exp(-v_post / 10.0))  # softer gating
                self.post_population.I[self.post_neuron] += nmda_factor * eff_amp

            delivered += 1

            # Facilitation and depression updates
            self.syn_facilitation = float(np.clip(self.syn_facilitation + self.facilitation_increment, 1.0, self.facilitation_max))
            self.syn_depression *= self.depression_decay

        # Recovery of depression variable
        self.syn_depression += self.recovery_rate * (1.0 - self.syn_depression)
        self.syn_depression = float(np.clip(self.syn_depression, 0.0, 1.0))
        return delivered
