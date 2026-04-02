"""brain_sim.neuron_models

Set 5: Two-compartment reduced neuron model (runtime-feasible).

This module keeps equations explicit and minimal. The integration loop lives
here so `brain_sim.region.NeuronSubclass` can switch models while preserving
legacy single-compartment behavior by default.

Two-compartment model
---------------------

State (per neuron)
  - Soma: v_s (mV), u (Izhikevich recovery variable)
  - Dendrite: v_d (mV)

Synaptic routing is handled outside this module (in NeuronSubclass + SynapseMatrix),
so the integrator consumes already-computed soma and dendritic input currents.

Equations (dt in ms, I in the same model units used by the repo's Izhikevich core)

Soma (Izhikevich):
  dv_s/dt = 0.04*v_s^2 + 5*v_s + 140 - u + I_soma + g_c*(v_d - v_s)
  du/dt   = a*(b*v_s - u)

Spike condition:
  if can_fire and v_s >= v_peak:
      v_s <- c
      u   <- u + d

Dendrite (passive + coupling):
  dv_d/dt = (E_L_d - v_d)/tau_d + I_dend + g_c*(v_s - v_d)

Notes
-----
- `I_soma` and `I_dend` are *currents*, not conductances.
- `g_c` is an effective coupling strength in the same units as synaptic
  conductance multipliers (so g_c*(V_other - V) produces an I-unit term).
- Refractory gating (dynamic subtype logic, Na-inactivation proxy, etc.) is
  applied by the caller via the `active` / `can_fire` masks.

The goal is robust, fast behavior rather than biophysical realism.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TwoCompartmentParams:
    """Parameters for the reduced two-compartment model."""

    coupling_g: float = 0.05
    dend_tau_s: float = 0.02
    dend_E_L_mV: float = -65.0
    v_peak_mV: float = 30.0
    substeps: int = 5


def step_two_compartment_izh(
    *,
    v_s: np.ndarray,
    u: np.ndarray,
    v_d: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    I_soma: np.ndarray,
    I_dend: np.ndarray,
    dt_s: float,
    params: TwoCompartmentParams,
    active: np.ndarray,
    can_fire: np.ndarray,
) -> np.ndarray:
    """Integrate one step of the two-compartment Izhikevich+simplified dendrite.

    Args:
        v_s, u, v_d: state arrays (updated in-place)
        a,b,c,d: Izhikevich soma parameters
        I_soma, I_dend: input currents for soma and dendrite (exclude coupling)
        dt_s: integration step in seconds
        params: TwoCompartmentParams
        active: boolean mask: integrate soma dynamics only when active (not in abs refractory)
        can_fire: boolean mask: neuron is allowed to emit a spike this step

    Returns:
        fired_idx: np.ndarray of indices that spiked this step
    """

    dt_s = float(dt_s)
    dt_ms = dt_s * 1000.0
    sub = int(max(1, params.substeps))
    dt_sub_ms = dt_ms / float(sub)

    g_c = float(params.coupling_g)
    tau_d_ms = float(max(1e-3, params.dend_tau_s)) * 1000.0
    E_L_d = float(params.dend_E_L_mV)
    v_peak = float(params.v_peak_mV)

    # Integrate
    for _ in range(sub):
        # Dendrite always integrates (passive)
        dv_d = ((E_L_d - v_d) / tau_d_ms) + I_dend + (g_c * (v_s - v_d))
        v_d += dv_d * dt_sub_ms

        # Soma integrates only for active neurons
        if np.any(active):
            v_act = v_s[active]
            u_act = u[active]
            dv_s = (0.04 * v_act * v_act + 5.0 * v_act + 140.0 - u_act + I_soma[active] + (g_c * (v_d[active] - v_act)))
            du = a[active] * (b[active] * v_act - u_act)
            v_s[active] = v_act + dv_s * dt_sub_ms
            u[active] = u_act + du * dt_sub_ms

    # Spike detect (caller masks enforce refractoriness / min ISI)
    fired = can_fire & (v_s >= v_peak)
    if np.any(fired):
        v_s[fired] = c[fired]
        u[fired] += d[fired]

    return np.where(fired)[0].astype(np.int64)
