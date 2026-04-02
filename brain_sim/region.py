from __future__ import annotations

import math
from collections import deque
from typing import Optional

import numpy as np

from .logger import logger  # Assuming logger supports debug/info levels
from .neuron_models import TwoCompartmentParams, step_two_compartment_izh
from .cell_types import get_cell_type_spec


class NeuronSubclass:
    """
    Represents a population (subclass) of neurons within a brain region.
    Uses Izhikevich neuron model parameters with neuromodulator influences.
    """

    def __init__(self, neuron_type, count, base_params, neuromodulator, compartment_idx, region_centroid=None, rng: Optional[np.random.Generator] = None):
        self.neuron_type = neuron_type
        self.count = count
        self.compartment_idx = compartment_idx
        self.neuromodulator = neuromodulator
        self.rng = rng if rng is not None else np.random.default_rng()

        # -------------------------
        # S1: Cell-class presets for Izhikevich parameters
        # -------------------------
        # Preferred path: simulation passes pre-sampled arrays (deterministic and auditable).
        sampled = base_params.get("izh_sampled") if isinstance(base_params, dict) else None
        if isinstance(sampled, dict) and all(k in sampled for k in ("a", "b", "c", "d")):
            self.a = np.asarray(sampled["a"], dtype=float)
            self.b = np.asarray(sampled["b"], dtype=float)
            self.c = np.asarray(sampled["c"], dtype=float)
            self.d = np.asarray(sampled["d"], dtype=float)
        else:
            # Backwards-compatible legacy path: mean/std sampling.
            if neuron_type == "inhibitory":
                a_mean = base_params.get("a_mean", 0.1)
                a_std = base_params.get("a_std", 0.0)
                b_mean = base_params.get("b_mean", 0.2)
                b_std = base_params.get("b_std", 0.0)
                c_mean = base_params.get("c_mean", -65)
                c_std = base_params.get("c_std", 0.0)
                d_mean = base_params.get("d_mean", 2)
                d_std = base_params.get("d_std", 0.0)
            else:
                a_mean = base_params.get("a_mean", 0.02)
                a_std = base_params.get("a_std", 0.0)
                b_mean = base_params.get("b_mean", 0.2)
                b_std = base_params.get("b_std", 0.0)
                c_mean = base_params.get("c_mean", -65)
                c_std = base_params.get("c_std", 0.0)
                d_mean = base_params.get("d_mean", 8)
                d_std = base_params.get("d_std", 0.0)

            self.a = self.rng.normal(a_mean, a_std, count)
            self.b = self.rng.normal(b_mean, b_std, count)
            self.c = self.rng.normal(c_mean, c_std, count)
            self.d = self.rng.normal(d_mean, d_std, count)

        # Safety bounds (documented priors/presets should keep us within these).
        # Keep attributes for downstream neuromodulation clipping.
        self._a_clip_lo = float(base_params.get("a_clip_lo", 0.005))
        self._a_clip_hi = float(base_params.get("a_clip_hi", 0.2 if neuron_type == "inhibitory" else 0.04))
        self.a = np.clip(self.a, self._a_clip_lo, self._a_clip_hi)
        self.b = np.clip(self.b, float(base_params.get("b_clip_lo", 0.1)), float(base_params.get("b_clip_hi", 0.4)))
        self.c = np.clip(self.c, float(base_params.get("c_clip_lo", -75.0)), float(base_params.get("c_clip_hi", -50.0)))
        self.d = np.clip(self.d, float(base_params.get("d_clip_lo", 0.5)), float(base_params.get("d_clip_hi", 10.0)))

        self.v = self.rng.normal(self.c, 1.0, count)  # Initial membrane potentials near resting
        self.u = self.b * self.v  # Recovery variable

        # -------------------------
        # Set 5: Neuron model selection
        # -------------------------
        # Keep legacy model as the default for demo stability.
        self.neuron_model = str(base_params.get("neuron_model", "izhikevich_1c"))
        self.supports_compartments = self.neuron_model == "two_compartment"

        # Dendritic compartment voltage (only used when neuron_model == "two_compartment")
        # Initialize near soma resting value.
        self.v_dend = self.rng.normal(self.c, 1.0, count)

        # Two-compartment parameters (used when neuron_model == "two_compartment")
        self._two_comp_params = TwoCompartmentParams(
            coupling_g=float(base_params.get("two_compartment_coupling_g", 0.05)),
            dend_tau_s=float(base_params.get("two_compartment_dend_tau_s", 0.02)),
            dend_E_L_mV=float(base_params.get("two_compartment_dend_E_L_mV", float(np.mean(self.c)))),
            v_peak_mV=float(base_params.get("two_compartment_v_peak_mV", 30.0)),
            substeps=int(base_params.get("two_compartment_substeps", 5)),
        )
        self._nmda_nl_enabled = bool(base_params.get("two_compartment_nmda_nl_enabled", False))
        self._nmda_nl_gain = float(base_params.get("two_compartment_nmda_nl_gain", 0.0))
        self._nmda_nl_v_half_mV = float(base_params.get("two_compartment_nmda_nl_v_half_mV", -20.0))
        self._nmda_nl_slope_mV = float(base_params.get("two_compartment_nmda_nl_slope_mV", 10.0))
        self.I = np.zeros(count)  # Input currents

        # Set 13: optional biological subtype labels per neuron (strings like "RS", "PV")
        # Defaults to empty list; assigned by Simulation when taxonomy is enabled.
        self.subtype_labels: Optional[np.ndarray] = None


        # Constant bias current (applied each step). Used for severity/treatment modulation.
        self.I_bias = float(base_params.get('I_bias', 0.0))
        # -------------------------
        # Conductance-based synapses (Set 2: bi-exponential kinetics)
        # -------------------------
        # Reversal potentials (mV)
        self.E_ampa = float(base_params.get("E_ampa", 0.0))
        self.E_nmda = float(base_params.get("E_nmda", 0.0))
        self.E_gaba = float(base_params.get("E_gaba", -70.0))

        # Kinetics time constants (seconds)
        # Backwards-compat: if *_decay is absent, use legacy tau_* as decay.
        self.tau_ampa_rise = float(base_params.get("tau_ampa_rise", 1e-3))
        self.tau_ampa_decay = float(base_params.get("tau_ampa_decay", base_params.get("tau_ampa", 5e-3)))
        self.tau_nmda_rise = float(base_params.get("tau_nmda_rise", 5e-3))
        self.tau_nmda_decay = float(base_params.get("tau_nmda_decay", base_params.get("tau_nmda", 100e-3)))
        self.tau_gaba_rise = float(base_params.get("tau_gaba_rise", 1e-3))
        self.tau_gaba_decay = float(base_params.get("tau_gaba_decay", base_params.get("tau_gaba", 10e-3)))

        # Legacy attributes (used by older code/tests as 'decay')
        self.tau_ampa = float(self.tau_ampa_decay)
        self.tau_nmda = float(self.tau_nmda_decay)
        self.tau_gaba = float(self.tau_gaba_decay)

        # Bi-exponential states per receptor: x (rise) and g (conductance)
        self.x_ampa = np.zeros(count, dtype=float)
        self.x_nmda = np.zeros(count, dtype=float)
        self.x_gaba = np.zeros(count, dtype=float)

        self.g_ampa = np.zeros(count, dtype=float)
        self.g_nmda = np.zeros(count, dtype=float)
        self.g_gaba = np.zeros(count, dtype=float)

        # Set 5: compartmented synaptic state (only used when neuron_model == "two_compartment")
        # We keep legacy (non-compartmented) arrays above for compatibility.
        if self.supports_compartments:
            self.x_ampa_soma = np.zeros(count, dtype=float)
            self.x_nmda_soma = np.zeros(count, dtype=float)
            self.x_gaba_soma = np.zeros(count, dtype=float)

            self.g_ampa_soma = np.zeros(count, dtype=float)
            self.g_nmda_soma = np.zeros(count, dtype=float)
            self.g_gaba_soma = np.zeros(count, dtype=float)

            self.x_ampa_dend = np.zeros(count, dtype=float)
            self.x_nmda_dend = np.zeros(count, dtype=float)
            self.x_gaba_dend = np.zeros(count, dtype=float)

            self.g_ampa_dend = np.zeros(count, dtype=float)
            self.g_nmda_dend = np.zeros(count, dtype=float)
            self.g_gaba_dend = np.zeros(count, dtype=float)
        # NMDA Mg block parameter (mM)
        self.nmda_mg_mM = float(base_params.get("nmda_mg_mM", 1.0))

        # Optional receptor saturation (off by default)
        self.saturation_enabled = bool(base_params.get("saturation_enabled", False))
        self.g_max_ampa = float(base_params.get("g_max_ampa", 10.0))
        self.g_max_nmda = float(base_params.get("g_max_nmda", 10.0))
        self.g_max_gaba = float(base_params.get("g_max_gaba", 10.0))

        # -------------------------
        # Set 3: Background noise model (conductance-based OU)
        # -------------------------
        # bg_mode:
        #   - "conductance_ou": conductance-based OU background (default)
        #   - "current_legacy": legacy Poisson+Gaussian injected current noise
        #   - "off": disable background noise entirely
        self.bg_mode = str(base_params.get("bg_mode", "conductance_ou"))

        # OU parameters (conductance units; v in mV so currents are in model I units)
        self.bg_ou_mu_E = float(base_params.get("bg_ou_mu_E", 0.0))
        self.bg_ou_sigma_E = float(base_params.get("bg_ou_sigma_E", 0.0))
        self.bg_ou_tau_E_s = float(base_params.get("bg_ou_tau_E_s", 0.05))

        self.bg_ou_mu_I = float(base_params.get("bg_ou_mu_I", 0.0))
        self.bg_ou_sigma_I = float(base_params.get("bg_ou_sigma_I", 0.0))
        self.bg_ou_tau_I_s = float(base_params.get("bg_ou_tau_I_s", 0.05))

        corr = float(base_params.get("bg_ou_corr_frac", 0.0))
        self.bg_ou_corr_frac = float(np.clip(corr, 0.0, 1.0))

        # Variance-preserving mixture weights:
        #   g = sqrt(1-c)*g_ind + sqrt(c)*g_shared
        self._bg_mix_ind = math.sqrt(max(0.0, 1.0 - self.bg_ou_corr_frac))
        self._bg_mix_shared = math.sqrt(max(0.0, self.bg_ou_corr_frac))

        # OU state: independent per neuron conductances
        self.g_bgE_ind = np.full(count, self.bg_ou_mu_E, dtype=float)
        self.g_bgI_ind = np.full(count, self.bg_ou_mu_I, dtype=float)

        # OU state: shared (population-level) conductances
        self.g_bgE_shared = float(self.bg_ou_mu_E)
        self.g_bgI_shared = float(self.bg_ou_mu_I)

        # Increased default noise amplitude and rate to improve baseline spiking
        self.noise_amp = base_params.get('noise_amp', 0.05)  # increased from 0.03 to 0.05
        self.noise_rate = base_params.get('noise_rate', 0.5)  # increased from 0.4 to 0.5

        # Online firing-rate estimator (EMA) to avoid scanning spike history.
        self.rate_tau = float(base_params.get('rate_tau', 0.5))  # seconds
        self.rate_ema = 0.0


        # Per-neuron online firing-rate estimate (EMA). Enables activity-colored 3D visualization.
        self.rate_ema_neuron = np.zeros(count, dtype=float)
        # Postsynaptic spike trace for STDP (per neuron, decays exponentially).
        self.post_trace_tau = float(base_params.get('post_trace_tau', 20e-3))
        self.post_trace = np.zeros(count, dtype=float)

        # Bounded spike event log (for debugging/analytics). Full run-level recording is handled by Simulation.
        self.spikes = deque(maxlen=50000)  # (time, neuron_idx)
        self.refractory = np.zeros(count)  # Refractory timers
        self.last_spike_time = np.full(count, -np.inf)  # Track last spike times


        # Set 4: subtype-specific refractory/ISI and sodium-inactivation proxy
        # These parameters are passed via base_params by the Simulation builder.
        self.subtype = str(base_params.get(
            "subtype", "FS" if neuron_type == "inhibitory" else "RS"
        ))
        self.subtype_min_isi_s = float(base_params.get("subtype_min_isi_ms", 15.0)) / 1000.0
        self.subtype_abs_refractory_s = float(base_params.get("subtype_abs_refractory_ms", 10.0)) / 1000.0
        tau_ms = float(base_params.get("subtype_na_inact_tau_ms", 30.0))
        self.subtype_na_tau_s = max(1e-6, tau_ms / 1000.0)
        self.subtype_na_spike_drop = float(base_params.get("subtype_na_spike_drop", 0.5))
        self.subtype_na_min = float(base_params.get("subtype_na_min", 0.1))
        # Sodium inactivation proxy (1.0 = fully available)
        self.h_na = np.ones(count, dtype=float)

        self.excitability_adaptation = np.zeros(count)  # Adaptation variable

        # -------------------------
        # S2: Spatial coordinates (replace fixed 2mm scatter + improve honesty)
        # -------------------------
        # Neuron points are synthetic within-region scatter for visualization and
        # sanity checks, unless a mask/mesh sampling mode is explicitly enabled.
        from .viz.geometry_sampling import (
            SpatialSamplingMeta,
            radius_from_volume_mm3,
            sample_centroid_gaussian,
            sample_mask_uniform,
        )

        method = str(base_params.get("spatial_sampling_method", "centroid_gaussian"))
        # Use region volume to scale scatter: sigma = k * radius(volume).
        volume_mm3 = float(base_params.get("region_volume_mm3", 1000.0))
        k = float(base_params.get("spatial_sigma_k", 0.35))
        radius_mm = float(base_params.get("spatial_radius_mm", radius_from_volume_mm3(volume_mm3)))
        sigma_mm = float(base_params.get("spatial_sigma_mm", k * radius_mm))

        centroid = np.asarray(region_centroid if region_centroid is not None else np.zeros(3), dtype=float)

        if method == "centroid_gaussian":
            self.coordinates = sample_centroid_gaussian(
                rng=self.rng,
                centroid_mm=centroid,
                n=count,
                sigma_mm=sigma_mm,
                radius_mm=radius_mm,
            )
            geo = {"kind": "centroid_only", "atlas_file_hash": None}
        elif method == "mask_uniform":
            mask_pts = base_params.get("region_mask_points_mm", None)
            if mask_pts is None:
                raise RuntimeError(
                    "mask_uniform sampling selected but no region_mask_points_mm provided. "
                    "Provide region mask points or switch to centroid_gaussian."
                )
            self.coordinates = sample_mask_uniform(rng=self.rng, mask_points_mm=np.asarray(mask_pts), n=count)
            geo = {"kind": "mask_points", "atlas_file_hash": base_params.get("atlas_file_hash", None)}
            sigma_mm = None
            radius_mm = None
        elif method == "mesh_rejection":
            # Implemented in 3D visualization where PyVista/VTK are available.
            raise RuntimeError(
                "mesh_rejection sampling is not available in the simulation core. "
                "Enable it in the 3D viewer / visualization pipeline where the real mesh is loaded."
            )
        else:
            raise RuntimeError(
                f"Unknown spatial_sampling_method={method!r}. "
                "Valid: centroid_gaussian | mask_uniform | mesh_rejection"
            )

        # Store sampling metadata for run artifacts.
        self.spatial_sampling = SpatialSamplingMeta(
            method=method,
            sigma_mm=sigma_mm,
            radius_mm=radius_mm,
            volume_mm3=volume_mm3,
            k=k,
            geometry_source=geo,
        ).to_json()

        # Set 13: per-neuron cell subtype labels (optional)
        # When not provided, this remains None.
        self.subtype_labels: Optional[np.ndarray] = None

    def set_cell_subtypes(self, labels: np.ndarray, overrides: Optional[dict[str, dict[str, float]]] = None) -> None:
        """Assign Set 13 cell subtype labels and apply parameter presets.

        This does not change the neuron equations. It only overwrites the existing
        Izhikevich parameters (a,b,c,d) with subtype-specific presets, optionally
        overridden by config.

        Args:
            labels: array of subtype names ("RS","IB","PV","SOM","VIP") length=count
            overrides: optional mapping subtype -> {a,b,c,d} to override defaults
        """

        if labels is None:
            return
        lab = np.asarray(labels)
        if lab.shape[0] != int(self.count):
            raise ValueError(f"labels length {lab.shape[0]} != population size {self.count}")
        self.subtype_labels = lab.astype(str)
        ov = overrides or {}

        for nm in np.unique(self.subtype_labels):
            mask = self.subtype_labels == nm
            if not np.any(mask):
                continue
            spec = get_cell_type_spec(nm)
            # Apply optional overrides (only for a,b,c,d)
            dd = ov.get(str(nm), {}) if isinstance(ov, dict) else {}
            a = float(dd.get("a", spec.izh.a))
            b = float(dd.get("b", spec.izh.b))
            c = float(dd.get("c", spec.izh.c))
            d = float(dd.get("d", spec.izh.d))

            self.a[mask] = a
            self.b[mask] = b
            self.c[mask] = c
            self.d[mask] = d

        # Re-clip using the same safety bounds as initialization.
        self.a = np.clip(self.a, self._a_clip_lo, self._a_clip_hi)
        self.b = np.clip(self.b, 0.1, 0.4)
        self.c = np.clip(self.c, -75, -50)
        self.d = np.clip(self.d, 0.5, 10)

    def apply_neuromodulation(self, global_time):
        """Modulate intrinsic neuron parameters from receptor activations.

        Neuromodulators evolve on slower time scales than spiking dynamics. Here we keep the
        update simple and stable, but we avoid expensive debug-only work unless DEBUG logging
        is enabled.
        """
        D1 = float(self.neuromodulator.get_receptor_activation("DA", "D1")[self.compartment_idx])
        D2 = float(self.neuromodulator.get_receptor_activation("DA", "D2")[self.compartment_idx])
        HT1A = float(self.neuromodulator.get_receptor_activation("5-HT", "5HT1A")[self.compartment_idx])
        HT2A = float(self.neuromodulator.get_receptor_activation("5-HT", "5HT2A")[self.compartment_idx])

        recent_rate = float(self.rate_ema)  # EMA firing-rate proxy (Hz / neuron)
        receptor_sensitivity = float(np.clip(1.0 + 0.5 * (recent_rate - 0.01), 0.5, 1.5))

        D1_mod = D1 * receptor_sensitivity
        D2_mod = D2 * receptor_sensitivity
        HT1A_mod = HT1A * receptor_sensitivity
        HT2A_mod = HT2A * receptor_sensitivity

        debug = logger.would_log("DEBUG")
        if debug:
            a0_min, a0_max = float(self.a.min()), float(self.a.max())
            b0_min, b0_max = float(self.b.min()), float(self.b.max())
            noise0 = float(self.noise_amp)

        # In-place updates to reduce temporary allocations
        self.a *= 1.0 + 0.1 * D1_mod - 0.07 * D2_mod
        np.clip(self.a, self._a_clip_lo, self._a_clip_hi, out=self.a)

        self.b *= 1.0 - 0.05 * HT1A_mod + 0.08 * HT2A_mod
        np.clip(self.b, 0.1, 0.4, out=self.b)

        self.noise_amp = float(np.clip(self.noise_amp * (1.0 + 0.05 * D1_mod - 0.03 * D2_mod), 0.005, 0.07))

        if debug:
            logger.debug(
                f"Neuromodulation @ {global_time:.3f}s: a range {a0_min:.4f}-{a0_max:.4f} -> "
                f"{float(self.a.min()):.4f}-{float(self.a.max()):.4f}"
            )
            logger.debug(
                f"Neuromodulation @ {global_time:.3f}s: b range {b0_min:.4f}-{b0_max:.4f} -> "
                f"{float(self.b.min()):.4f}-{float(self.b.max()):.4f}"
            )
            logger.debug(f"Neuromodulation @ {global_time:.3f}s: noise_amp {noise0:.4f} -> {self.noise_amp:.4f}")

    # -------------------------
    # Synaptic conductance API
    # -------------------------
    def _scatter_add(self, arr: np.ndarray, idx: np.ndarray, val: np.ndarray) -> None:
        """Scatter-add helper for synaptic events.

        Strategy:
        - For small event counts, use ``np.add.at`` (low overhead, no large temp arrays).
        - For larger event counts (especially with many duplicates), use ``np.bincount``.
        """
        if idx.size == 0:
            return
        idx = idx.astype(np.int64, copy=False)
        if idx.min(initial=0) < 0 or idx.max(initial=-1) >= arr.size:
            # Fallback (should not happen in correct usage)
            np.add.at(arr, idx, val)
            return

        # Heuristic switch: bincount allocates minlength=arr.size, so prefer it only when events are sizable.
        if idx.size >= 1024 and idx.size >= (arr.size // 8):
            arr += np.bincount(idx, weights=val.astype(float, copy=False), minlength=arr.size)
        else:
            np.add.at(arr, idx, val)

    def g_ampa_add(self, post_idx: np.ndarray, g: np.ndarray) -> None:
        self._scatter_add(self.g_ampa, post_idx, g)

    def g_nmda_add(self, post_idx: np.ndarray, g: np.ndarray) -> None:
        self._scatter_add(self.g_nmda, post_idx, g)

    def g_gaba_add(self, post_idx: np.ndarray, g: np.ndarray) -> None:
        self._scatter_add(self.g_gaba, post_idx, g)

    # Set 2: deliver into rise-state x_* (not directly into g_*)
    def x_ampa_add(self, post_idx: np.ndarray, x: np.ndarray) -> None:
        if getattr(self, "supports_compartments", False):
            # Default for two-compartment: excitatory drive primarily targets dendrite.
            self._scatter_add(self.x_ampa_dend, post_idx, x)
        else:
            self._scatter_add(self.x_ampa, post_idx, x)

    def x_nmda_add(self, post_idx: np.ndarray, x: np.ndarray) -> None:
        if getattr(self, "supports_compartments", False):
            self._scatter_add(self.x_nmda_dend, post_idx, x)
        else:
            self._scatter_add(self.x_nmda, post_idx, x)

    def x_gaba_add(self, post_idx: np.ndarray, x: np.ndarray) -> None:
        if getattr(self, "supports_compartments", False):
            # Default for two-compartment: inhibitory drive is perisomatic unless explicitly split.
            self._scatter_add(self.x_gaba_soma, post_idx, x)
        else:
            self._scatter_add(self.x_gaba, post_idx, x)

    # Set 5: explicit compartment targets (used by SynapseMatrix.deliver when neuron_model=="two_compartment")
    def x_ampa_soma_add(self, post_idx: np.ndarray, x: np.ndarray) -> None:
        self._scatter_add(self.x_ampa_soma, post_idx, x)

    def x_ampa_dend_add(self, post_idx: np.ndarray, x: np.ndarray) -> None:
        self._scatter_add(self.x_ampa_dend, post_idx, x)

    def x_nmda_soma_add(self, post_idx: np.ndarray, x: np.ndarray) -> None:
        self._scatter_add(self.x_nmda_soma, post_idx, x)

    def x_nmda_dend_add(self, post_idx: np.ndarray, x: np.ndarray) -> None:
        self._scatter_add(self.x_nmda_dend, post_idx, x)

    def x_gaba_soma_add(self, post_idx: np.ndarray, x: np.ndarray) -> None:
        self._scatter_add(self.x_gaba_soma, post_idx, x)

    def x_gaba_dend_add(self, post_idx: np.ndarray, x: np.ndarray) -> None:
        self._scatter_add(self.x_gaba_dend, post_idx, x)

    def _update_conductances_biexp(self, dt: float) -> None:
        """Update bi-exponential receptor states (Euler).

        Continuous-time form:
            dx/dt = -x/τ_r + S(t)
            dg/dt = -g/τ_d + x

        Spike arrivals are handled as discrete increments to x_* (see SynapseMatrix.deliver).
        """
        dt = float(dt)

        def _update_pair(x: np.ndarray, g: np.ndarray, tau_r: float, tau_d: float, sat_en: bool, g_max: float) -> None:
            """Bi-exponential Euler update.

            Important: use the *current* rise-state x (including any spike increments)
            to drive g *before* decaying x. This ensures a physical PSP shape (rise then decay)
            and avoids the tau_r==dt edge case where x would be zeroed before contributing.
            """
            # 1) Update conductance using current x
            if tau_d > 0:
                if sat_en and g_max > 0:
                    # soft saturation: reduce effective drive as g approaches g_max
                    fac = 1.0 - (g / float(g_max))
                    np.clip(fac, 0.0, 1.0, out=fac)
                    g += dt * ((-g / float(tau_d)) + x * fac)
                else:
                    g += dt * ((-g / float(tau_d)) + x)
                np.maximum(g, 0.0, out=g)
                if sat_en and g_max > 0:
                    np.minimum(g, float(g_max), out=g)
            else:
                g.fill(0.0)

            # 2) Decay rise-state
            if tau_r > 0:
                x -= (dt / float(tau_r)) * x
                np.maximum(x, 0.0, out=x)
            else:
                x.fill(0.0)

        sat = bool(getattr(self, 'saturation_enabled', False))
        if getattr(self, "supports_compartments", False):
            # Two-compartment: update soma and dendrite receptor states separately,
            # then expose legacy totals (x_*, g_*) for compatibility.
            _update_pair(self.x_ampa_soma, self.g_ampa_soma, self.tau_ampa_rise, self.tau_ampa_decay, sat, float(self.g_max_ampa))
            _update_pair(self.x_nmda_soma, self.g_nmda_soma, self.tau_nmda_rise, self.tau_nmda_decay, sat, float(self.g_max_nmda))
            _update_pair(self.x_gaba_soma, self.g_gaba_soma, self.tau_gaba_rise, self.tau_gaba_decay, sat, float(self.g_max_gaba))

            _update_pair(self.x_ampa_dend, self.g_ampa_dend, self.tau_ampa_rise, self.tau_ampa_decay, sat, float(self.g_max_ampa))
            _update_pair(self.x_nmda_dend, self.g_nmda_dend, self.tau_nmda_rise, self.tau_nmda_decay, sat, float(self.g_max_nmda))
            _update_pair(self.x_gaba_dend, self.g_gaba_dend, self.tau_gaba_rise, self.tau_gaba_decay, sat, float(self.g_max_gaba))

            # Legacy totals
            np.add(self.x_ampa_soma, self.x_ampa_dend, out=self.x_ampa)
            np.add(self.x_nmda_soma, self.x_nmda_dend, out=self.x_nmda)
            np.add(self.x_gaba_soma, self.x_gaba_dend, out=self.x_gaba)
            np.add(self.g_ampa_soma, self.g_ampa_dend, out=self.g_ampa)
            np.add(self.g_nmda_soma, self.g_nmda_dend, out=self.g_nmda)
            np.add(self.g_gaba_soma, self.g_gaba_dend, out=self.g_gaba)
        else:
            _update_pair(self.x_ampa, self.g_ampa, self.tau_ampa_rise, self.tau_ampa_decay, sat, float(self.g_max_ampa))
            _update_pair(self.x_nmda, self.g_nmda, self.tau_nmda_rise, self.tau_nmda_decay, sat, float(self.g_max_nmda))
            _update_pair(self.x_gaba, self.g_gaba, self.tau_gaba_rise, self.tau_gaba_decay, sat, float(self.g_max_gaba))

    def _decay_conductances(self, dt: float) -> None:
        # Backwards-compat name; now uses bi-exponential kinetics.
        self._update_conductances_biexp(dt)

    def _nmda_gate(self, v: np.ndarray) -> np.ndarray:
        """Standard voltage-dependent Mg block for NMDA.

        Uses a common canonical form (Jahr & Stevens-style):
            B(v) = 1 / (1 + (Mg/3.57) * exp(-0.062 * v_mV))

        v is expected in mV.
        """
        mg = float(getattr(self, 'nmda_mg_mM', 1.0))
        v = v.astype(float, copy=False)
        return 1.0 / (1.0 + (mg / 3.57) * np.exp(-0.062 * v))

    def _nmda_dend_nonlinearity(self, v_d: np.ndarray) -> np.ndarray:
        """Optional dendritic NMDA nonlinearity (Set 5).

        When enabled, NMDA current in the dendrite is scaled by:
            NL(v) = 1 + gain * sigmoid((v - v_half)/slope)
        Off by default.
        """
        if not bool(getattr(self, '_nmda_nl_enabled', False)):
            return 1.0
        gain = float(getattr(self, '_nmda_nl_gain', 0.0))
        if gain == 0.0:
            return 1.0
        v_half = float(getattr(self, '_nmda_nl_v_half_mV', -20.0))
        slope = float(getattr(self, '_nmda_nl_slope_mV', 10.0))
        slope = float(slope) if slope != 0.0 else 1.0
        z = (v_d.astype(float, copy=False) - v_half) / slope
        # stable sigmoid
        return 1.0 + gain * (1.0 / (1.0 + np.exp(-z)))


    def _step_bg_ou(self, dt: float):
        """Step OU background conductances and return mixed (gE, gI).

        OU SDE (Euler-Maruyama):
            dg = -(g - mu)/tau * dt + sigma * sqrt(dt) * N(0,1)

        Maintains per-neuron independent OU states and a shared OU state per population.

        Mixture (variance-preserving):
            g = sqrt(1-corr_frac)*g_ind + sqrt(corr_frac)*g_shared

        Conductances are clamped to >=0 after update.
        """
        dt = float(dt)
        if dt <= 0.0:
            return self.g_bgE_ind * 0.0, self.g_bgI_ind * 0.0

        sqrt_dt = math.sqrt(dt)

        # Shared components (scalars)
        if self.bg_ou_tau_E_s > 0:
            self.g_bgE_shared += (-(self.g_bgE_shared - self.bg_ou_mu_E) / self.bg_ou_tau_E_s) * dt + self.bg_ou_sigma_E * sqrt_dt * float(self.rng.normal())
            if self.g_bgE_shared < 0.0:
                self.g_bgE_shared = 0.0
        else:
            self.g_bgE_shared = float(max(0.0, self.bg_ou_mu_E))

        if self.bg_ou_tau_I_s > 0:
            self.g_bgI_shared += (-(self.g_bgI_shared - self.bg_ou_mu_I) / self.bg_ou_tau_I_s) * dt + self.bg_ou_sigma_I * sqrt_dt * float(self.rng.normal())
            if self.g_bgI_shared < 0.0:
                self.g_bgI_shared = 0.0
        else:
            self.g_bgI_shared = float(max(0.0, self.bg_ou_mu_I))

        # Independent components (vectors)
        if self.bg_ou_tau_E_s > 0:
            self.g_bgE_ind += (-(self.g_bgE_ind - self.bg_ou_mu_E) / self.bg_ou_tau_E_s) * dt + self.bg_ou_sigma_E * sqrt_dt * self.rng.normal(size=self.count)
            np.maximum(self.g_bgE_ind, 0.0, out=self.g_bgE_ind)
        else:
            self.g_bgE_ind.fill(max(0.0, self.bg_ou_mu_E))

        if self.bg_ou_tau_I_s > 0:
            self.g_bgI_ind += (-(self.g_bgI_ind - self.bg_ou_mu_I) / self.bg_ou_tau_I_s) * dt + self.bg_ou_sigma_I * sqrt_dt * self.rng.normal(size=self.count)
            np.maximum(self.g_bgI_ind, 0.0, out=self.g_bgI_ind)
        else:
            self.g_bgI_ind.fill(max(0.0, self.bg_ou_mu_I))

        # Mix shared + independent
        gE = self._bg_mix_ind * self.g_bgE_ind + self._bg_mix_shared * float(self.g_bgE_shared)
        gI = self._bg_mix_ind * self.g_bgI_ind + self._bg_mix_shared * float(self.g_bgI_shared)

        np.maximum(gE, 0.0, out=gE)
        np.maximum(gI, 0.0, out=gI)

        return gE, gI

    def step(self, dt, global_time):
        """Advance the neuron population by one step.

        Set 5: dispatches between the legacy single-compartment Izhikevich model
        and the optional two-compartment reduced model.
        """
        model = str(getattr(self, "neuron_model", "izhikevich_1c")).lower()
        if model == "two_compartment":
            return self._step_two_compartment(dt, global_time)
        return self._step_izhikevich_1c(dt, global_time)

    def _step_izhikevich_1c(self, dt, global_time):
        """Legacy single-compartment Izhikevich step (default demo path)."""
        self.apply_neuromodulation(global_time)

        # Decay synaptic conductances
        self._decay_conductances(dt)

        # Decay postsynaptic trace (STDP helper)
        if self.post_trace_tau > 0:
            self.post_trace *= math.exp(-dt / self.post_trace_tau)

        # Convert conductances to current and add to input
        gate = self._nmda_gate(self.v)
        I_syn = (
            self.g_ampa * (self.E_ampa - self.v)
            + (self.g_nmda * gate) * (self.E_nmda - self.v)
            + self.g_gaba * (self.E_gaba - self.v)
        )
        self.I += I_syn

        # Generate Poisson noise spikes and Gaussian noise, add to input currents        # -------------------------
        # Set 3: Background noise injection
        # -------------------------
        # Replace legacy injected-current noise with conductance-based OU background.
        # Legacy path remains available for compatibility via bg_mode="current_legacy".
        mode = str(getattr(self, "bg_mode", "conductance_ou")).lower()

        if mode in {"conductance_ou", "ou", "conductance"}:
            gE, gI = self._step_bg_ou(dt)
            # Use existing reversal potentials for excitatory/inhibitory background.
            I_bg = gE * (self.E_ampa - self.v) + gI * (self.E_gaba - self.v)
            self.I += I_bg

        elif mode in {"current_legacy", "legacy"}:
            # Legacy: Poisson 'kicks' + Gaussian injected current noise
            poisson_spikes = self.rng.poisson(self.noise_rate * dt, self.count)
            self.I += poisson_spikes * self.noise_amp + self.rng.normal(0, 0.015, self.count)

        elif mode in {"off", "none", "disabled"}:
            pass

        else:
            # Unknown -> default to conductance OU (safe & deterministic)
            gE, gI = self._step_bg_ou(dt)
            I_bg = gE * (self.E_ampa - self.v) + gI * (self.E_gaba - self.v)
            self.I += I_bg

# increased Gaussian noise std


        # Add constant bias current (scalar).
        if self.I_bias != 0.0:
            self.I += float(self.I_bias)
        # Decay excitability adaptation factor
        self.excitability_adaptation *= 0.995

        # -------------------------------
        # Izhikevich membrane dynamics (dt-robust)
        # -------------------------------
        # Canonical Izhikevich equations are expressed in milliseconds; dt is seconds.
        dt_ms = float(dt) * 1000.0

        # To avoid changing model meaning when dt > 1 ms, integrate using fixed-size substeps
        # (default 1 ms). Spike detection is also performed per-substep so firing-rate estimates
        # remain approximately dt-invariant.
        max_substep_ms = 1.0
        n_sub = int(max(1, math.ceil(dt_ms / max_substep_ms)))
        dt_sub = float(dt) / float(n_sub)  # seconds
        dt_sub_ms = dt_sub * 1000.0

        fired_counts = np.zeros(self.count, dtype=float)
        fired_any = np.zeros(self.count, dtype=bool)

        for s in range(n_sub):
            # Identify neurons not in refractory period at the start of this substep.
            active = self.refractory <= 0
            if np.any(active):
                v_act = self.v[active]
                u_act = self.u[active]
                I_act = self.I[active]

                dv = (0.04 * v_act * v_act + 5.0 * v_act + 140.0 - u_act + I_act) * dt_sub_ms
                v_new = v_act + dv

                du = (self.a[active] * (self.b[active] * v_new - u_act)) * dt_sub_ms
                u_new = u_act + du

                self.v[active] = v_new
                self.u[active] = u_new

            # Clip voltages to physiological ranges
            np.clip(self.v, -90, 40, out=self.v)
            np.clip(self.u, -90, 40, out=self.u)

            # Substep time (end of substep).
            t1 = float(global_time + (s + 1) * dt_sub)

            # Set 4: dynamic refractory gating using subtype-specific minimum ISI and a sodium-inactivation proxy.
            # Sodium availability recovery (proxy)
            self.h_na += (1.0 - self.h_na) * (dt_sub / self.subtype_na_tau_s)
            np.clip(self.h_na, 0.0, 1.0, out=self.h_na)

            eff_min_isi = self.subtype_min_isi_s * (1.0 + (1.0 - self.h_na))
            fired_sub = np.where((self.v >= 30) & active & ((t1 - self.last_spike_time) > eff_min_isi))[0]
            if fired_sub.size > 0:
                if logger.would_log("DEBUG"):
                    logger.debug(f"Step {t1:.3f}s: Neurons fired: {int(fired_sub.size)} out of {self.count}")

                fired_any[fired_sub] = True
                fired_counts[fired_sub] += 1.0

                # Update postsynaptic trace for STDP.
                self.post_trace[fired_sub] += 1.0

                # Record spikes (time, local neuron index)
                self.spikes.extend((t1, int(i)) for i in fired_sub)

                # Reset/adaptation for fired neurons
                self.v[fired_sub] = self.c[fired_sub] + self.rng.normal(0.0, 1.0, size=fired_sub.size)
                # Sodium inactivation proxy: reduce availability on spike (Set 4)
                self.h_na[fired_sub] = np.maximum(self.h_na[fired_sub] - self.subtype_na_spike_drop, self.subtype_na_min)

                # Subtype-specific absolute refractory. We add dt_sub so that after the end-of-substep decrement
                # the timer equals the intended refractory duration.
                self.refractory[fired_sub] = self.subtype_abs_refractory_s * (1.0 + (1.0 - self.h_na[fired_sub])) + dt_sub
                self.u[fired_sub] += self.d[fired_sub] + self.rng.normal(0.0, 1.0, size=fired_sub.size)

                self.excitability_adaptation[fired_sub] += 0.005
                a_new = self.a[fired_sub] * (1.0 - 0.1 * self.excitability_adaptation[fired_sub])
                self.a[fired_sub] = np.clip(a_new, self._a_clip_lo, self._a_clip_hi)

                self.last_spike_time[fired_sub] = t1

            # Advance refractory timers for the next substep.
            self.refractory = np.maximum(0.0, self.refractory - dt_sub)

        fired = np.where(fired_any)[0]

        # Update online firing-rate estimate (Hz per neuron).
        if self.count > 0 and dt > 0:
            alpha = math.exp(-dt / self.rate_tau) if self.rate_tau > 0 else 0.0
            inst_rate = float(np.sum(fired_counts)) / (self.count * dt)
            self.rate_ema = alpha * self.rate_ema + (1.0 - alpha) * inst_rate

            inst_rate_n = fired_counts / dt
            self.rate_ema_neuron = alpha * self.rate_ema_neuron + (1.0 - alpha) * inst_rate_n

        # Clear input currents for next timestep
        self.I.fill(0)

        return fired

    def _step_two_compartment(self, dt, global_time):
        """Two-compartment reduced model step.

        Soma uses the same Izhikevich dynamics as the legacy model.
        Dendrite is a passive compartment with coupling to the soma.
        Synaptic conductances are routed to soma vs dendrite.

        Notes:
          - Downstream API stays compatible: `self.v` is soma voltage.
          - Background noise (Set 3) is applied at the soma (conductance-based).
        """
        if not getattr(self, "supports_compartments", False):
            # Safety: if config requests two_compartment but state wasn't allocated.
            self.supports_compartments = True
            # allocate minimal dend state
            self.v_dend = self.rng.normal(self.c, 1.0, self.count)
            self.x_ampa_soma = np.zeros(self.count, dtype=float)
            self.x_nmda_soma = np.zeros(self.count, dtype=float)
            self.x_gaba_soma = np.zeros(self.count, dtype=float)
            self.g_ampa_soma = np.zeros(self.count, dtype=float)
            self.g_nmda_soma = np.zeros(self.count, dtype=float)
            self.g_gaba_soma = np.zeros(self.count, dtype=float)
            self.x_ampa_dend = np.zeros(self.count, dtype=float)
            self.x_nmda_dend = np.zeros(self.count, dtype=float)
            self.x_gaba_dend = np.zeros(self.count, dtype=float)
            self.g_ampa_dend = np.zeros(self.count, dtype=float)
            self.g_nmda_dend = np.zeros(self.count, dtype=float)
            self.g_gaba_dend = np.zeros(self.count, dtype=float)

        self.apply_neuromodulation(global_time)

        # Decay synaptic receptor states (bi-exponential, Set 2) for both compartments.
        self._decay_conductances(dt)

        # Decay postsynaptic trace (STDP helper)
        if self.post_trace_tau > 0:
            self.post_trace *= math.exp(-dt / self.post_trace_tau)

        # Canonical Izhikevich equations are expressed in milliseconds; dt is seconds.
        dt_ms = float(dt) * 1000.0
        max_substep_ms = 1.0
        n_sub = int(max(1, math.ceil(dt_ms / max_substep_ms)))
        dt_sub = float(dt) / float(n_sub)
        dt_sub_ms = dt_sub * 1000.0

        # Background noise states (Set 3) are updated once per outer step (dt).
        mode = str(getattr(self, "bg_mode", "conductance_ou")).lower()
        gE = gI = None
        if mode in {"conductance_ou", "ou", "conductance"}:
            gE, gI = self._step_bg_ou(dt)
        elif mode in {"current_legacy", "legacy"}:
            poisson_spikes = self.rng.poisson(self.noise_rate * dt, self.count)
            self.I += poisson_spikes * self.noise_amp + self.rng.normal(0, 0.015, self.count)
        elif mode in {"off", "none", "disabled"}:
            pass
        else:
            gE, gI = self._step_bg_ou(dt)

        # Bias current (scalar)
        if self.I_bias != 0.0:
            self.I += float(self.I_bias)

        # Decay excitability adaptation factor
        self.excitability_adaptation *= 0.995

        fired_counts = np.zeros(self.count, dtype=float)
        fired_any = np.zeros(self.count, dtype=bool)

        for s in range(n_sub):
            # Substep end time
            t1 = float(global_time + (s + 1) * dt_sub)

            # Dynamic refractory gating (Set 4): Na proxy recovery
            self.h_na += (1.0 - self.h_na) * (dt_sub / self.subtype_na_tau_s)
            np.clip(self.h_na, 0.0, 1.0, out=self.h_na)

            eff_min_isi = self.subtype_min_isi_s * (1.0 + (1.0 - self.h_na))

            active = self.refractory <= 0.0
            can_fire = active & ((t1 - self.last_spike_time) > eff_min_isi)

            # Compute synaptic currents routed to soma vs dendrite using current voltages.
            v_s = self.v
            v_d = self.v_dend

            gate_s = self._nmda_gate(v_s)
            gate_d = self._nmda_gate(v_d)
            nl_d = self._nmda_dend_nonlinearity(v_d)

            I_soma_syn = (
                self.g_ampa_soma * (self.E_ampa - v_s)
                + (self.g_nmda_soma * gate_s) * (self.E_nmda - v_s)
                + self.g_gaba_soma * (self.E_gaba - v_s)
            )
            I_dend_syn = (
                self.g_ampa_dend * (self.E_ampa - v_d)
                + (self.g_nmda_dend * gate_d) * (self.E_nmda - v_d) * nl_d
                + self.g_gaba_dend * (self.E_gaba - v_d)
            )

            # Background OU currents depend on voltage via reversal potentials.
            I_bg_soma = 0.0
            if gE is not None and gI is not None:
                I_bg_soma = gE * (self.E_ampa - v_s) + gI * (self.E_gaba - v_s)

            I_soma_total = self.I + I_soma_syn + I_bg_soma

            fired_sub = step_two_compartment_izh(
                v_s=self.v,
                u=self.u,
                v_d=self.v_dend,
                a=self.a,
                b=self.b,
                c=self.c,
                d=self.d,
                I_soma=I_soma_total,
                I_dend=I_dend_syn,
                dt_s=dt_sub,
                active=active,
                can_fire=can_fire,
                params=self._two_comp_params,
            )

            # Clip to physiological ranges
            np.clip(self.v, -90, 40, out=self.v)
            np.clip(self.u, -90, 40, out=self.u)
            np.clip(self.v_dend, -90, 40, out=self.v_dend)

            if fired_sub.size > 0:
                fired_any[fired_sub] = True
                fired_counts[fired_sub] += 1.0

                # Update postsynaptic trace for STDP.
                self.post_trace[fired_sub] += 1.0

                # Record spikes (time, local neuron index)
                self.spikes.extend((t1, int(i)) for i in fired_sub)

                # Add small reset noise around c, as in legacy implementation.
                self.v[fired_sub] = self.c[fired_sub] + self.rng.normal(0.0, 1.0, size=fired_sub.size)

                # Sodium inactivation proxy: reduce availability on spike (Set 4)
                self.h_na[fired_sub] = np.maximum(self.h_na[fired_sub] - self.subtype_na_spike_drop, self.subtype_na_min)

                # Subtype-specific absolute refractory (scaled by Na availability)
                self.refractory[fired_sub] = self.subtype_abs_refractory_s * (1.0 + (1.0 - self.h_na[fired_sub])) + dt_sub

                # u already incremented by d in the model step; add stochasticity only
                self.u[fired_sub] += self.rng.normal(0.0, 1.0, size=fired_sub.size)

                # Excitability adaptation (legacy heuristic)
                self.excitability_adaptation[fired_sub] += 0.005
                a_new = self.a[fired_sub] * (1.0 - 0.1 * self.excitability_adaptation[fired_sub])
                self.a[fired_sub] = np.clip(a_new, self._a_clip_lo, self._a_clip_hi)

                self.last_spike_time[fired_sub] = t1

            # Advance refractory timers for the next substep.
            self.refractory = np.maximum(0.0, self.refractory - dt_sub)

        fired = np.where(fired_any)[0]

        # Update online firing-rate estimate (Hz per neuron).
        if self.count > 0 and dt > 0:
            alpha = math.exp(-dt / self.rate_tau) if self.rate_tau > 0 else 0.0
            inst_rate = float(np.sum(fired_counts)) / (self.count * dt)
            self.rate_ema = alpha * self.rate_ema + (1.0 - alpha) * inst_rate

            inst_rate_n = fired_counts / dt
            self.rate_ema_neuron = alpha * self.rate_ema_neuron + (1.0 - alpha) * inst_rate_n

        # Clear input currents for next timestep
        self.I.fill(0)
        return fired


    def reset(self):
        """
        Reset neuron state: clear spikes, log current accumulation, and reset timers.
        """
        logger.info(f"Resetting neuron subclass '{self.neuron_type}' with {self.count} neurons.")
        logger.info(f"Current accumulation before reset: mean={np.mean(self.I):.4f}, std={np.std(self.I):.4f}")

        self.spikes.clear()
        self.rate_ema = 0.0
        self.rate_ema_neuron.fill(0.0)
        self.post_trace.fill(0.0)
        self.refractory.fill(0)
        self.last_spike_time.fill(-np.inf)
        if hasattr(self, "h_na"):
            self.h_na.fill(1.0)
        self.excitability_adaptation.fill(0)
        self.I.fill(0)


class BrainRegion:
    """
    Represents a brain region containing multiple neuron populations.
    Keeps anatomical centroid and global index offset.
    """

    def __init__(self, name, centroid=None):
        self.name = name
        self.populations = []
        self.centroid = np.array(centroid) if centroid is not None else np.zeros(3)
        self.global_offset = 0  # Set by simulation for global indexing

    @property
    def neuron_count(self):
        """
        Total neurons across all populations in this region.
        """
        return sum(pop.count for pop in self.populations)

    @property
    def spikes(self):
        """
        Aggregate spikes from all populations as list of (time, global_neuron_idx).
        """
        aggregated_spikes = []
        neuron_offset = 0
        for pop in self.populations:
            for t, local_id in pop.spikes:
                # Prefer explicit population global offsets (set by Simulation). Fall back to
                # region-global offset + running population offset for standalone usage/tests.
                base = int(getattr(pop, "global_offset", int(getattr(self, "global_offset", 0)) + neuron_offset))
                global_id = base + int(local_id)
                aggregated_spikes.append((t, global_id))
            neuron_offset += pop.count
        return aggregated_spikes

    def add_population(self, population):
        """
        Add a neuron population to this region.
        """
        self.populations.append(population)
        logger.info(f"Added population '{population.neuron_type}' with {population.count} neurons to region '{self.name}'")

    def step(self, dt, t):
        """
        Step all neuron populations by dt and return region-local spike indices for this timestep.
        """
        step_spikes = []
        neuron_offset = 0
        for pop in self.populations:
            fired = pop.step(dt, t)
            if fired is not None and len(fired) > 0:
                step_spikes.extend((neuron_offset + int(i)) for i in fired)
            neuron_offset += pop.count
        return step_spikes

    def reset(self):
        """
        Reset all neuron populations in the region.
        """
        for pop in self.populations:
            pop.reset()
        logger.info(f"Reset all populations in region '{self.name}'")
