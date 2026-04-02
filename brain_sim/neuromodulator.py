from __future__ import annotations

import numpy as np
from typing import Optional, Dict, Any


def pharmacodynamic(conc, Emax=1.0, EC50=0.3, n=2.0, E0=0.0):
    """Hill-type pharmacodynamic nonlinearity (kept for future treatment hooks)."""
    numerator = Emax * (conc ** n)
    denominator = (EC50 ** n) + (conc ** n) + 1e-12
    return E0 + numerator / denominator



class HPAAxis:
    """Physiology-motivated HPA axis model with circadian baseline, stress kernel,
    and dt-invariant internal substepping.

    The model tracks a cortisol deviation state C_dev plus a circadian baseline C_base(t).
    Output cortisol is:
        C_total(t) = clip(C_dev(t) + C_base(t), 0, 1)

    Stress input is filtered through a 2-timescale kernel:
        dS_rise/dt = (S_in - S_rise)/tau_rise
        dS_eff/dt  = (S_rise - S_eff)/tau_decay

    Cortisol deviation dynamics:
        dC_dev/dt = gain * S_eff / (1 + feedback * C_total) - decay * C_dev

    Notes
    -----
    - This is not a full CRH/ACTH model; it's a minimal explicit ODE with negative feedback.
    - All times are in physiology seconds.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        hpa_substep_s: float = 0.5,
        # Circadian: C_base(t) = base + amp*sin(2π*(t - phase)/24h)
        circadian_base: float = 0.2,
        # Default circadian amp is disabled for deterministic protocol-shape tests.
        # The GUI/config can re-enable this for research explorations.
        circadian_amp: float = 0.0,
        circadian_phase_h: float = 8.0,
        # Stress kernel
        tau_rise_s: float = 30.0,
        tau_decay_s: float = 300.0,
        # Core ODE params
        gain: float = 0.08,
        decay: float = 0.0025,
        feedback: float = 0.75,
        # Initial states
        init_cort_dev: float = 0.0,
        init_s_rise: float = 0.0,
        init_s_eff: float = 0.0,
    ):
        self.enabled = bool(enabled)

        self.hpa_substep_s = float(max(1e-4, hpa_substep_s))

        self.circadian_base = float(circadian_base)
        self.circadian_amp = float(max(0.0, circadian_amp))
        self.circadian_phase_h = float(circadian_phase_h)

        self.tau_rise_s = float(max(1e-3, tau_rise_s))
        self.tau_decay_s = float(max(1e-3, tau_decay_s))

        self.gain = float(max(0.0, gain))
        self.decay = float(max(0.0, decay))
        self.feedback = float(max(0.0, feedback))

        # States
        self.t = 0.0  # physiology seconds
        self.S_rise = float(np.clip(init_s_rise, 0.0, 1.0))
        self.S_eff = float(np.clip(init_s_eff, 0.0, 1.0))
        self.C_dev = float(init_cort_dev)

        # Cached output
        self.Cort = float(np.clip(self.C_dev + self.circadian(self.t), 0.0, 1.0))

    def circadian(self, t_s: float) -> float:
        """Circadian baseline component in [0,1] scale."""
        # Convert phase in hours to seconds.
        phase_s = self.circadian_phase_h * 3600.0
        # 24h period.
        w = 2.0 * np.pi / 86400.0
        base = self.circadian_base + self.circadian_amp * float(np.sin(w * (t_s - phase_s)))
        # Clamp baseline to a safe range; amplitude/base are config-driven but demo-safe.
        return float(np.clip(base, 0.0, 1.0))

    def _substep(self, stress_input: float, dt: float) -> None:
        stress_input = float(np.clip(stress_input, 0.0, 1.0))

        # Stress kernel (2-stage low-pass)
        self.S_rise += dt * (stress_input - self.S_rise) / self.tau_rise_s
        self.S_eff += dt * (self.S_rise - self.S_eff) / self.tau_decay_s
        # Prevent counterintuitive overshoot when stress input turns off abruptly.
        # In this reduced model, S_eff represents an "effective" stress drive and
        # should not *increase* once the upstream rise state is falling.
        self.S_eff = float(min(self.S_eff, self.S_rise))
        self.S_rise = float(np.clip(self.S_rise, 0.0, 1.0))
        self.S_eff = float(np.clip(self.S_eff, 0.0, 1.0))

        # Circadian baseline at current time
        c_base = self.circadian(self.t)
        c_total = float(np.clip(self.C_dev + c_base, 0.0, 1.0))

        # Negative feedback suppresses production as cortisol rises
        prod = self.gain * self.S_eff / (1.0 + self.feedback * c_total + 1e-12)

        # Cortisol deviation dynamics
        self.C_dev += dt * (prod - self.decay * self.C_dev)

        # Guard against drift under long runs; deviation can be negative.
        self.C_dev = float(np.clip(self.C_dev, -1.0, 1.0))

        self.t += dt
        self.Cort = float(np.clip(self.C_dev + self.circadian(self.t), 0.0, 1.0))

    def step_dt(self, stress_input: float, dt: float) -> float:
        """Advance the HPA model by dt (physiology seconds) using internal fixed substepping."""
        dt = float(dt)
        if dt <= 0.0:
            return float(self.Cort)

        if not self.enabled:
            # Even when disabled, keep time advancing so circadian works if re-enabled.
            self.t += dt
            self.Cort = float(np.clip(self.C_dev + self.circadian(self.t), 0.0, 1.0))
            return float(self.Cort)

        # Internal substepping: fixed maximum step size
        n = int(np.ceil(dt / self.hpa_substep_s))
        n = max(1, n)
        sub_dt = dt / n

        for _ in range(n):
            self._substep(stress_input, sub_dt)

        return float(self.Cort)


class Neuromodulator:
    """Extracellular neuromodulator dynamics (bounded [0,1]) + receptor state toy kinetics."""

    def __init__(
        self,
        dt: float,
        duration: float,
        compartments=None,
        diffusion_matrix=None,
        noise_std: float = 0.005,
        hpa_dt: float = 0.1,
        rng: Optional[np.random.Generator] = None,
        hpa_config: Optional[Dict[str, Any]] = None,  # Set 10: structured HPA axis config
        *,
        # Set 9: projection-based release/uptake configuration (biologically structured neuromodulation)
        sources: Optional[Dict[str, str]] = None,
        release_gain: Optional[Dict[str, float]] = None,
        uptake_rates: Optional[Dict[str, float]] = None,
        receptor_densities: Optional[Dict[str, Dict[str, float]]] = None,
        # S4: tonic vs phasic kinetics
        tau_tonic_s: float = 120.0,
        tau_phasic_s: float = 5.0,
        saturation_eps: float = 1e-3,
        saturation_warn_fraction: float = 0.02,
    ):
        self.dt = float(dt)
        self.duration = float(duration)
        self.steps = int(np.ceil(duration / dt))

        self.compartments = compartments or ["default"]
        self.N = len(self.compartments)
        self.diffusion_matrix = diffusion_matrix if diffusion_matrix is not None else np.zeros((self.N, self.N), dtype=float)
        self.noise_std = float(noise_std)
        self.rng = rng if rng is not None else np.random.default_rng()

        # S4 kinetics
        self.tau_tonic_s = float(max(1e-3, tau_tonic_s))
        self.tau_phasic_s = float(max(1e-3, tau_phasic_s))
        self.saturation_eps = float(max(0.0, saturation_eps))
        self.saturation_warn_fraction = float(np.clip(float(saturation_warn_fraction), 0.0, 1.0))

        # ---------------------
        # Set 9: projection-based neuromodulation configuration
        # ---------------------
        # Default mapping of neuromodulators to source nuclei names (string keys).
        self.sources: Dict[str, str] = dict(sources or {"DA": "VTA", "NE": "LC", "5-HT": "DRN"})
        # Release gain: release_k = gain_k * source_activity[source]
        self.release_gain: Dict[str, float] = dict(release_gain or {"DA": 0.0, "NE": 0.0, "5-HT": 0.0})
        # Uptake/reuptake: dC/dt includes -uptake_rate * C (explicit)
        # Default chosen to preserve previous OU steady-state for ext_input=0.02 (0.02/0.1 = 0.2 baseline).
        self.uptake_rates: Dict[str, float] = dict(uptake_rates or {"DA": 0.1, "NE": 0.1, "5-HT": 0.1})
        # Region/compartment-specific receptor density scaling: effective_signal = conc * density
        # Keys are compartment names; receptor keys are receptor types, plus optional "*" wildcard.
        self.receptor_densities: Dict[str, Dict[str, float]] = dict(receptor_densities or {})

        # S4: tonic + phasic components. Total concentrations are derived each step.
        nm_keys = ["DA", "5-HT", "NE", "ACh", "GABA"]
        self.tonic = {k: np.full(self.N, 0.2, dtype=float) for k in nm_keys}
        self.phasic = {k: np.zeros(self.N, dtype=float) for k in nm_keys}
        self.concentrations = {k: np.full(self.N, 0.2, dtype=float) for k in nm_keys + ["Cort"]}

        # Homeostatic setpoints used for weak cross-modulation.
        # These prevent multiplicative collapse (e.g., 5-HT -> 0) while still
        # allowing coupled dynamics.
        self.setpoints = {
            "DA": 0.30,
            "5-HT": 0.45,
            "NE": 0.30,
            "ACh": 0.25,
            "GABA": 0.60,
            "Cort": 0.20,
        }


        # ---------------------
        # Set 10: HPA axis (cortisol) with circadian baseline + stress kernel + fixed internal substepping
        # ---------------------
        # Backward-compat: if hpa_config is not provided, fall back to safe defaults.
        hc = dict(hpa_config or {})
        enabled = bool(hc.get("enabled", True))
        # Internal integrator step in physiology seconds.
        # If legacy hpa_dt is smaller, respect it as an upper bound for substep size.
        hpa_substep_s = float(hc.get("hpa_substep_s", 0.5))
        try:
            hpa_substep_s = float(min(hpa_substep_s, float(hpa_dt)))
        except Exception:
            pass
        circ = dict(hc.get("circadian", {})) if isinstance(hc.get("circadian", {}), dict) else {}
        sk = dict(hc.get("stress_kernel", {})) if isinstance(hc.get("stress_kernel", {}), dict) else {}
        params = dict(hc.get("params", {})) if isinstance(hc.get("params", {}), dict) else {}
        self.hpa_axis = HPAAxis(
            enabled=enabled,
            hpa_substep_s=hpa_substep_s,
            circadian_base=float(circ.get("base", 0.2)),
            circadian_amp=float(circ.get("amp", 0.02)),
            circadian_phase_h=float(circ.get("phase_h", 8.0)),
            tau_rise_s=float(sk.get("tau_rise_s", 30.0)),
            tau_decay_s=float(sk.get("tau_decay_s", 300.0)),
            gain=float(params.get("gain", 0.08)),
            decay=float(params.get("decay", 0.0025)),
            feedback=float(params.get("feedback", 0.75)),
        )

        # Receptor states: Active (A), Bound (B), Internalized (I)
        self.receptors = {
            "DA": {
                "D1": {"A": np.ones(self.N), "B": np.zeros(self.N), "I": np.zeros(self.N)},
                "D2": {"A": np.ones(self.N), "B": np.zeros(self.N), "I": np.zeros(self.N)},
            },
            "5-HT": {
                "5HT1A": {"A": np.ones(self.N), "B": np.zeros(self.N), "I": np.zeros(self.N)},
                "5HT2A": {"A": np.ones(self.N), "B": np.zeros(self.N), "I": np.zeros(self.N)},
            },
            "NE": {
                "Alpha1": {"A": np.ones(self.N), "B": np.zeros(self.N), "I": np.zeros(self.N)},
                "Beta1": {"A": np.ones(self.N), "B": np.zeros(self.N), "I": np.zeros(self.N)},
            },
            "ACh": {
                "M1": {"A": np.ones(self.N), "B": np.zeros(self.N), "I": np.zeros(self.N)},
                "Nicotinic": {"A": np.ones(self.N), "B": np.zeros(self.N), "I": np.zeros(self.N)},
            },
        }

        self.receptor_params = {
            "DA": {
                "D1": {"k_on": 1.1, "k_off": 0.11, "k_int": 0.009, "k_rec": 0.004},
                "D2": {"k_on": 1.3, "k_off": 0.13, "k_int": 0.014, "k_rec": 0.006},
            },
            "5-HT": {
                "5HT1A": {"k_on": 0.95, "k_off": 0.095, "k_int": 0.010, "k_rec": 0.005},
                "5HT2A": {"k_on": 1.15, "k_off": 0.115, "k_int": 0.012, "k_rec": 0.007},
            },
            "NE": {
                "Alpha1": {"k_on": 1.0, "k_off": 0.1, "k_int": 0.008, "k_rec": 0.005},
                "Beta1": {"k_on": 1.1, "k_off": 0.11, "k_int": 0.009, "k_rec": 0.004},
            },
            "ACh": {
                "M1": {"k_on": 1.05, "k_off": 0.105, "k_int": 0.009, "k_rec": 0.005},
                "Nicotinic": {"k_on": 1.2, "k_off": 0.12, "k_int": 0.010, "k_rec": 0.006},
            },
        }

        self.t = 0.0
        self.history = {k: [] for k in self.concentrations.keys()}

        # S4 saturation tracking (time at bounds)
        self._sat_time_total = 0.0
        self._sat = {}
        for nm in list(self.concentrations.keys()):
            if nm == "Cort":
                continue
            self._sat[nm] = {
                "tonic_low": 0.0,
                "tonic_high": 0.0,
                "phasic_low": 0.0,
                "phasic_high": 0.0,
                "total_low": 0.0,
                "total_high": 0.0,
            }

    def get_receptor_activation(self, nm: str, rec_type: str):
        states = self.receptors.get(nm, {}).get(rec_type, None)
        if states is None:
            return np.zeros(self.N, dtype=float)
        total = states["A"] + states["B"] + states["I"] + 1e-12
        return states["B"] / total

    def get_dopamine_receptors(self):
        return self.get_receptor_activation("DA", "D1"), self.get_receptor_activation("DA", "D2")

    def get_serotonin_receptors(self):
        return self.get_receptor_activation("5-HT", "5HT1A"), self.get_receptor_activation("5-HT", "5HT2A")

    def _diffusion_term(self, state):
        # Graph diffusion / mixing
        return self.diffusion_matrix @ state - np.sum(self.diffusion_matrix, axis=1) * state

    def _step_concentration_dt(
        self,
        state: np.ndarray,
        input_term: np.ndarray,
        uptake_rate: float,
        dt: float,
    ) -> np.ndarray:
        """Stable concentration update for arbitrary dt (Set 9 release/uptake form).

        Dynamics (per compartment):
            dC/dt = input_term - uptake_rate * C + diffusion + noise

        - input_term includes projection-based release + external inputs (and can be 0).
        - uptake_rate is explicit and configurable.
        - diffusion is preserved via the diffusion_matrix.

        For the common single-compartment case (N==1, no diffusion), we use a
        closed-form solution of the linear ODE for numerical stability under
        large dt (e.g., physiology_time_scale).
        """
        dt = float(dt)
        if dt <= 0.0:
            return state

        uptake_rate = float(max(0.0, uptake_rate))

        # Cap the noise integration window: for large dt we treat noise as a
        # stationary perturbation, not a random walk over hours.
        dt_noise = float(min(dt, 1.0))

        if self.N == 1 and np.allclose(self.diffusion_matrix, 0.0):
            x = float(state[0])
            u = float(input_term[0])
            if uptake_rate <= 1e-12:
                x_det = x + u * dt
            else:
                a = float(np.exp(-uptake_rate * dt))
                x_det = a * x + (1.0 - a) * (u / uptake_rate)
            noise = float(self.noise_std) * float(self.rng.normal(0.0, 1.0)) * float(np.sqrt(dt_noise))
            return np.asarray([x_det + noise], dtype=float)

        diff = self._diffusion_term(state)
        drift = input_term - uptake_rate * state + diff
        noise = self.noise_std * self.rng.normal(0.0, 1.0, size=state.shape) * np.sqrt(dt_noise)
        return state + drift * dt + noise

    # ---------------------
    # S4: tonic/phasic kinetics
    # ---------------------
    def _step_component_dt(
        self,
        state: np.ndarray,
        target: np.ndarray,
        tau_s: float,
        dt: float,
    ) -> np.ndarray:
        """Stable low-pass approach to target with diffusion+noise.

        Dynamics:
            dX/dt = (target - X)/tau + diffusion + noise
        """
        dt = float(dt)
        tau_s = float(max(1e-6, tau_s))
        if dt <= 0.0:
            return state

        # Cap noise integration window for extreme dt.
        dt_noise = float(min(dt, 1.0))

        if self.N == 1 and np.allclose(self.diffusion_matrix, 0.0):
            x = float(state[0])
            u = float(target[0])
            a = float(np.exp(-dt / tau_s))
            x_det = a * x + (1.0 - a) * u
            noise = float(self.noise_std) * float(self.rng.normal(0.0, 1.0)) * float(np.sqrt(dt_noise))
            return np.asarray([x_det + noise], dtype=float)

        diff = self._diffusion_term(state)
        drift = (target - state) / tau_s + diff
        noise = self.noise_std * self.rng.normal(0.0, 1.0, size=state.shape) * np.sqrt(dt_noise)
        return state + drift * dt + noise

    def _update_saturation(self, dt: float) -> None:
        dt = float(dt)
        if dt <= 0.0:
            return
        self._sat_time_total += dt
        eps = float(self.saturation_eps)
        if eps <= 0.0:
            return
        for nm in list(self.tonic.keys()):
            tmean = float(np.mean(self.tonic[nm]))
            pmean = float(np.mean(self.phasic[nm]))
            total = float(np.mean(self.concentrations.get(nm, self.tonic[nm] + self.phasic[nm])))

            if tmean <= eps:
                self._sat[nm]["tonic_low"] += dt
            if tmean >= 1.0 - eps:
                self._sat[nm]["tonic_high"] += dt
            if pmean <= eps:
                self._sat[nm]["phasic_low"] += dt
            if pmean >= 1.0 - eps:
                self._sat[nm]["phasic_high"] += dt
            if total <= eps:
                self._sat[nm]["total_low"] += dt
            if total >= 1.0 - eps:
                self._sat[nm]["total_high"] += dt

    def get_saturation_report(self) -> Dict[str, Any]:
        """Return a JSON-serializable saturation report."""
        total = float(max(1e-12, self._sat_time_total))
        per = {}
        warnings = []
        thr = float(self.saturation_warn_fraction)
        for nm, d in (self._sat or {}).items():
            frac = {k: float(v) / total for k, v in d.items()}
            per[str(nm)] = frac
            # Flag only meaningful saturation: total pinned high/low.
            if frac.get("total_low", 0.0) >= thr:
                warnings.append(f"{nm} total pinned near 0 for {frac['total_low']:.3f} of time")
            if frac.get("total_high", 0.0) >= thr:
                warnings.append(f"{nm} total pinned near 1 for {frac['total_high']:.3f} of time")
        return {
            "schema_version": "1.0",
            "eps": float(self.saturation_eps),
            "warn_fraction": float(self.saturation_warn_fraction),
            "total_time_s": float(self._sat_time_total),
            "per_neuromod": per,
            "warnings": warnings,
        }

    def co_modulation_dt(self, dt: float) -> None:
        """Weak DA/5-HT/NE coupling via setpoint drift (homeostatic).

        This avoids multiplicative collapse and keeps severity/treatment effects
        interpretable. All concentrations remain clipped to [0,1].
        """
        # S4: homeostatic coupling applies to tonic components.
        DA = self.tonic.get("DA", self.concentrations["DA"])
        HT = self.tonic.get("5-HT", self.concentrations["5-HT"])
        NE = self.tonic.get("NE", self.concentrations["NE"])

        # Cap dt to avoid huge jumps under extreme time compression.
        dt_eff = float(min(float(dt), 5.0))

        da0 = float(self.setpoints.get("DA", 0.30))
        ht0 = float(self.setpoints.get("5-HT", 0.45))
        ne0 = float(self.setpoints.get("NE", 0.30))

        # Mild coupling constants (small by design).
        k_da = 0.25
        k_ht = 0.20
        k_ne = 0.15
        c_da_ht = 0.12
        c_ht_da = 0.12

        # Target setpoints with weak cross-coupling.
        ht_set = np.clip(ht0 + c_ht_da * (da0 - DA), 0.0, 1.0)
        da_set = np.clip(da0 + c_da_ht * (ht0 - HT), 0.0, 1.0)

        # Exponential approach to setpoint for dt robustness.
        self.tonic["5-HT"] = np.clip(HT + (ht_set - HT) * (1.0 - np.exp(-k_ht * dt_eff)), 0.0, 1.0)
        self.tonic["DA"] = np.clip(DA + (da_set - DA) * (1.0 - np.exp(-k_da * dt_eff)), 0.0, 1.0)

        # NE drifts toward a mild DA-dependent setpoint (arousal coupling).
        ne_set = np.clip(ne0 + 0.10 * (self.tonic["DA"] - da0), 0.0, 1.0)
        self.tonic["NE"] = np.clip(NE + (ne_set - NE) * (1.0 - np.exp(-k_ne * dt_eff)), 0.0, 1.0)

    def co_modulation(self):
        return self.co_modulation_dt(self.dt)

    def _update_receptors_euler(self, dt: float) -> None:
        dt = float(dt)
        if dt <= 0.0:
            return
        for nm, recs in self.receptors.items():
            conc = self.concentrations.get(nm, np.zeros(self.N, dtype=float))
            for rec_type, states in recs.items():
                p = self.receptor_params.get(nm, {}).get(rec_type, None)
                if p is None:
                    continue
                B = states["B"]
                I_state = states["I"]

                # Conserve total receptor pool: A + B + I = 1.
                A = np.clip(1.0 - B - I_state, 0.0, 1.0)
                kon = float(p["k_on"])
                koff = float(p["k_off"])
                kint = float(p["k_int"])
                krec = float(p["k_rec"])

                # B: binding/unbinding and internalization
                dB = dt * (kon * conc * A - koff * B - kint * B)
                # I: internalization and recycling
                dI = dt * (kint * B - krec * I_state)

                Bn = np.clip(B + dB, 0.0, 1.0)
                In = np.clip(I_state + dI, 0.0, 1.0)
                An = np.clip(1.0 - Bn - In, 0.0, 1.0)

                states["B"] = Bn
                states["I"] = In
                states["A"] = An

    def update_receptors_dt(self, dt: float) -> None:
        """Update receptor states for arbitrary dt.

        For very large dt we use a quasi-steady approximation (instantaneous
        binding equilibrium) to avoid unstable Euler updates.
        """
        dt = float(dt)
        if dt <= 0.0:
            return

        if dt <= 1.0:
            self._update_receptors_euler(dt)
            return

        # Quasi-steady: B fraction determined by on/off rates.
        for nm, recs in self.receptors.items():
            conc = self.concentrations.get(nm, np.zeros(self.N, dtype=float))
            for rec_type, states in recs.items():
                p = self.receptor_params.get(nm, {}).get(rec_type, None)
                if p is None:
                    continue
                kon = float(p.get("k_on", 1.0))
                koff = float(p.get("k_off", 0.1))
                denom = (kon * conc + koff + 1e-12)
                B = np.clip((kon * conc) / denom, 0.0, 1.0)
                states["B"] = B
                states["A"] = np.clip(1.0 - B, 0.0, 1.0)
                states["I"] = np.zeros_like(B)

    def update_receptors(self):
        return self.update_receptors_dt(self.dt)

    def step_dt(self, external_inputs: dict, stress_input: float, dt: float, source_activity: Optional[Dict[str, float]] = None) -> None:
        """Advance neuromodulator state by an arbitrary dt (physiology seconds).

        This is used to support physiology_time_scale without requiring millions
        of tiny steps.
        """
        dt = float(dt)
        if dt <= 0.0:
            return

        # ---------------------
        # ---------------------
        # Set 10: HPA axis (cortisol) stepped with internal substepping (dt-invariant)
        # ---------------------
        cort = self.hpa_axis.step_dt(stress_input=stress_input, dt=dt)
        self.concentrations["Cort"] = np.full(self.N, float(cort), dtype=float)


        # ---------------------
        # S4: tonic + phasic components (excluding Cort)
        # ---------------------
        # Backwards compatibility: if external code directly set concentrations[nm],
        # reconcile tonic/phasic so totals match.
        for nm in list(self.tonic.keys()):
            conc = self.concentrations.get(nm, None)
            if conc is None:
                continue
            tot = self.tonic[nm] + self.phasic[nm]
            if not np.allclose(conc, tot, atol=1e-6, rtol=0.0):
                self.tonic[nm] = np.clip(np.asarray(conc, dtype=float), 0.0, 1.0)
                self.phasic[nm] = np.zeros_like(self.tonic[nm])

        # Projection-based release is treated as *phasic* drive. External inputs are *tonic*.
        src = dict(source_activity or {})

        for nm in list(self.tonic.keys()):
            ext = external_inputs.get(nm, np.zeros(self.N, dtype=float))

            release = np.zeros(self.N, dtype=float)
            if nm in {"DA", "NE", "5-HT"}:
                src_name = str(self.sources.get(nm, ""))
                act = float(src.get(src_name, 0.0))
                gain = float(self.release_gain.get(nm, 0.0))
                release[:] = gain * act

            # Update tonic slowly toward ext; update phasic quickly toward release.
            uptake = float(self.uptake_rates.get(nm, 0.0)) if nm in {"DA", "NE", "5-HT"} else 0.0
            # Combine explicit uptake (1/s) with the low-pass time constant.
            tau_t_eff = float(1.0 / (1.0 / float(self.tau_tonic_s) + max(0.0, uptake)))
            tau_p_eff = float(1.0 / (1.0 / float(self.tau_phasic_s) + max(0.0, uptake)))

            self.tonic[nm] = np.clip(self._step_component_dt(self.tonic[nm], np.asarray(ext, dtype=float), tau_t_eff, dt), 0.0, 1.0)
            self.phasic[nm] = np.clip(self._step_component_dt(self.phasic[nm], np.asarray(release, dtype=float), tau_p_eff, dt), 0.0, 1.0)

        # Recompute totals before coupling.
        for nm in list(self.tonic.keys()):
            self.concentrations[nm] = np.clip(self.tonic[nm] + self.phasic[nm], 0.0, 1.0)

        # Coupling affects *tonic* setpoints (homeostatic). Phasic remains transient.
        self.co_modulation_dt(dt)

        # Recompute totals after coupling.
        for nm in list(self.tonic.keys()):
            self.concentrations[nm] = np.clip(self.tonic[nm] + self.phasic[nm], 0.0, 1.0)

        self.update_receptors_dt(dt)

        # Saturation tracking
        self._update_saturation(dt)

        # Advance internal time in physiology seconds
        self.t += dt
        for k, v in self.concentrations.items():
            self.history[k].append((self.t, float(np.mean(v))))

    def step(self, external_inputs: dict, stress_input: float, source_activity: Optional[Dict[str, float]] = None):
        return self.step_dt(external_inputs, stress_input, self.dt, source_activity=source_activity)

    def get_state(self):
        return {k: v.copy() for k, v in self.concentrations.items()}

    def get_tonic_state(self) -> Dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.tonic.items()}

    def get_phasic_state(self) -> Dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.phasic.items()}


    def get_effective_signal(self, nm: str, receptor: str = "*") -> np.ndarray:
        """Return compartment-wise effective signal with receptor density scaling (Set 9).

        effective_signal[comp] = concentration[nm][comp] * receptor_density[compartment][receptor]

        If a compartment has no explicit density for the receptor, fall back to:
        - receptor_densities[compartment].get("*", 1.0)
        - else 1.0
        """
        nm = str(nm)
        rec = str(receptor)
        conc = self.concentrations.get(nm, np.zeros(self.N, dtype=float))
        out = np.asarray(conc, dtype=float).copy()
        for i, comp in enumerate(self.compartments):
            dmap = self.receptor_densities.get(str(comp), {})
            scale = float(dmap.get(rec, dmap.get("*", 1.0)))
            out[i] *= max(0.0, scale)
        return out

    def get_gate_signals(self) -> dict:
        """Return scalar neuromodulator signals suitable for plasticity gating.

        Returns a dict with stable keys:
        - "DA", "NE", "5HT", "Cort"

        Signals are the mean concentration across compartments (bounded [0, 1]).
        """
        def _mean(key: str) -> float:
            arr = self.concentrations.get(key)
            if arr is None:
                return 0.0
            return float(np.clip(np.mean(arr), 0.0, 1.0))

        # Internal concentration keys include "5-HT"
        return {
            "DA": _mean("DA"),
            "NE": _mean("NE"),
            "5HT": _mean("5-HT"),
            "Cort": _mean("Cort"),
        }