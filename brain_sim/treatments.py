"""Treatment models (Set 12).

What these treatments do
------------------------
They modulate *model parameters*, not "symptoms" directly.

- Pharmacology uses dose scheduling + PK/PD target engagement and returns structured
  modifiers which are then applied to the simulator.
- Therapy uses the existing three-factor plasticity infrastructure (Set 8) by
  enabling learning on specified pathways during scheduled sessions.

Time scales
-----------
Time constants are specified in clinical units (hours/days) but applied using
Simulation.physiology_time_scale to map simulation seconds to "physiology seconds".

- physiology_time_scale = 1.0    -> 1 sim second = 1 real second (biophysical)
- physiology_time_scale = 3600.0 -> 1 sim second = 1 hour (interactive demo)

Non-clinical caveat
-------------------
These are simulation mechanistic proxies, not clinical dosing recommendations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .run_warnings import record_warning

from .dosing import DoseEvent, DoseSchedule
from .logger import logger

# ---------------------------------------------------------------------------
# Backwards-compatible severity hooks
# ---------------------------------------------------------------------------
#
# Older GUI/CLI code (and some third-party notebooks) imported
# `apply_severity_to_sim` from `brain_sim.treatments`. The canonical
# implementation lives in `brain_sim.diagnostics`.
#
# We re-export a thin adapter here to:
# 1) Preserve the legacy import path.
# 2) Accept the GUI's simple "profile" string values, converting them into
#    a `PatientProfile` dataclass with reasonable defaults.
#
# IMPORTANT: This is a *scenario shaping* helper (non-clinical); it does not
# change the core simulator API.

from .diagnostics import PatientProfile as _PatientProfile
from .diagnostics import apply_severity_to_sim as _apply_severity_to_sim


def apply_severity_to_sim(sim, severity: float, profile=None) -> None:
    """Apply scenario severity to the simulator (legacy import path).

    Parameters
    ----------
    sim:
        Live simulation instance.
    severity:
        Scalar in [0, 1].
    profile:
        Either a :class:`~brain_sim.diagnostics.PatientProfile`, a dict of
        PatientProfile fields, or a simple string preset used by the GUI.

    Notes
    -----
    The GUI panel historically passed a string like "default".
    This adapter maps a few simple presets and otherwise falls back to
    `PatientProfile()` defaults.
    """

    pp: _PatientProfile
    if isinstance(profile, _PatientProfile):
        pp = profile
    elif isinstance(profile, dict):
        # Best-effort: accept partial dicts.
        fields = getattr(_PatientProfile, "__dataclass_fields__", {})
        pp = _PatientProfile(**{k: profile[k] for k in profile.keys() if k in fields})  # type: ignore[arg-type]
    elif isinstance(profile, str):
        name = profile.strip().lower()
        presets = {
            "default": _PatientProfile(),
            "resilient": _PatientProfile(baseline_anxiety=0.2, cortisol_sensitivity=0.9, sleep_deficit=0.0, prior_trauma=0.0),
            "sensitive": _PatientProfile(baseline_anxiety=0.45, cortisol_sensitivity=1.3, sleep_deficit=0.1, prior_trauma=0.1),
            "sleep_deprived": _PatientProfile(baseline_anxiety=0.35, cortisol_sensitivity=1.1, sleep_deficit=0.6, prior_trauma=0.0),
        }
        pp = presets.get(name, _PatientProfile())
    else:
        pp = _PatientProfile()

    _apply_severity_to_sim(sim, severity, pp)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


@dataclass
class PKCompartmentParams:
    """Minimal PK parameters for 1st-order absorption/elimination."""

    ka: float = 1.0 / 3600.0  # 1/s (absorption)
    ke: float = 1.0 / (24.0 * 3600.0)  # 1/s (elimination)
    V: float = 1.0  # volume (arbitrary)


@dataclass
class TargetEngagementParams:
    """Simple Emax target engagement model."""

    emax: float = 1.0
    ec50: float = 1.0


class Treatment:
    """Base class for treatments.

    A treatment may have both pharmacology and therapy components.
    Pharmacology exposes a structured set of modifiers derived from PK/PD.
    Therapy exposes session markers and plasticity gating boosts.
    """

    name: str = "base"

    def __init__(
        self,
        dose_schedule: Optional[DoseSchedule] = None,
        pk: Optional[PKCompartmentParams] = None,
        engagement: Optional[TargetEngagementParams] = None,
        legacy_continuous_infusion: float = 0.0,
    ):
        # If schedule is None and legacy_continuous_infusion > 0, we keep a stable
        # backward-compatible behavior for older GUI flows, but Set 12 config-driven
        # runs should use event schedules.
        self.dose_schedule = dose_schedule or DoseSchedule([])
        self.legacy_continuous_infusion = float(max(legacy_continuous_infusion, 0.0))

        self.pk = pk or PKCompartmentParams()
        self.engagement = engagement or TargetEngagementParams()

        self.t_phys_s: float = 0.0

        # PK state
        self.A_gut: float = 0.0
        self.A_central: float = 0.0
        self.C: float = 0.0
        self.E: float = 0.0
        # Logging: most recent scheduled dose delivered (not including legacy infusion)
        self.last_dose_amount: float = 0.0

        self._baseline: Optional[Dict[str, Any]] = None

    def initialize(self, sim) -> None:
        # Snapshot current sim state as baseline (severity mapping should run first).
        self._baseline = {
            "neuromod_external_inputs": {k: v.copy() for k, v in getattr(sim, "neuromod_external_inputs", {}).items()},
            "stress_gain": float(getattr(sim, "stress_gain", 1.0)),
            "stress_bias": float(getattr(sim, "stress_bias", 0.0)),
            "block_gains": [float(getattr(b, "gain", 1.0)) for b in getattr(sim, "synapse_blocks", [])],
            "pop_I_bias": {k: float(ref.pop.I_bias) for k, ref in getattr(sim, "nodes", {}).items()
                           if hasattr(ref, "pop") and hasattr(ref.pop, "I_bias")},
            "pop_noise_rate": {k: float(ref.pop.noise_rate) for k, ref in getattr(sim, "nodes", {}).items()
                               if hasattr(ref, "pop") and hasattr(ref.pop, "noise_rate")},
            "pop_tau_gaba": {k: float(ref.pop.tau_gaba) for k, ref in getattr(sim, "nodes", {}).items()
                             if hasattr(ref, "pop") and hasattr(ref.pop, "tau_gaba")},

            # Set 12 targets: neuromod uptake rates
            "neuromod_uptake_rates": dict(getattr(getattr(sim, "neuromodulators", None), "uptake_rates", {}) or {}),
            # Plasticity scales can be modified during therapy sessions
            "block_plasticity_scales": [float(getattr(b, "plasticity_scale", 1.0)) for b in getattr(sim, "synapse_blocks", [])],
        }
        self.t_phys_s = 0.0
        self.A_gut = 0.0
        self.A_central = 0.0
        self.C = 0.0
        self.E = 0.0
        self.dose_schedule.reset()

    def _dt_phys(self, sim, dt: float) -> float:
        return float(dt) * float(getattr(sim, "physiology_time_scale", 1.0))

    def _update_pk(self, dt_phys: float, dose_now: float) -> None:
        """Update PK state using a stable substepped Euler integrator.

        Minimum ODEs (Set 12):
            dA_gut/dt     = -ka * A_gut + dose_events
            dA_central/dt =  ka * A_gut - ke * A_central
            C = A_central / V

        We substep to avoid dt sensitivity when physiology time is compressed.
        """

        ka = float(max(0.0, self.pk.ka))
        ke = float(max(0.0, self.pk.ke))
        V = float(max(1e-9, self.pk.V))

        # Add the scheduled dose at the beginning of the outer step.
        self.A_gut = float(max(0.0, self.A_gut + float(dose_now)))

        # Substep for stability (<=60s per substep in physiology time)
        max_sub = 60.0
        n = int(max(1, np.ceil(float(dt_phys) / max_sub)))
        sub_dt = float(dt_phys) / float(n)

        for _ in range(n):
            dA_gut = -ka * self.A_gut
            dA_c = ka * self.A_gut - ke * self.A_central
            self.A_gut = float(max(0.0, self.A_gut + sub_dt * dA_gut))
            self.A_central = float(max(0.0, self.A_central + sub_dt * dA_c))

        self.C = float(max(0.0, self.A_central / V))

        # Target engagement Emax model
        ec50 = float(max(1e-9, self.engagement.ec50))
        emax = float(max(0.0, self.engagement.emax))
        self.E = float(np.clip(emax * (self.C / (ec50 + self.C)), 0.0, emax))

    def _restore_baseline(self, sim) -> None:
        if not self._baseline:
            return

        ext = getattr(sim, "neuromod_external_inputs", None)
        if isinstance(ext, dict):
            for k, v0 in self._baseline["neuromod_external_inputs"].items():
                if k in ext:
                    ext[k][:] = v0

        sim.stress_gain = float(self._baseline["stress_gain"])
        sim.stress_bias = float(self._baseline["stress_bias"])

        blocks = getattr(sim, "synapse_blocks", [])
        for i, b in enumerate(blocks):
            if i < len(self._baseline["block_gains"]):
                b.gain = float(self._baseline["block_gains"][i])

        for k, v in self._baseline["pop_I_bias"].items():
            ref = getattr(sim, "nodes", {}).get(k)
            if ref is not None:
                ref.pop.I_bias = float(v)
        for k, v in self._baseline["pop_noise_rate"].items():
            ref = getattr(sim, "nodes", {}).get(k)
            if ref is not None:
                ref.pop.noise_rate = float(v)
        for k, v in self._baseline["pop_tau_gaba"].items():
            ref = getattr(sim, "nodes", {}).get(k)
            if ref is not None:
                ref.pop.tau_gaba = float(v)

        nm = getattr(sim, "neuromodulators", None)
        if nm is not None and hasattr(nm, "uptake_rates"):
            nm.uptake_rates = dict(self._baseline.get("neuromod_uptake_rates", {}))

        blocks = getattr(sim, "synapse_blocks", [])
        for i, b in enumerate(blocks):
            if i < len(self._baseline.get("block_plasticity_scales", [])):
                b.plasticity_scale = float(self._baseline["block_plasticity_scales"][i])

    def get_target_modifiers(self) -> Dict[str, Any]:
        """Return structured modifiers derived from PK/PD.

        Returned modifiers are applied by the TreatmentManager.
        """

        return {}

    def get_therapy_controls(self, t_phys_s: float) -> Dict[str, Any]:
        """Return therapy session controls.

        Keys (if present):
            therapy_active: bool
            neuromod_gate_boost: float
            pathways: List[str]
        """

        return {"therapy_active": False}

    def step(self, sim, dt: float, t: float) -> None:
        if self._baseline is None:
            self.initialize(sim)

        dt_phys = self._dt_phys(sim, dt)
        self.t_phys_s += float(dt_phys)

        # Dose delivery in physiology time
        dose_now = 0.0
        scheduled = float(self.dose_schedule.get_dose_at_time(self.t_phys_s))
        self.last_dose_amount = float(max(0.0, scheduled))
        if self.legacy_continuous_infusion > 0.0:
            dose_now += float(self.legacy_continuous_infusion) * float(dt_phys)
        dose_now += scheduled

        self._update_pk(dt_phys, dose_now)

        # Restore baseline then apply structured modifiers
        self._restore_baseline(sim)

        mods = self.get_target_modifiers()
        self._apply_modifiers(sim, mods)

    def _apply_modifiers(self, sim, mods: Dict[str, Any]) -> None:
        """Apply structured modifiers to the simulator."""

        # Additive tonic neuromodulator drives (Set 8/legacy external inputs)
        neu = getattr(sim, "neuromod_external_inputs", None)
        add_ext = mods.get("neuromod_external_add")
        if isinstance(neu, dict) and isinstance(add_ext, dict):
            for k, dv in add_ext.items():
                if k in neu:
                    try:
                        neu[k] += float(dv)
                    except Exception as e:
                        record_warning(getattr(sim, '_run_warning_recorder', None), 'treatment', f'Failed to apply neuromod_external_add for {k}.', e)

        # Additive population bias nudges
        bias_add = mods.get("pop_I_bias_add")
        if isinstance(bias_add, dict):
            for k, dv in bias_add.items():
                ref = getattr(sim, "nodes", {}).get(k)
                if ref is not None and hasattr(ref, "pop") and hasattr(ref.pop, "I_bias"):
                    ref.pop.I_bias = float(ref.pop.I_bias) + float(dv)

        nm = getattr(sim, "neuromodulators", None)
        if nm is not None and hasattr(nm, "uptake_rates"):
            mults = mods.get("neuromod_uptake_multipliers")
            if isinstance(mults, dict):
                for k, m in mults.items():
                    if k in nm.uptake_rates:
                        nm.uptake_rates[k] = float(max(0.0, nm.uptake_rates[k] * float(m)))

        # Multiply inhibitory synapse effective gain (for benzodiazepine-like effects)
        inh_gain_mult = mods.get("inhibitory_gain_multiplier")
        if inh_gain_mult is not None:
            for b in getattr(sim, "synapse_blocks", []) or []:
                try:
                    if getattr(getattr(b, "matrix", None), "is_inhibitory", False):
                        b.gain = float(b.gain) * float(inh_gain_mult)
                except Exception as e:
                    record_warning(getattr(self.sim, '_run_warning_recorder', None), 'treatment', f'Invalid therapy session entry: {s}', e)
                    continue

        # Benzodiazepine-like kinetics proxy (GABA_A)
        gaba_tau_mult = mods.get("gaba_tau_multiplier")
        if gaba_tau_mult is not None:
            for _, ref in getattr(sim, "nodes", {}).items():
                ref.pop.tau_gaba = float(np.clip(ref.pop.tau_gaba * float(gaba_tau_mult), 5e-3, 30e-3))


@dataclass
class TherapySession:
    time_phys_s: float
    duration_phys_s: float


class TherapyController:
    """Event-based therapy sessions that drive plasticity rather than direct gains."""

    def __init__(self, sessions: Optional[List[TherapySession]] = None, pathways: Optional[List[str]] = None, neuromod_gate_boost: float = 0.0):
        self.sessions = list(sessions or [])
        self.sessions.sort(key=lambda s: float(s.time_phys_s))
        self.pathways = list(pathways or [])
        self.neuromod_gate_boost = float(neuromod_gate_boost)

    def is_active(self, t_phys_s: float) -> bool:
        t = float(t_phys_s)
        for s in self.sessions:
            if t >= float(s.time_phys_s) and t < float(s.time_phys_s) + float(s.duration_phys_s):
                return True
        return False

    def controls(self, t_phys_s: float) -> Dict[str, Any]:
        active = self.is_active(t_phys_s)
        return {
            "therapy_active": bool(active),
            "neuromod_gate_boost": float(self.neuromod_gate_boost) if active else 0.0,
            "pathways": list(self.pathways) if active else [],
        }


# -----------------
# Specific treatments
# -----------------

class SSRI(Treatment):
    name = "SSRI"

    def __init__(self, dose_schedule: Optional[DoseSchedule], pk: PKCompartmentParams, engagement: TargetEngagementParams):
        super().__init__(dose_schedule=dose_schedule, pk=pk, engagement=engagement)

    def get_target_modifiers(self) -> Dict[str, Any]:
        # SSRI decreases 5-HT uptake (reuptake inhibition) based on engagement.
        # In addition, for backwards-compatible tests/GUI flows, we also provide a
        # modest tonic 5-HT drive increase and reduce amygdala excitability bias.
        inh = float(np.clip(self.E, 0.0, 1.0))
        return {
            "neuromod_uptake_multipliers": {"5-HT": float(np.clip(1.0 - 0.6 * inh, 0.2, 1.0))},
            # Additive tonic drive proxy (applied to sim.neuromod_external_inputs)
            "neuromod_external_add": {"5-HT": float(0.01 * inh)},
            # Reduce amygdala excitability (applied to node pop.I_bias)
            "pop_I_bias_add": {"BLA_E": float(-0.25 * inh)},
        }


class SNRI(Treatment):
    name = "SNRI"

    def __init__(self, dose_schedule: Optional[DoseSchedule], pk: PKCompartmentParams, engagement: TargetEngagementParams):
        super().__init__(dose_schedule=dose_schedule, pk=pk, engagement=engagement)

    def get_target_modifiers(self) -> Dict[str, Any]:
        inh = float(np.clip(self.E, 0.0, 1.0))
        return {
            "neuromod_uptake_multipliers": {
                "5-HT": float(np.clip(1.0 - 0.45 * inh, 0.3, 1.0)),
                "NE": float(np.clip(1.0 - 0.35 * inh, 0.3, 1.0)),
            }
        }


class Benzodiazepine(Treatment):
    name = "Benzodiazepine"

    def __init__(self, dose_schedule: Optional[DoseSchedule], pk: PKCompartmentParams, engagement: TargetEngagementParams):
        super().__init__(dose_schedule=dose_schedule, pk=pk, engagement=engagement)

    def get_target_modifiers(self) -> Dict[str, Any]:
        # Proxy for increased GABA_A efficacy.
        # We both slow inhibitory decay (tau_gaba) and increase effective inhibitory gain.
        eff = float(np.clip(self.E, 0.0, 1.0))
        return {
            "gaba_tau_multiplier": float(np.clip(1.0 + 0.35 * eff, 1.0, 1.6)),
            "inhibitory_gain_multiplier": float(np.clip(1.0 + 0.40 * eff, 1.0, 2.0)),
        }


class CBT(Treatment):
    name = "CBT"
    # Therapy is implemented through plasticity sessions rather than direct gain nudges.
    def __init__(self, therapy: TherapyController):
        super().__init__(dose_schedule=DoseSchedule([]), pk=PKCompartmentParams(ka=0.0, ke=0.0, V=1.0), engagement=TargetEngagementParams(emax=0.0, ec50=1.0))
        self.therapy = therapy

    def get_therapy_controls(self, t_phys_s: float) -> Dict[str, Any]:
        return self.therapy.controls(t_phys_s)


class Exposure(Treatment):
    name = "Exposure"
    # Exposure sessions: plasticity-driven learning on targeted pathways.
    def __init__(self, therapy: TherapyController):
        super().__init__(dose_schedule=DoseSchedule([]), pk=PKCompartmentParams(ka=0.0, ke=0.0, V=1.0), engagement=TargetEngagementParams(emax=0.0, ec50=1.0))
        self.therapy = therapy

    def get_therapy_controls(self, t_phys_s: float) -> Dict[str, Any]:
        return self.therapy.controls(t_phys_s)


# ------------------
# Legacy parameter-nudge treatments (backwards compatibility)
# ------------------


class _LegacyNudgeTreatment(Treatment):
    """A compatibility shim for older treatments that directly nudge sim params.

    These do not implement dose scheduling / PK/PD. They are kept so existing
    imports and the interactive GUI continue to work.
    """

    def _effect_level(self) -> float:
        # The GUI historically used `dose` as a 0..1 scalar.
        return float(np.clip(self.legacy_continuous_infusion, 0.0, 1.0))

    def apply_nudges(self, sim, effect: float) -> None:  # pragma: no cover
        pass

    def step(self, sim, dt: float, t: float) -> None:
        super().step(sim, dt, t)
        self.apply_nudges(sim, self._effect_level())


class Mindfulness(_LegacyNudgeTreatment):
    name = "Mindfulness"

    def apply_nudges(self, sim, effect: float) -> None:
        # Reduce stress gain, increase 5-HT drive, reduce NE drive.
        if hasattr(sim, "stress_gain"):
            sim.stress_gain = float(sim.stress_gain) * float(1.0 - 0.2 * effect)
        neu = getattr(sim, "neuromod_external_inputs", None)
        if isinstance(neu, dict):
            if "5-HT" in neu:
                neu["5-HT"] += 0.02 * effect
            if "NE" in neu:
                neu["NE"] -= 0.01 * effect


class SleepTherapy(_LegacyNudgeTreatment):
    name = "SleepTherapy"

    def apply_nudges(self, sim, effect: float) -> None:
        # Reduce OU noise amplitude and cortisol baseline a bit.
        bg = getattr(sim, "bg_ou", None)
        if bg is not None and hasattr(bg, "sigma"):
            bg.sigma = float(bg.sigma) * float(1.0 - 0.15 * effect)
        neu = getattr(sim, "neuromod_external_inputs", None)
        if isinstance(neu, dict) and "Cort" in neu:
            neu["Cort"] -= 0.005 * effect


class rTMS(_LegacyNudgeTreatment):
    name = "rTMS"

    def apply_nudges(self, sim, effect: float) -> None:
        # Increase PFC bias and slightly reduce AMY bias if those nodes exist.
        nodes = getattr(sim, "nodes", {})
        for key in ("DLPFC_E", "mPFC_E", "vmPFC_E"):
            if key in nodes and hasattr(nodes[key], "pop") and hasattr(nodes[key].pop, "I_bias"):
                nodes[key].pop.I_bias += 0.5 * effect
        for key in ("LA_E", "BLA_E"):
            if key in nodes and hasattr(nodes[key], "pop") and hasattr(nodes[key].pop, "I_bias"):
                nodes[key].pop.I_bias -= 0.2 * effect


# -----------------
# Manager + GUI helper
# -----------------

class TreatmentManager:
    """Holds active treatment and steps it."""

    def __init__(self, sim, treatment_name: Optional[str] = None, dose: float = 1.0, schedule: Optional[List[Dict[str, float]]] = None,
                 pk: Optional[Dict[str, float]] = None, engagement: Optional[Dict[str, float]] = None, therapy: Optional[Dict[str, Any]] = None,
                 log_every_steps: int = 200):
        self.sim = sim
        self.treatment: Optional[Treatment] = None
        self.trace: List[Dict[str, Any]] = []
        self.log_every_steps = int(max(1, log_every_steps))
        self._step_idx = 0
        self.last_therapy_controls: Dict[str, Any] = {"therapy_active": False, "neuromod_gate_boost": 0.0, "pathways": []}
        if treatment_name:
            self.set_treatment(treatment_name, dose=dose, schedule=schedule, pk=pk, engagement=engagement, therapy=therapy)

    def set_treatment(self, treatment_name: str, dose: float = 1.0, schedule: Optional[List[Dict[str, float]]] = None,
                      pk: Optional[Dict[str, float]] = None, engagement: Optional[Dict[str, float]] = None, therapy: Optional[Dict[str, Any]] = None):
        name = str(treatment_name).strip().lower()

        # Dose schedule (physiology hours in config -> phys seconds)
        events: List[DoseEvent] = []
        for ev in (schedule or []):
            try:
                time_h = float(ev.get("time_h", 0.0))
                dose_amt = float(ev.get("dose", ev.get("dose_amount", 0.0)))
                events.append(DoseEvent(time_phys_s=time_h * 3600.0, dose_amount=dose_amt, route=ev.get("route")))
            except Exception as e:
                record_warning(getattr(self.sim, '_run_warning_recorder', None), 'treatment', f'Invalid dose schedule entry: {ev}', e)
                continue
        dose_schedule = DoseSchedule(events)

        pk_params = PKCompartmentParams(
            ka=float(pk.get("ka", PKCompartmentParams().ka)) if pk else PKCompartmentParams().ka,
            ke=float(pk.get("ke", PKCompartmentParams().ke)) if pk else PKCompartmentParams().ke,
            V=float(pk.get("V", PKCompartmentParams().V)) if pk else PKCompartmentParams().V,
        )
        eng_params = TargetEngagementParams(
            emax=float((engagement or {}).get("emax", 1.0)),
            ec50=float((engagement or {}).get("ec50", 1.0)),
        )

        # Therapy controller
        therapy_ctl = None
        if therapy and bool(therapy.get("enabled", False)):
            sess: List[TherapySession] = []
            for s in therapy.get("schedule", []) or []:
                try:
                    sess.append(
                        TherapySession(time_phys_s=float(s.get("time_h", 0.0)) * 3600.0, duration_phys_s=float(s.get("duration_h", 0.0)) * 3600.0)
                    )
                except Exception as e:
                    record_warning(getattr(self.sim, '_run_warning_recorder', None), 'treatment', f'Invalid therapy session entry: {s}', e)
                    continue
            pathways = list(((therapy.get("targets") or {}).get("pathways") or []))
            boost = float(((therapy.get("targets") or {}).get("neuromod_gate_boost", 0.0)))
            therapy_ctl = TherapyController(sess, pathways=pathways, neuromod_gate_boost=boost)
        if name in ("ssri", "selective serotonin reuptake inhibitor"):
            self.treatment = SSRI(dose_schedule=dose_schedule, pk=pk_params, engagement=eng_params)
        elif name in ("snri", "serotonin-norepinephrine reuptake inhibitor"):
            self.treatment = SNRI(dose_schedule=dose_schedule, pk=pk_params, engagement=eng_params)
        elif name in ("benzodiazepine", "benzo", "bzd"):
            self.treatment = Benzodiazepine(dose_schedule=dose_schedule, pk=pk_params, engagement=eng_params)
        elif name in ("cbt", "cognitive behavioral therapy", "cognitive behavioural therapy"):
            self.treatment = CBT(therapy=therapy_ctl or TherapyController([]))
        elif name in ("exposure", "exposure therapy"):
            self.treatment = Exposure(therapy=therapy_ctl or TherapyController([]))
        elif name in ("mindfulness", "meditation"):
            self.treatment = Mindfulness(legacy_continuous_infusion=float(max(dose, 0.0)))
        elif name in ("sleeptherapy", "sleep therapy", "sleep hygiene"):
            self.treatment = SleepTherapy(legacy_continuous_infusion=float(max(dose, 0.0)))
        elif name in ("rtms", "rTMS"):
            self.treatment = rTMS(legacy_continuous_infusion=float(max(dose, 0.0)))
        else:
            logger.warning(f"Unknown treatment '{treatment_name}'. Disabling treatment.")
            self.treatment = None

        # Backwards compatibility: legacy/GUI flows (and some tests) pass a scalar
        # `dose` but do not provide an explicit schedule. For PK/PD treatments,
        # treat this as a continuous infusion rate in physiology units so that
        # engagement becomes visible without requiring a schedule.
        if self.treatment is not None and getattr(self.treatment, "dose_schedule", None) is not None:
            try:
                if len(self.treatment.dose_schedule.events) == 0 and float(dose) > 0.0 and float(getattr(self.treatment, "legacy_continuous_infusion", 0.0)) <= 0.0:
                    self.treatment.legacy_continuous_infusion = float(dose)
            except Exception as e:
                record_warning(getattr(self.sim, '_run_warning_recorder', None), 'treatment', 'Failed to apply legacy continuous infusion fallback.', e)

        if self.treatment is not None:
            self.treatment.initialize(self.sim)

    def step(self, dt: float, t: float):
        if self.treatment is None:
            return
        self._step_idx += 1
        self.treatment.step(self.sim, dt, t)

        # Therapy session controls (used by Simulation to boost gate + select pathways)
        try:
            self.last_therapy_controls = self.treatment.get_therapy_controls(getattr(self.treatment, "t_phys_s", 0.0))
        except Exception as e:
            record_warning(getattr(self.sim, '_run_warning_recorder', None), 'treatment', 'Failed to compute therapy controls for this step.', e)
            self.last_therapy_controls = {"therapy_active": False, "neuromod_gate_boost": 0.0, "pathways": []}

        # Trace logging (downsampled)
        if self._step_idx % self.log_every_steps == 0:
            row = {
                "time_phys_s": float(getattr(self.treatment, "t_phys_s", 0.0)),
                "treatment": getattr(self.treatment, "name", ""),
                "dose_amount": float(getattr(self.treatment, "last_dose_amount", 0.0)),
                "A_gut": float(getattr(self.treatment, "A_gut", 0.0)),
                "A_central": float(getattr(self.treatment, "A_central", 0.0)),
                "C": float(getattr(self.treatment, "C", 0.0)),
                "engagement": float(getattr(self.treatment, "E", 0.0)),
                "therapy_active": bool(self.last_therapy_controls.get("therapy_active", False)),
                "neuromod_gate_boost": float(self.last_therapy_controls.get("neuromod_gate_boost", 0.0)),
                "pathways": ";".join(self.last_therapy_controls.get("pathways", []) or []),
            }
            self.trace.append(row)


def apply_treatment(sim, treatment_name: str, intensity: float = 1.0, dosage: float = 1.0, frequency_hz: float = 0.0, frequency: float = 0.0):
    """GUI helper preserving the older signature.

    We fold intensity/dosage/frequency into an effective unitless dose.
    """
    eff_dose = float(max(0.0, intensity)) * float(max(0.0, dosage))
    # Back-compat: accept 'frequency' as alias.
    if frequency and frequency > 0:
        frequency_hz = frequency

    # If frequency is provided (sessions/s), scale dose gently (bounded)
    if frequency_hz and frequency_hz > 0:
        eff_dose *= float(np.clip(1.0 + 3600.0 * frequency_hz, 1.0, 3.0))

    tm = TreatmentManager(sim, treatment_name=treatment_name, dose=eff_dose)
    sim.treatment_manager = tm
    return tm
