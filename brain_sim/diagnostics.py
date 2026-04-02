"""User-input mapping and non-clinical simulation indices.

This module intentionally avoids clinical claims.

It contains:
1) A forward mapping from user-provided scenario inputs (stress, sleep, etc.)
   into simulator parameters (tonic neuromodulator drives, region excitability
   biases, and effective connection gains).
2) A mechanistic, *non-clinical* latent-variable index inferred from circuit
   observables recorded by the simulator.

IMPORTANT (non-clinical disclaimer)
----------------------------------
The indices produced here are simulation-derived proxies for *relative* circuit
state. They are **not** a diagnosis, not a medical assessment, and not a
clinically validated questionnaire score.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional

import numpy as np


# Canonical disclaimer string (Set 11). This exact text is injected into:
# - CLI terminal output
# - run_summary.json
# - README docs
NONCLINICAL_DISCLAIMER: str = (
    "NON-CLINICAL NOTICE: Outputs are simulation-derived indices of circuit state "
    "for research/demo use only. They are not a diagnosis, not medical advice, "
    "and not a clinically validated questionnaire score."
)


@dataclass
class PatientProfile:
    """Scenario profile (legacy name kept for backwards compatibility).

    This affects how the optional severity-to-parameters mapping shapes the
    simulation. It does *not* imply clinical validity.
    """

    baseline_anxiety: float = 0.3
    cortisol_sensitivity: float = 1.0
    sleep_deficit: float = 0.0
    prior_trauma: float = 0.0
    medication: Optional[str] = None


def calculate_gad_severity(
    stress_level: float,
    profile: PatientProfile,
    cognitive_control: float = 0.5,
) -> float:
    """Legacy severity scalar in [0, 1] used only to shape *scenario* parameters.

    NOTE: The name is preserved to avoid breaking older configs/GUI hooks.
    The outputs are not clinical.
    """

    stress_level = float(np.clip(stress_level, 0.0, 1.0))
    cognitive_control = float(np.clip(cognitive_control, 0.0, 1.0))

    base = float(np.clip(profile.baseline_anxiety, 0.0, 1.0))
    sleep = float(np.clip(profile.sleep_deficit, 0.0, 1.0))
    trauma = float(np.clip(profile.prior_trauma, 0.0, 1.0))
    cort_sens = float(np.clip(profile.cortisol_sensitivity, 0.25, 3.0))

    sev = (
        0.55 * base
        + 0.70 * stress_level
        + 0.25 * sleep
        + 0.20 * trauma
        - 0.45 * cognitive_control
    )
    sev = 0.35 * sev + 0.65 * (sev * cort_sens)
    return float(np.clip(sev, 0.0, 1.0))


def _iter_pops(sim, keys: Iterable[str]):
    for k in keys:
        ref = getattr(sim, "nodes", {}).get(k)
        if ref is not None and hasattr(ref, "pop"):
            yield ref.pop


def _set_pop_attr_safe(pop, attr: str, value: float) -> None:
    if hasattr(pop, attr):
        setattr(pop, attr, float(value))


def apply_severity_to_sim(sim, severity: float, profile: PatientProfile) -> None:
    """Apply scenario severity to simulator parameters in a stable, bounded way."""

    s = float(np.clip(severity, 0.0, 1.0))

    # Stress proxy shaping (HPA axis)
    sim.stress_gain = float(np.clip(1.0 + 0.75 * s, 0.5, 3.0))
    sim.stress_bias = float(np.clip(0.03 * s + 0.02 * profile.sleep_deficit, 0.0, 0.25))

    # Tonic neuromodulator external drives
    ext = getattr(sim, "neuromod_external_inputs", None)
    if isinstance(ext, dict):
        if "NE" in ext:
            ext["NE"][:] = np.clip(ext["NE"] + (0.010 * s), -0.05, 0.10)
        if "5-HT" in ext:
            ext["5-HT"][:] = np.clip(ext["5-HT"] - (0.008 * s), -0.05, 0.10)
        if "GABA" in ext:
            ext["GABA"][:] = np.clip(ext["GABA"] - (0.004 * s), -0.05, 0.10)
        if "ACh" in ext:
            ext["ACh"][:] = np.clip(ext["ACh"] + (0.004 * s), -0.05, 0.10)

    # Region excitability shaping
    amygdala = ["LA_E", "BLA_E"]
    sustained = ["aBNST_E", "pBNST_E"]
    pfc = ["vmPFC_E", "mPFC_E", "DLPFC_E", "OFC_E", "dACC_E", "rACC_E"]

    for pop in _iter_pops(sim, amygdala):
        _set_pop_attr_safe(pop, "I_bias", pop.I_bias + 6.0 * s)
        _set_pop_attr_safe(pop, "noise_rate", float(np.clip(pop.noise_rate * (1.0 + 0.35 * s), 0.05, 2.0)))
    for pop in _iter_pops(sim, sustained):
        _set_pop_attr_safe(pop, "I_bias", pop.I_bias + 3.0 * s)
    for pop in _iter_pops(sim, pfc):
        _set_pop_attr_safe(pop, "I_bias", pop.I_bias - 4.0 * s)
        _set_pop_attr_safe(pop, "noise_rate", float(np.clip(pop.noise_rate * (1.0 - 0.20 * s), 0.02, 2.0)))

    # Effective connectivity gains (multiplicative)
    blocks = getattr(sim, "synapse_blocks", []) or []
    if blocks:
        pfc_src = {"vmPFC_E", "mPFC_E", "DLPFC_E", "OFC_E", "dACC_E", "rACC_E"}
        limbic_tgt = {"LA_E", "BLA_E", "aBNST_E", "pBNST_E", "CeA_I"}
        limbic_src = {"LA_E", "BLA_E", "aBNST_E", "pBNST_E"}
        pfc_tgt = {"vmPFC_E", "mPFC_E", "DLPFC_E", "OFC_E", "dACC_E", "rACC_E"}

        for blk in blocks:
            src = blk.src.key
            tgt = blk.tgt.key
            g = float(getattr(blk, "gain", 1.0))

            if src in limbic_src and tgt in pfc_tgt:
                g = g * (1.0 + 0.30 * s)
            if src in pfc_src and tgt in limbic_tgt:
                g = g * (1.0 - 0.25 * s)

            blk.gain = float(np.clip(g, 0.25, 4.0))


def set_simulation_parameters(sim, patient_inputs: Dict[str, Any]) -> float:
    """CLI/GUI helper: compute scenario severity and apply to simulation."""

    stress_level = float(patient_inputs.get("stress_level", 0.5))
    profile = PatientProfile(
        baseline_anxiety=float(patient_inputs.get("baseline_anxiety", 0.3)),
        cortisol_sensitivity=float(patient_inputs.get("cortisol_sensitivity", 1.0)),
        sleep_deficit=float(patient_inputs.get("sleep_deficit", 0.0)),
        prior_trauma=float(patient_inputs.get("prior_trauma", 0.0)),
        medication=patient_inputs.get("medication", None),
    )
    cognitive_control = float(patient_inputs.get("cognitive_control", 0.5))

    severity = calculate_gad_severity(stress_level, profile, cognitive_control=cognitive_control)
    apply_severity_to_sim(sim, severity, profile)
    return severity


def _safe_mean_rate(sim, keys: Iterable[str]) -> float:
    rates = []
    for k in keys:
        ref = getattr(sim, "nodes", {}).get(k)
        if ref is not None and hasattr(ref, "pop"):
            rates.append(float(getattr(ref.pop, "rate_ema", 0.0)))
    return float(np.mean(rates)) if rates else 0.0


def collect_observables(sim) -> Dict[str, float]:
    """Collect a minimal set of observables already recorded/available in the sim."""

    amy = _safe_mean_rate(sim, ["LA_E", "BLA_E"])
    pfc = _safe_mean_rate(sim, ["vmPFC_E", "DLPFC_E", "mPFC_E"])
    bnst = _safe_mean_rate(sim, ["aBNST_E", "pBNST_E"])

    nm = getattr(sim, "neuromodulators", None)
    state = nm.get_state() if nm is not None else {}
    cort = float(np.mean(state.get("Cort", np.array([0.2]))))
    ne = float(np.mean(state.get("NE", np.array([0.2]))))
    ht = float(np.mean(state.get("5-HT", np.array([0.2]))))

    # Optional: stress proxy if Simulation exposes one (defaults to 0)
    stress = float(getattr(sim, "last_stress_input", 0.0) or 0.0)

    return {
        "amy_rate_hz": float(amy),
        "pfc_rate_hz": float(pfc),
        "bnst_rate_hz": float(bnst),
        "cort": float(cort),
        "ne": float(ne),
        "ht": float(ht),
        "stress": float(stress),
    }


def _clip01(x: float) -> float:
    return float(np.clip(float(x), 0.0, 1.0))


def compute_latents(observables: Dict[str, float], cfg: Optional[Any] = None) -> Dict[str, float]:
    """Infer latent variables from observables.

    Required latents (all in [0,1]):
    - arousal
    - threat_sensitivity
    - control_efficacy

    Mapping is deterministic and uses only observables that already exist in the
    simulation loop (rates + neuromod concentrations).
    """

    amy = float(observables.get("amy_rate_hz", 0.0))
    pfc = float(observables.get("pfc_rate_hz", 0.0))
    bnst = float(observables.get("bnst_rate_hz", 0.0))
    cort = float(observables.get("cort", 0.2))
    ne = float(observables.get("ne", 0.2))
    ht = float(observables.get("ht", 0.2))

    # Normalize rates to [0,1] bands.
    amy_n = _clip01(amy / 15.0)
    pfc_n = _clip01(pfc / 15.0)
    bnst_n = _clip01(bnst / 10.0)

    # Normalize neuromodulators around a nominal baseline of ~0.2 (default demo).
    # Map baseline -> 0.5, higher -> >0.5, lower -> <0.5.
    def nm_to_01(x: float, base: float = 0.2, span: float = 0.3) -> float:
        return _clip01(0.5 + (x - base) / max(span, 1e-6) * 0.5)

    cort_n = nm_to_01(cort)
    ne_n = nm_to_01(ne)
    ht_n = nm_to_01(ht)

    # Arousal: sympathetic/stress neuromodulators dominate; serotonergic tone dampens.
    arousal = _clip01(0.55 * ne_n + 0.35 * cort_n + 0.10 * (1.0 - ht_n))

    # Threat sensitivity: limbic activation + sustained (BNST), reduced by control.
    threat_sensitivity = _clip01(0.55 * amy_n + 0.35 * bnst_n + 0.10 * (1.0 - pfc_n))

    # Control efficacy: PFC dominance and serotonergic tone support control.
    control_efficacy = _clip01(0.65 * pfc_n + 0.20 * ht_n + 0.15 * (1.0 - amy_n))

    return {
        "arousal": float(arousal),
        "threat_sensitivity": float(threat_sensitivity),
        "control_efficacy": float(control_efficacy),
    }


def compute_anxiety_index(latents: Dict[str, float], cfg: Optional[Any] = None) -> float:
    """Compute a bounded non-clinical index in [0,1].

    S5 change:
    * The *primary* definition is a parameterized logistic mapping in
      :mod:`brain_sim.science.anxiety_index`.
    * We keep this wrapper for backward compatibility.
    """

    # If the caller passes a cfg with an anxiety config, use it. Otherwise defaults.
    try:
        from .science.anxiety_index import AnxietyIndexConfig, compute_index_from_components

        a = float(latents.get("arousal", 0.0))
        t = float(latents.get("threat_sensitivity", 0.0))
        c = float(latents.get("control_efficacy", 0.0))

        # Map legacy latents into the same "component" slots so the wrapper stays deterministic.
        # This is intentionally coarse.
        comps = {
            "amy": np.asarray([t], dtype=float),
            "bnst": np.asarray([t], dtype=float),
            "pfc": np.asarray([c], dtype=float),
            "cort": np.asarray([a], dtype=float),
            "ne": np.asarray([a], dtype=float),
            "ht": np.asarray([1.0 - a], dtype=float),
        }

        acfg = getattr(cfg, "anxiety_index_cfg", None)
        if acfg is None and isinstance(cfg, dict):
            acfg = cfg.get("anxiety_index_cfg")
        if isinstance(acfg, AnxietyIndexConfig):
            cfg_use = acfg
        else:
            cfg_use = AnxietyIndexConfig()

        idx, _ = compute_index_from_components(comps, cfg=cfg_use)
        return float(idx[0])
    except Exception:
        # Fallback to the legacy linear index if anything goes wrong.
        a = float(latents.get("arousal", 0.0))
        t = float(latents.get("threat_sensitivity", 0.0))
        c = float(latents.get("control_efficacy", 0.0))
        idx = (a + t + (1.0 - c)) / 3.0
        return float(np.clip(idx, 0.0, 1.0))


def _compute_proxy_state(sim, cfg: Optional[Any] = None) -> Dict[str, float]:
    """Compute unitless proxy summaries of simulation state (internal).

    This is the internal implementation used by :func:`summarize_proxy_state`.
    Outputs are bounded unitless indices intended for hypothesis exploration
    within this schematic model.
    """

    obs = collect_observables(sim)
    lat = compute_latents(obs, cfg=cfg)

    # S5: primary definition uses activity + neuromod components.
    try:
        from .science.anxiety_index import AnxietyIndexConfig, compute_index_and_components

        series = {
            "amy_rate_hz": np.asarray([obs.get("amy_rate_hz", 0.0)], dtype=float),
            "pfc_rate_hz": np.asarray([obs.get("pfc_rate_hz", 0.0)], dtype=float),
            "bnst_rate_hz": np.asarray([obs.get("bnst_rate_hz", 0.0)], dtype=float),
            "cort": np.asarray([obs.get("cort", 0.0)], dtype=float),
            "ne": np.asarray([obs.get("ne", 0.0)], dtype=float),
            "ht": np.asarray([obs.get("ht", 0.0)], dtype=float),
        }
        acfg = getattr(cfg, "anxiety_index_cfg", None)
        if acfg is None and isinstance(cfg, dict):
            acfg = cfg.get("anxiety_index_cfg")
        cfg_use = acfg if isinstance(acfg, AnxietyIndexConfig) else AnxietyIndexConfig()
        idx_arr, _comps, _contrib = compute_index_and_components(series, cfg=cfg_use)
        idx = float(idx_arr[0])
    except Exception:
        idx = compute_anxiety_index(lat, cfg=cfg)

    # Non-clinical proxy score retained for convenience (same numeric range as a 0..21 questionnaire)
    questionnaire_proxy = float(np.clip(21.0 * idx, 0.0, 21.0))

    out = {
        "anxiety_index": float(np.clip(idx, 0.0, 1.0)),
        "questionnaire_proxy": questionnaire_proxy,
        "arousal": float(lat["arousal"]),
        "threat_sensitivity": float(lat["threat_sensitivity"]),
        "control_efficacy": float(lat["control_efficacy"]),
        **{k: float(v) for k, v in obs.items() if k != "stress"},
    }

    # Optional deprecated alias for older downstream code.
    nonclinical = True
    if cfg is not None and hasattr(cfg, "nonclinical_labels"):
        nonclinical = bool(getattr(cfg, "nonclinical_labels"))
    if not nonclinical:
        out["gad7_like"] = questionnaire_proxy  # deprecated alias; not used by default

    return out
def summarize_proxy_state(sim, cfg: Optional[Any] = None) -> Dict[str, float]:
    """Return unitless proxy summaries of simulation state (non-clinical).

    This is the preferred name for obtaining proxy readouts from a run. It does
    **not** perform clinical prediction or diagnosis. Outputs are bounded unitless
    indices intended for hypothesis exploration and run-to-run comparison within
    this schematic model.

    Parameters
    ----------
    sim:
        Simulation instance.
    cfg:
        Optional configuration object controlling index weights/normalization.

    Returns
    -------
    dict
        Unitless proxy summaries (e.g., ``anxiety_index`` in [0, 1]).
    """
    return _compute_proxy_state(sim, cfg=cfg)


def predict_anxiety_from_state(sim, cfg: Optional[Any] = None) -> Dict[str, float]:
    """Deprecated name retained for backward compatibility.

    This function returns unitless proxy summaries and does not perform clinical
    prediction. Use :func:`summarize_proxy_state` in new code.
    """
    return summarize_proxy_state(sim, cfg=cfg)
