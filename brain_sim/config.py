from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from importlib import resources
from typing import Any, Dict, Optional

import numpy as np

from .cell_types import DEFAULT_PARAMS as _DEFAULT_SUBTYPE_PARAMS, SubtypeParams as _SubtypeParams
from .plasticity import PlasticityConfig, ThreeFactorConfig, InhibitoryPlasticityConfig, GateClip

try:
    import tomllib  # py>=3.11
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # py<3.11


def _maybe_load_yaml(text: str) -> Optional[dict]:
    """Attempt YAML parsing if pyyaml is installed."""
    try:
        import yaml  # type: ignore
    except Exception:
        return None
    return yaml.safe_load(text)


@dataclass
class ReceptorKinetics:
    """Bi-exponential receptor kinetics parameters."""

    tau_rise_s: float = 1e-3
    tau_decay_s: float = 5e-3


@dataclass
class NMDARKinetics(ReceptorKinetics):
    """NMDA kinetics + Mg block parameter."""

    tau_rise_s: float = 5e-3
    tau_decay_s: float = 100e-3
    mg_mM: float = 1.0


@dataclass
class SaturationConfig:
    """Optional receptor saturation (lightweight cap/soft-sat)."""

    enabled: bool = False
    g_max_ampa: float = 10.0
    g_max_nmda: float = 10.0
    g_max_gaba: float = 10.0


@dataclass
class SynapsesConfig:
    """Synapse kinetic configuration."""

    ampa: ReceptorKinetics = field(default_factory=ReceptorKinetics)
    gaba: ReceptorKinetics = field(default_factory=lambda: ReceptorKinetics(tau_rise_s=1e-3, tau_decay_s=10e-3))
    nmda: NMDARKinetics = field(default_factory=NMDARKinetics)
    saturation: SaturationConfig = field(default_factory=SaturationConfig)

    @staticmethod
    def from_dict(d: dict) -> "SynapsesConfig":
        cfg = SynapsesConfig()
        if not isinstance(d, dict):
            return cfg
        # AMPA
        am = d.get('ampa')
        if isinstance(am, dict):
            cfg.ampa.tau_rise_s = float(am.get('tau_rise_s', cfg.ampa.tau_rise_s))
            cfg.ampa.tau_decay_s = float(am.get('tau_decay_s', cfg.ampa.tau_decay_s))
        # GABA
        ga = d.get('gaba')
        if isinstance(ga, dict):
            cfg.gaba.tau_rise_s = float(ga.get('tau_rise_s', cfg.gaba.tau_rise_s))
            cfg.gaba.tau_decay_s = float(ga.get('tau_decay_s', cfg.gaba.tau_decay_s))
        # NMDA
        nm = d.get('nmda')
        if isinstance(nm, dict):
            cfg.nmda.tau_rise_s = float(nm.get('tau_rise_s', cfg.nmda.tau_rise_s))
            cfg.nmda.tau_decay_s = float(nm.get('tau_decay_s', cfg.nmda.tau_decay_s))
            cfg.nmda.mg_mM = float(nm.get('mg_mM', cfg.nmda.mg_mM))
        # Saturation
        sat = d.get('saturation')
        if isinstance(sat, dict):
            cfg.saturation.enabled = bool(sat.get('enabled', cfg.saturation.enabled))
            cfg.saturation.g_max_ampa = float(sat.get('g_max_ampa', cfg.saturation.g_max_ampa))
            cfg.saturation.g_max_nmda = float(sat.get('g_max_nmda', cfg.saturation.g_max_nmda))
            cfg.saturation.g_max_gaba = float(sat.get('g_max_gaba', cfg.saturation.g_max_gaba))
        return cfg



@dataclass
class BackgroundOUConfig:
    """Conductance-based OU background noise parameters."""

    mu_E: float = 0.0
    sigma_E: float = 0.0015
    tau_E_s: float = 0.05

    mu_I: float = 0.0
    sigma_I: float = 0.0010
    tau_I_s: float = 0.05

    corr_frac: float = 0.0  # 0..1 fraction of shared (correlated) drive

    @staticmethod
    def from_dict(d: dict) -> "BackgroundOUConfig":
        cfg = BackgroundOUConfig()
        if not isinstance(d, dict):
            return cfg
        cfg.mu_E = float(d.get("mu_E", cfg.mu_E))
        cfg.sigma_E = float(d.get("sigma_E", cfg.sigma_E))
        cfg.tau_E_s = float(d.get("tau_E_s", cfg.tau_E_s))

        cfg.mu_I = float(d.get("mu_I", cfg.mu_I))
        cfg.sigma_I = float(d.get("sigma_I", cfg.sigma_I))
        cfg.tau_I_s = float(d.get("tau_I_s", cfg.tau_I_s))

        try:
            cfg.corr_frac = float(d.get("corr_frac", cfg.corr_frac))
        except Exception:
            cfg.corr_frac = float(cfg.corr_frac)
        cfg.corr_frac = float(max(0.0, min(1.0, cfg.corr_frac)))

        # Basic safety
        if cfg.tau_E_s <= 0:
            cfg.tau_E_s = 1e-3
        if cfg.tau_I_s <= 0:
            cfg.tau_I_s = 1e-3
        if cfg.sigma_E < 0:
            cfg.sigma_E = 0.0
        if cfg.sigma_I < 0:
            cfg.sigma_I = 0.0

        return cfg


@dataclass
class SubtypesConfig:
    """Minimal subtype taxonomy configuration (Set 4 scope).

    - mapping: maps cell class ("E"/"I") to subtype name (e.g., "RS", "FS").
    - params: per-subtype refractory and Na-inactivation proxy parameters.
    """

    mapping: Dict[str, str] = field(default_factory=lambda: {"E": "RS", "I": "FS"})
    params: Dict[str, _SubtypeParams] = field(default_factory=lambda: dict(_DEFAULT_SUBTYPE_PARAMS))

    @staticmethod
    def from_dict(d: dict) -> "SubtypesConfig":
        cfg = SubtypesConfig()
        if not isinstance(d, dict):
            return cfg

        m = d.get("mapping")
        if isinstance(m, dict):
            if "E" in m:
                cfg.mapping["E"] = str(m["E"])
            if "I" in m:
                cfg.mapping["I"] = str(m["I"])

        pmap = d.get("params")
        if isinstance(pmap, dict):
            for name, pd in pmap.items():
                if not isinstance(pd, dict):
                    continue
                n = str(name)
                base = cfg.params.get(n) or _DEFAULT_SUBTYPE_PARAMS.get(n) or _DEFAULT_SUBTYPE_PARAMS["RS"]
                try:
                    min_isi_ms = float(pd.get("min_isi_ms", base.min_isi_ms))
                    abs_ref_ms = float(pd.get("abs_refractory_ms", base.abs_refractory_ms))
                    tau_ms = float(pd.get("na_inact_tau_ms", base.na_inact_tau_ms))
                    na_spike_drop = float(pd.get("na_spike_drop", base.na_spike_drop))
                    na_min = float(pd.get("na_min", base.na_min))
                except Exception:
                    continue

                # Safety
                if min_isi_ms < 0:
                    min_isi_ms = 0.0
                if abs_ref_ms < 0:
                    abs_ref_ms = 0.0
                if tau_ms <= 0:
                    tau_ms = 1.0
                if na_spike_drop < 0:
                    na_spike_drop = 0.0
                if na_min < 0:
                    na_min = 0.0
                if na_min > 1:
                    na_min = 1.0

                cfg.params[n] = _SubtypeParams(
                    min_isi_ms=min_isi_ms,
                    abs_refractory_ms=abs_ref_ms,
                    na_inact_tau_ms=tau_ms,
                    na_spike_drop=na_spike_drop,
                    na_min=na_min,
                )

        return cfg



@dataclass
class NMDANonlinearityConfig:
    """Optional dendritic NMDA nonlinearity for the two-compartment model.

    This is a lightweight shaping term applied to the dendritic NMDA current:
        I_nmda_dend *= (1 + gain * sigmoid((v_d - v_half)/slope))
    where sigmoid(z)=1/(1+exp(-z)).
    """

    enabled: bool = False
    gain: float = 0.0
    v_half_mV: float = -20.0
    slope_mV: float = 10.0

    @staticmethod
    def from_dict(d: dict) -> "NMDANonlinearityConfig":
        cfg = NMDANonlinearityConfig()
        if not isinstance(d, dict):
            return cfg
        cfg.enabled = bool(d.get("enabled", cfg.enabled))
        cfg.gain = float(d.get("gain", cfg.gain))
        cfg.v_half_mV = float(d.get("v_half_mV", cfg.v_half_mV))
        cfg.slope_mV = float(d.get("slope_mV", cfg.slope_mV))
        if cfg.slope_mV == 0:
            cfg.slope_mV = 1.0
        return cfg


@dataclass
class TwoCompartmentConfig:
    """Two-compartment neuron model parameters (Set 5)."""

    coupling_g: float = 0.05
    dend_tau_s: float = 0.02
    nmda_nonlinearity: NMDANonlinearityConfig = field(default_factory=NMDANonlinearityConfig)

    @staticmethod
    def from_dict(d: dict) -> "TwoCompartmentConfig":
        cfg = TwoCompartmentConfig()
        if not isinstance(d, dict):
            return cfg
        cfg.coupling_g = float(d.get("coupling_g", cfg.coupling_g))
        cfg.dend_tau_s = float(d.get("dend_tau_s", cfg.dend_tau_s))
        nln = d.get("nmda_nonlinearity")
        if isinstance(nln, dict):
            cfg.nmda_nonlinearity = NMDANonlinearityConfig.from_dict(nln)
        # Safety
        if cfg.dend_tau_s <= 0:
            cfg.dend_tau_s = 1e-3
        if cfg.coupling_g < 0:
            cfg.coupling_g = 0.0
        return cfg


@dataclass
class SynapseRoutingConfig:
    """Compartment-specific synapse routing configuration (Set 5)."""

    ampa_target: str = "dend"   # "soma" or "dend"
    nmda_target: str = "dend"   # "soma" or "dend"
    gaba_soma_frac: float = 0.7 # 0..1

    @staticmethod
    def from_dict(d: dict) -> "SynapseRoutingConfig":
        cfg = SynapseRoutingConfig()
        if not isinstance(d, dict):
            return cfg
        cfg.ampa_target = str(d.get("ampa_target", cfg.ampa_target))
        cfg.nmda_target = str(d.get("nmda_target", cfg.nmda_target))
        try:
            cfg.gaba_soma_frac = float(d.get("gaba_soma_frac", cfg.gaba_soma_frac))
        except Exception:
            cfg.gaba_soma_frac = float(cfg.gaba_soma_frac)
        cfg.gaba_soma_frac = float(max(0.0, min(1.0, cfg.gaba_soma_frac)))
        return cfg


@dataclass
class ConnectomeConfig:
    """Connectome source + delay derivation parameters (Set 7).

    source:
      - "builtin": use the packaged built-in connectome (default demo behavior)
      - "file": load connectome edges from a CSV/JSON file at `path`

    When loading from file, delays can be provided explicitly as delay_ms_mean/delay_ms_std
    or derived from tract_length_mm using the conduction velocity distribution parameters.
    """

    source: str = "builtin"  # "builtin" | "file"
    path: Optional[str] = None

    conduction_velocity_mps_mean: float = 3.0
    conduction_velocity_mps_std: float = 1.0
    conduction_velocity_mps_clip_min: float = 0.2
    conduction_velocity_mps_clip_max: float = 10.0

    delay_ms_clip_min: float = 0.5
    delay_ms_clip_max: float = 50.0

    @staticmethod
    def from_dict(d: dict) -> "ConnectomeConfig":
        cfg = ConnectomeConfig()
        if not isinstance(d, dict):
            return cfg

        cfg.source = str(d.get("source", cfg.source))
        p = d.get("path", cfg.path)
        if p is not None:
            cfg.path = str(p)

        cfg.conduction_velocity_mps_mean = float(d.get("conduction_velocity_mps_mean", cfg.conduction_velocity_mps_mean))
        cfg.conduction_velocity_mps_std = float(d.get("conduction_velocity_mps_std", cfg.conduction_velocity_mps_std))

        vclip = d.get("conduction_velocity_mps_clip")
        if isinstance(vclip, dict):
            cfg.conduction_velocity_mps_clip_min = float(vclip.get("min", cfg.conduction_velocity_mps_clip_min))
            cfg.conduction_velocity_mps_clip_max = float(vclip.get("max", cfg.conduction_velocity_mps_clip_max))
        else:
            cfg.conduction_velocity_mps_clip_min = float(d.get("conduction_velocity_mps_clip_min", cfg.conduction_velocity_mps_clip_min))
            cfg.conduction_velocity_mps_clip_max = float(d.get("conduction_velocity_mps_clip_max", cfg.conduction_velocity_mps_clip_max))

        dclip = d.get("delay_ms_clip")
        if isinstance(dclip, dict):
            cfg.delay_ms_clip_min = float(dclip.get("min", cfg.delay_ms_clip_min))
            cfg.delay_ms_clip_max = float(dclip.get("max", cfg.delay_ms_clip_max))
        else:
            cfg.delay_ms_clip_min = float(d.get("delay_ms_clip_min", cfg.delay_ms_clip_min))
            cfg.delay_ms_clip_max = float(d.get("delay_ms_clip_max", cfg.delay_ms_clip_max))

        # Normalize empty paths
        try:
            if cfg.path is not None and str(cfg.path).strip().lower() in {"", "none", "null"}:
                cfg.path = None
        except Exception:
            cfg.path = None

        # Safety clamps
        if cfg.conduction_velocity_mps_clip_min <= 0:
            cfg.conduction_velocity_mps_clip_min = 0.05
        if cfg.conduction_velocity_mps_clip_max <= cfg.conduction_velocity_mps_clip_min:
            cfg.conduction_velocity_mps_clip_max = cfg.conduction_velocity_mps_clip_min + 0.1
        if cfg.delay_ms_clip_min <= 0:
            cfg.delay_ms_clip_min = 0.1
        if cfg.delay_ms_clip_max <= cfg.delay_ms_clip_min:
            cfg.delay_ms_clip_max = cfg.delay_ms_clip_min + 0.1

        if cfg.conduction_velocity_mps_std < 0:
            cfg.conduction_velocity_mps_std = 0.0

        return cfg



@dataclass
class NeuromodConfig:
    """Set 9: projection-based neuromodulator configuration.

    - sources: maps neuromodulator -> source nuclei name (string)
    - release_gain: release = gain * source_activity[source]
    - uptake_rates: explicit uptake/reuptake rates (1/s)
    - receptor_densities: per-region receptor scaling factors for effective signal
    - noise_std: additive noise std (concentration units / sqrt(s))
    """

    sources: Dict[str, str] = field(default_factory=lambda: {"DA": "VTA", "NE": "LC", "5HT": "DRN"})
    release_gain: Dict[str, float] = field(default_factory=lambda: {"DA": 0.0, "NE": 0.0, "5HT": 0.0})
    uptake_rates: Dict[str, float] = field(default_factory=lambda: {"DA": 0.1, "NE": 0.1, "5HT": 0.1})
    receptor_densities: Dict[str, Dict[str, float]] = field(default_factory=dict)
    noise_std: float = 0.005

    # S4: tonic vs phasic kinetics (time constants in physiology seconds)
    tau_tonic_s: float = 120.0
    tau_phasic_s: float = 5.0

    # S4: saturation detection
    saturation_eps: float = 1e-3
    saturation_warn_fraction: float = 0.02

    @staticmethod
    def from_dict(d: dict) -> "NeuromodConfig":
        cfg = NeuromodConfig()
        if not isinstance(d, dict):
            return cfg

        src = d.get("sources")
        if isinstance(src, dict):
            for k, v in src.items():
                kk = str(k)
                if kk in {"5-HT", "5HT"}:
                    kk = "5HT"
                cfg.sources[kk] = str(v)

        rg = d.get("release_gain")
        if isinstance(rg, dict):
            for k, v in rg.items():
                kk = str(k)
                if kk in {"5-HT", "5HT"}:
                    kk = "5HT"
                cfg.release_gain[kk] = float(v)

        ur = d.get("uptake_rates")
        if isinstance(ur, dict):
            for k, v in ur.items():
                kk = str(k)
                if kk in {"5-HT", "5HT"}:
                    kk = "5HT"
                cfg.uptake_rates[kk] = float(v)

        rd = d.get("receptor_densities")
        if isinstance(rd, dict):
            # region -> receptor -> float
            out: Dict[str, Dict[str, float]] = {}
            for region, rmap in rd.items():
                if not isinstance(rmap, dict):
                    continue
                out[str(region)] = {str(rk): float(rv) for rk, rv in rmap.items()}
            cfg.receptor_densities = out

        if "noise_std" in d:
            try:
                cfg.noise_std = float(d.get("noise_std", cfg.noise_std))
            except Exception:
                pass
        if cfg.noise_std < 0:
            cfg.noise_std = 0.0

        # S4: kinetics (tonic vs phasic)
        if "tau_tonic_s" in d:
            try:
                cfg.tau_tonic_s = float(d.get("tau_tonic_s", cfg.tau_tonic_s))
            except Exception:
                pass
        if "tau_phasic_s" in d:
            try:
                cfg.tau_phasic_s = float(d.get("tau_phasic_s", cfg.tau_phasic_s))
            except Exception:
                pass
        cfg.tau_tonic_s = float(max(1e-3, cfg.tau_tonic_s))
        cfg.tau_phasic_s = float(max(1e-3, cfg.tau_phasic_s))

        # S4: saturation detection settings
        if "saturation_eps" in d:
            try:
                cfg.saturation_eps = float(d.get("saturation_eps", cfg.saturation_eps))
            except Exception:
                pass
        if "saturation_warn_fraction" in d:
            try:
                cfg.saturation_warn_fraction = float(d.get("saturation_warn_fraction", cfg.saturation_warn_fraction))
            except Exception:
                pass
        cfg.saturation_eps = float(max(0.0, cfg.saturation_eps))
        cfg.saturation_warn_fraction = float(np.clip(cfg.saturation_warn_fraction, 0.0, 1.0))

        # Safety: non-negative uptake
        for k in list(cfg.uptake_rates.keys()):
            if cfg.uptake_rates[k] < 0:
                cfg.uptake_rates[k] = 0.0
        return cfg




@dataclass
class HPACircadianConfig:
    base: float = 0.2
    amp: float = 0.02
    phase_h: float = 8.0

    @staticmethod
    def from_dict(d: dict) -> "HPACircadianConfig":
        cfg = HPACircadianConfig()
        if not isinstance(d, dict):
            return cfg
        cfg.base = float(d.get("base", cfg.base))
        cfg.amp = float(d.get("amp", cfg.amp))
        cfg.phase_h = float(d.get("phase_h", cfg.phase_h))
        if cfg.amp < 0:
            cfg.amp = 0.0
        return cfg


@dataclass
class HPAStressKernelConfig:
    tau_rise_s: float = 30.0
    tau_decay_s: float = 300.0

    @staticmethod
    def from_dict(d: dict) -> "HPAStressKernelConfig":
        cfg = HPAStressKernelConfig()
        if not isinstance(d, dict):
            return cfg
        cfg.tau_rise_s = float(d.get("tau_rise_s", cfg.tau_rise_s))
        cfg.tau_decay_s = float(d.get("tau_decay_s", cfg.tau_decay_s))
        if cfg.tau_rise_s <= 0:
            cfg.tau_rise_s = 1e-3
        if cfg.tau_decay_s <= 0:
            cfg.tau_decay_s = 1e-3
        return cfg


@dataclass
class HPAParamsConfig:
    gain: float = 0.08
    decay: float = 0.0025
    feedback: float = 0.75

    @staticmethod
    def from_dict(d: dict) -> "HPAParamsConfig":
        cfg = HPAParamsConfig()
        if not isinstance(d, dict):
            return cfg
        cfg.gain = float(d.get("gain", cfg.gain))
        cfg.decay = float(d.get("decay", cfg.decay))
        cfg.feedback = float(d.get("feedback", cfg.feedback))
        if cfg.gain < 0:
            cfg.gain = 0.0
        if cfg.decay < 0:
            cfg.decay = 0.0
        if cfg.feedback < 0:
            cfg.feedback = 0.0
        return cfg


@dataclass
class HPAConfig:
    """Set 10: structured HPA axis (cortisol) configuration."""

    enabled: bool = True
    hpa_substep_s: float = 0.5
    circadian: HPACircadianConfig = field(default_factory=HPACircadianConfig)
    stress_kernel: HPAStressKernelConfig = field(default_factory=HPAStressKernelConfig)
    params: HPAParamsConfig = field(default_factory=HPAParamsConfig)

    @staticmethod
    def from_dict(d: dict) -> "HPAConfig":
        cfg = HPAConfig()
        if not isinstance(d, dict):
            return cfg
        cfg.enabled = bool(d.get("enabled", cfg.enabled))
        cfg.hpa_substep_s = float(d.get("hpa_substep_s", cfg.hpa_substep_s))
        if cfg.hpa_substep_s <= 0:
            cfg.hpa_substep_s = 1e-3
        if isinstance(d.get("circadian"), dict):
            cfg.circadian = HPACircadianConfig.from_dict(d.get("circadian", {}))
        if isinstance(d.get("stress_kernel"), dict):
            cfg.stress_kernel = HPAStressKernelConfig.from_dict(d.get("stress_kernel", {}))
        if isinstance(d.get("params"), dict):
            cfg.params = HPAParamsConfig.from_dict(d.get("params", {}))
        return cfg


@dataclass
class IndexConfig:
    """Set 11: non-clinical latent-variable index configuration."""

    enabled: bool = True
    latent_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "arousal": 1.0,
            "threat_sensitivity": 1.0,
            "control_efficacy": 1.0,
        }
    )
    clamp: Dict[str, float] = field(default_factory=lambda: {"min": 0.0, "max": 1.0})
    nonclinical_labels: bool = True

    @staticmethod
    def from_dict(d: dict) -> "IndexConfig":
        cfg = IndexConfig()
        if not isinstance(d, dict):
            return cfg
        cfg.enabled = bool(d.get("enabled", cfg.enabled))
        if isinstance(d.get("latent_weights"), dict):
            lw = dict(cfg.latent_weights)
            for k, v in d.get("latent_weights", {}).items():
                if k in lw:
                    lw[k] = float(v)
            cfg.latent_weights = lw
        if isinstance(d.get("clamp"), dict):
            cfg.clamp = {
                "min": float(d["clamp"].get("min", cfg.clamp.get("min", 0.0))),
                "max": float(d["clamp"].get("max", cfg.clamp.get("max", 1.0))),
            }
        cfg.nonclinical_labels = bool(d.get("nonclinical_labels", cfg.nonclinical_labels))
        # Keep sensible bounds.
        cfg.clamp["min"] = float(min(cfg.clamp["min"], cfg.clamp["max"]))
        return cfg


@dataclass
class TreatmentTherapyTargetsConfig:
    pathways: list[str] = field(default_factory=list)
    neuromod_gate_boost: float = 0.0

    @staticmethod
    def from_dict(d: dict) -> "TreatmentTherapyTargetsConfig":
        cfg = TreatmentTherapyTargetsConfig()
        if not isinstance(d, dict):
            return cfg
        if isinstance(d.get("pathways"), list):
            cfg.pathways = [str(x) for x in d.get("pathways", [])]
        cfg.neuromod_gate_boost = float(d.get("neuromod_gate_boost", cfg.neuromod_gate_boost))
        return cfg


@dataclass
class TreatmentTherapyConfig:
    enabled: bool = False
    schedule: list[dict[str, float]] = field(default_factory=list)
    targets: TreatmentTherapyTargetsConfig = field(default_factory=TreatmentTherapyTargetsConfig)

    @staticmethod
    def from_dict(d: dict) -> "TreatmentTherapyConfig":
        cfg = TreatmentTherapyConfig()
        if not isinstance(d, dict):
            return cfg
        cfg.enabled = bool(d.get("enabled", cfg.enabled))
        if isinstance(d.get("schedule"), list):
            cfg.schedule = [dict(x) for x in d.get("schedule", []) if isinstance(x, dict)]
        if isinstance(d.get("targets"), dict):
            cfg.targets = TreatmentTherapyTargetsConfig.from_dict(d.get("targets", {}))
        return cfg


@dataclass
class TreatmentPKConfig:
    ka: float = 1.0 / 3600.0
    ke: float = 1.0 / (24.0 * 3600.0)
    V: float = 1.0

    @staticmethod
    def from_dict(d: dict) -> "TreatmentPKConfig":
        cfg = TreatmentPKConfig()
        if not isinstance(d, dict):
            return cfg
        cfg.ka = float(d.get("ka", cfg.ka))
        cfg.ke = float(d.get("ke", cfg.ke))
        cfg.V = float(d.get("V", cfg.V))
        return cfg


@dataclass
class TreatmentTargetEngagementConfig:
    emax: float = 1.0
    ec50: float = 1.0

    @staticmethod
    def from_dict(d: dict) -> "TreatmentTargetEngagementConfig":
        cfg = TreatmentTargetEngagementConfig()
        if not isinstance(d, dict):
            return cfg
        cfg.emax = float(d.get("emax", cfg.emax))
        cfg.ec50 = float(d.get("ec50", cfg.ec50))
        return cfg


@dataclass
class TreatmentConfig:
    """Set 12 treatment configuration.

    - name: selects a treatment model
    - schedule: list of {time_h, dose} events (physiology hours)
    - pk: absorption/elimination parameters
    - target_engagement: drug-specific PD parameters (Emax/EC50)
    - therapy: CBT/exposure session schedule and targets
    """

    name: str | None = None
    schedule: list[dict[str, float]] = field(default_factory=list)
    pk: TreatmentPKConfig = field(default_factory=TreatmentPKConfig)
    target_engagement: dict[str, dict[str, float]] = field(default_factory=dict)
    therapy: TreatmentTherapyConfig = field(default_factory=TreatmentTherapyConfig)
    log_every_steps: int = 200

    @staticmethod
    def from_dict(d: dict) -> "TreatmentConfig":
        cfg = TreatmentConfig()
        if not isinstance(d, dict):
            return cfg
        name = d.get("name", cfg.name)
        if name is None:
            cfg.name = None
        else:
            nm = str(name).strip()
            cfg.name = nm if nm else None
        if isinstance(d.get("schedule"), list):
            cfg.schedule = [dict(x) for x in d.get("schedule", []) if isinstance(x, dict)]
        if isinstance(d.get("pk"), dict):
            cfg.pk = TreatmentPKConfig.from_dict(d.get("pk", {}))
        if isinstance(d.get("target_engagement"), dict):
            cfg.target_engagement = {str(k): dict(v) for k, v in d.get("target_engagement", {}).items() if isinstance(v, dict)}
        if isinstance(d.get("therapy"), dict):
            cfg.therapy = TreatmentTherapyConfig.from_dict(d.get("therapy", {}))
        cfg.log_every_steps = int(d.get("log_every_steps", cfg.log_every_steps))
        return cfg


# -------------------------
# Set 13: cell-type taxonomy
# -------------------------


@dataclass
class CellTypesConfig:
    """Set 13 biological cell-type taxonomy configuration.

    When enabled, populations may be composed of mixtures of biologically
    named subtypes (RS/IB/PV/SOM/VIP) using per-region ratios.

    - subtype_ratios: mapping {region_name: {subtype: ratio}} where ratio in [0,1]
      and the sum for a population class should be <= 1.0.
      Remaining mass is assigned to defaults (RS for excitatory, PV for inhibitory).
    - params: optional subtype preset overrides (a,b,c,d). Keys are subtype names.
    """

    enabled: bool = False
    subtype_ratios: dict[str, dict[str, float]] = field(default_factory=dict)
    params: dict[str, dict[str, float]] = field(default_factory=dict)

    @staticmethod
    def from_dict(d: dict) -> "CellTypesConfig":
        cfg = CellTypesConfig()
        if not isinstance(d, dict):
            return cfg
        cfg.enabled = bool(d.get("enabled", cfg.enabled))
        if isinstance(d.get("subtype_ratios"), dict):
            out: dict[str, dict[str, float]] = {}
            for region, rr in d.get("subtype_ratios", {}).items():
                if not isinstance(rr, dict):
                    continue
                out[str(region)] = {str(k): float(v) for k, v in rr.items() if isinstance(v, (int, float))}
            cfg.subtype_ratios = out
        if isinstance(d.get("params"), dict):
            pp: dict[str, dict[str, float]] = {}
            for subtype, dd in d.get("params", {}).items():
                if not isinstance(dd, dict):
                    continue
                pp[str(subtype)] = {str(k): float(v) for k, v in dd.items() if isinstance(v, (int, float))}
            cfg.params = pp
        return cfg

@dataclass
class RunConfig:
    dt: float = 0.001
    duration: float = 10.0
    seed: int | None = 0
    neuron_scale: float = 0.1
    max_synapses_per_pre: int = 10
    max_post_samples: int = 80
    plasticity_enabled: bool = True

    # Set 8: plasticity mode/config (pair-STDP legacy remains default)
    plasticity: PlasticityConfig = field(default_factory=PlasticityConfig)
    log_every_steps: int = 200
    record_weights_every_steps: int = 200
    homeo_every_steps: int = 50
    physiology_time_scale: float = 1.0  # clinical time compression for slow subsystems

    # Set 9: structured neuromodulators (projection-based release/uptake)
    neuromod: NeuromodConfig = field(default_factory=NeuromodConfig)

    # Set 10: structured HPA axis model (cortisol) with circadian + stress kernel + substepping
    hpa: HPAConfig = field(default_factory=HPAConfig)

    # Set 11: non-clinical latent-variable index
    index: IndexConfig = field(default_factory=IndexConfig)

    # Set 12: treatment framework (dose schedules + PK/PD + therapy sessions)
    treatment: TreatmentConfig = field(default_factory=TreatmentConfig)

    # Set 13: biological cell-type taxonomy (optional; defaults disabled)
    cell_types: CellTypesConfig = field(default_factory=CellTypesConfig)

    # Set 13: biological subtype taxonomy (optional)
    cell_types: CellTypesConfig = field(default_factory=CellTypesConfig)

    # Set 3: background noise mode (defaults to conductance-based OU)
    bg_mode: str = "conductance_ou"
    bg_ou: BackgroundOUConfig = field(default_factory=BackgroundOUConfig)

    # Set 4: subtype-specific refractory configuration
    subtypes: SubtypesConfig = field(default_factory=SubtypesConfig)

    # Set 5: neuron model selection + compartment routing
    neuron_model: str = "izhikevich_1c"  # or "two_compartment"
    two_compartment: TwoCompartmentConfig = field(default_factory=TwoCompartmentConfig)
    synapse_routing: SynapseRoutingConfig = field(default_factory=SynapseRoutingConfig)

    # Set 1 (Dale's law): connectome loader selection
    connectome_mode: str = "builtin_typed"
    connectome_path: Optional[str] = None  # reserved for future ingestion

    # Set 7: data-driven connectome ingestion + tract-length-based delays
    connectome: ConnectomeConfig = field(default_factory=ConnectomeConfig)

    # Baseline tonic bias currents (model units) for adult-like resting activity.
    # These can be tuned per-dataset/demo without changing code.
    baseline_bias_exc: float = 8.0
    baseline_bias_inh: float = 4.0

    # Optional per-run overrides
    external_drives: Dict[str, Any] | None = None
    synapse_params: Dict[str, Any] | None = None

    # Set 2: receptor kinetics + NMDA Mg block + optional saturation
    synapses: SynapsesConfig = field(default_factory=SynapsesConfig)

    # Patient / clinical inputs (optional; used by CLI to compute severity and modulate model).
    # Expected keys match diagnostics.PatientProfile and calculate_gad_severity inputs:
    # stress_level, cognitive_control, baseline_anxiety, cortisol_sensitivity, sleep_deficit, prior_trauma, medication.
    patient: Dict[str, Any] | None = None
    # Optional override severity scalar in [0,1]. If None, CLI computes from patient inputs.
    severity: float | None = None



def _read_builtin_text(rel_path: str) -> str:
    """Read a text resource shipped inside the brain_sim package."""
    return resources.files("brain_sim").joinpath(rel_path).read_text(encoding="utf-8")


def load_default_config() -> RunConfig:
    """Load the built-in default TOML config shipped with the package."""
    txt = _read_builtin_text("configs/default.toml")
    data = tomllib.loads(txt)

    patient = data.get("patient") if isinstance(data, dict) else None

    run_data: dict = data
    if isinstance(data, dict) and "run" in data and isinstance(data["run"], dict):
        run_data = data["run"]

    severity = None
    if isinstance(run_data, dict) and "severity" in run_data:
        severity = run_data.get("severity")
    elif isinstance(data, dict) and "severity" in data:
        severity = data.get("severity")

    cfg = RunConfig()
    if isinstance(run_data, dict):
        for k, v in run_data.items():
            # Complex nested schemas are parsed explicitly below
            if k in {"synapses", "bg_ou", "subtypes", "two_compartment", "synapse_routing", "connectome", "plasticity", "neuromod", "hpa", "index", "treatment"}:
                continue
            if hasattr(cfg, k):
                setattr(cfg, k, v)


    # Parse Set 8 plasticity schema explicitly (nested)
    if isinstance(run_data, dict) and isinstance(run_data.get("plasticity"), dict):
        p = run_data.get("plasticity", {})
        if isinstance(p.get("mode"), str):
            cfg.plasticity.mode = str(p["mode"])
        # three-factor
        tf = p.get("three_factor")
        if isinstance(tf, dict):
            cfg.plasticity.three_factor.elig_tau_s = float(tf.get("elig_tau_s", cfg.plasticity.three_factor.elig_tau_s))
            cfg.plasticity.three_factor.lr = float(tf.get("lr", cfg.plasticity.three_factor.lr))
            gw = tf.get("gate_weights")
            if isinstance(gw, dict):
                # keep stable keys, ignore unknown
                for kk in ["DA", "NE", "5HT", "Cort"]:
                    if kk in gw:
                        cfg.plasticity.three_factor.gate_weights[kk] = float(gw[kk])
            gc = tf.get("gate_clip")
            if isinstance(gc, dict):
                cfg.plasticity.three_factor.gate_clip.min = float(gc.get("min", cfg.plasticity.three_factor.gate_clip.min))
                cfg.plasticity.three_factor.gate_clip.max = float(gc.get("max", cfg.plasticity.three_factor.gate_clip.max))
        # inhibitory iSTDP
        inh = p.get("inhibitory")
        if isinstance(inh, dict):
            cfg.plasticity.inhibitory.enabled = bool(inh.get("enabled", cfg.plasticity.inhibitory.enabled))
            cfg.plasticity.inhibitory.target_hz = float(inh.get("target_hz", cfg.plasticity.inhibitory.target_hz))
            cfg.plasticity.inhibitory.lr = float(inh.get("lr", cfg.plasticity.inhibitory.lr))
            cfg.plasticity.inhibitory.ema_tau_s = float(inh.get("ema_tau_s", cfg.plasticity.inhibitory.ema_tau_s))

    cfg.patient = patient if isinstance(patient, dict) else None
    cfg.severity = float(severity) if severity is not None else None

    # Parse Set 9 neuromodulator schema explicitly ([run.neuromod])
    if isinstance(run_data, dict) and isinstance(run_data.get("neuromod"), dict):
        cfg.neuromod = NeuromodConfig.from_dict(run_data.get("neuromod", {}))

    # Parse Set 8 plasticity schema explicitly ([run.plasticity])
    if isinstance(run_data, dict) and isinstance(run_data.get("plasticity"), dict):
        cfg.plasticity = PlasticityConfig.from_dict(run_data.get("plasticity", {}))

    # Parse Set 10 HPA axis schema explicitly ([run.hpa])
    if isinstance(run_data, dict) and isinstance(run_data.get("hpa"), dict):
        cfg.hpa = HPAConfig.from_dict(run_data.get("hpa", {}))

    # Parse Set 11 index schema explicitly ([run.index])
    if isinstance(run_data, dict) and isinstance(run_data.get("index"), dict):
        cfg.index = IndexConfig.from_dict(run_data.get("index", {}))

    # Parse Set 12 treatment schema explicitly ([run.treatment])
    if isinstance(run_data, dict) and isinstance(run_data.get("treatment"), dict):
        cfg.treatment = TreatmentConfig.from_dict(run_data.get("treatment", {}))

    # Parse Set 8 plasticity schema explicitly ([run.plasticity])
    if isinstance(run_data, dict) and isinstance(run_data.get("plasticity"), dict):
        cfg.plasticity = PlasticityConfig.from_dict(run_data.get("plasticity", {}))

    # Parse Set 10 HPA axis schema explicitly ([run.hpa])
    if isinstance(run_data, dict) and isinstance(run_data.get("hpa"), dict):
        cfg.hpa = HPAConfig.from_dict(run_data.get("hpa", {}))

    # Parse Set 11 index schema explicitly ([run.index])
    if isinstance(run_data, dict) and isinstance(run_data.get("index"), dict):
        cfg.index = IndexConfig.from_dict(run_data.get("index", {}))

    # Parse Set 10 HPA axis schema explicitly ([run.hpa])
    if isinstance(run_data, dict) and isinstance(run_data.get("hpa"), dict):
        cfg.hpa = HPAConfig.from_dict(run_data.get("hpa", {}))

    # Parse Set 11 index schema explicitly ([run.index])
    if isinstance(run_data, dict) and isinstance(run_data.get("index"), dict):
        cfg.index = IndexConfig.from_dict(run_data.get("index", {}))

    # Parse Set 8 plasticity schema explicitly ([run.plasticity])
    if isinstance(run_data, dict) and isinstance(run_data.get("plasticity"), dict):
        cfg.plasticity = PlasticityConfig.from_dict(run_data.get("plasticity", {}))

    # Parse Set 10 HPA axis schema explicitly ([run.hpa])
    if isinstance(run_data, dict) and isinstance(run_data.get("hpa"), dict):
        cfg.hpa = HPAConfig.from_dict(run_data.get("hpa", {}))

    # Parse Set 11 index schema explicitly ([run.index])
    if isinstance(run_data, dict) and isinstance(run_data.get("index"), dict):
        cfg.index = IndexConfig.from_dict(run_data.get("index", {}))

    # Parse Set 2 synapse kinetics (top-level [synapses] or [run.synapses])
    syn_d = None
    if isinstance(data, dict):
        syn_d = data.get('synapses')
        if syn_d is None and isinstance(run_data, dict):
            syn_d = run_data.get('synapses')
    if syn_d is not None:
        cfg.synapses = SynapsesConfig.from_dict(syn_d)
    else:
        # Backwards-compat: map legacy run.synapse_params decay constants into new schema when present
        sp = cfg.synapse_params if isinstance(cfg.synapse_params, dict) else None
        if sp is not None:
            try:
                if 'tau_ampa' in sp:
                    cfg.synapses.ampa.tau_decay_s = float(sp.get('tau_ampa', cfg.synapses.ampa.tau_decay_s))
                if 'tau_gaba' in sp:
                    cfg.synapses.gaba.tau_decay_s = float(sp.get('tau_gaba', cfg.synapses.gaba.tau_decay_s))
                if 'tau_nmda' in sp:
                    cfg.synapses.nmda.tau_decay_s = float(sp.get('tau_nmda', cfg.synapses.nmda.tau_decay_s))
            except Exception:
                pass

    
    # Parse Set 9 neuromodulator schema explicitly (nested)
    if isinstance(run_data, dict) and isinstance(run_data.get("neuromod"), dict):
        cfg.neuromod = NeuromodConfig.from_dict(run_data.get("neuromod", {}))

# Parse Set 3 background OU noise config ([run.bg_ou])
    bg_d = None
    if isinstance(run_data, dict):
        bg_d = run_data.get("bg_ou")
    if isinstance(bg_d, dict):
        cfg.bg_ou = BackgroundOUConfig.from_dict(bg_d)

    # Parse Set 4 subtype config ([run.subtypes])
    st_d = None
    if isinstance(run_data, dict):
        st_d = run_data.get("subtypes")
    if isinstance(st_d, dict):
        cfg.subtypes = SubtypesConfig.from_dict(st_d)

    # Parse Set 13 cell-type taxonomy config ([run.cell_types])
    ct_d = None
    if isinstance(run_data, dict):
        ct_d = run_data.get("cell_types")
    if isinstance(ct_d, dict):
        cfg.cell_types = CellTypesConfig.from_dict(ct_d)

    # Parse Set 13 cell-type taxonomy config ([run.cell_types])
    ct_d = None
    if isinstance(run_data, dict):
        ct_d = run_data.get("cell_types")
    if isinstance(ct_d, dict):
        cfg.cell_types = CellTypesConfig.from_dict(ct_d)


    # Parse Set 5 two-compartment model config ([run.two_compartment])
    tc_d = None
    if isinstance(run_data, dict):
        tc_d = run_data.get("two_compartment")
    if isinstance(tc_d, dict):
        cfg.two_compartment = TwoCompartmentConfig.from_dict(tc_d)

    # Parse Set 5 synapse routing config ([run.synapse_routing])
    sr_d = None
    if isinstance(run_data, dict):
        sr_d = run_data.get("synapse_routing")
    if isinstance(sr_d, dict):
        cfg.synapse_routing = SynapseRoutingConfig.from_dict(sr_d)

    # Parse Set 7 connectome ingestion config ([run.connectome])
    c_d = None
    if isinstance(run_data, dict):
        c_d = run_data.get("connectome")
    if isinstance(c_d, dict):
        cfg.connectome = ConnectomeConfig.from_dict(c_d)

    # Normalize optional path-like fields
    try:
        if cfg.connectome_path is not None and str(cfg.connectome_path).strip().lower() in {"", "none", "null"}:
            cfg.connectome_path = None
    except Exception:
        cfg.connectome_path = None

    # Backwards-compat: if legacy connectome_path is set but new connectome.path is not,
    # mirror it into cfg.connectome.
    try:
        if cfg.connectome_path is not None and cfg.connectome.path is None:
            cfg.connectome.path = str(cfg.connectome_path)
    except Exception:
        pass

    return cfg

def load_config(path: str | Path) -> RunConfig:
    """Load RunConfig from TOML/JSON/YAML.

    - TOML uses stdlib tomllib on Python 3.11+, and tomli fallback on 3.10.
    - YAML requires the optional extra: `pip install brain-sim[config]`.

    Special values:
      - path='default' loads the built-in packaged config.
    """
    if isinstance(path, str) and path.lower() in {"default", "builtin:default"}:
        return load_default_config()

    p = Path(path)
    if not p.exists():
        # Common docs path when installed via pip (configs/ is not present on disk)
        # Normalize slashes so Windows-style "configs\default.toml" can be recognized.
        sp = str(path).replace('\\', '/')
        if sp.endswith("configs/default.toml"):
            return load_default_config()
        raise FileNotFoundError(str(p))

    text = p.read_text(encoding="utf-8")
    suffix = p.suffix.lower()

    data: dict
    if suffix == ".json":
        data = json.loads(text)
    elif suffix == ".toml":
        data = tomllib.loads(text)
    elif suffix in {".yaml", ".yml"}:
        y = _maybe_load_yaml(text)
        if y is None:
            raise RuntimeError("YAML config requires pyyaml (install brain-sim[config])")
        data = y
    else:
        # best effort
        try:
            data = tomllib.loads(text)
        except Exception:
            try:
                y = _maybe_load_yaml(text)
                if y is not None:
                    data = y
                else:
                    data = json.loads(text)
            except Exception:
                data = json.loads(text)

    patient = data.get("patient") if isinstance(data, dict) else None

    run_data: dict = data
    if isinstance(data, dict) and "run" in data and isinstance(data["run"], dict):
        run_data = data["run"]

    severity = None
    if isinstance(run_data, dict) and "severity" in run_data:
        severity = run_data.get("severity")
    elif isinstance(data, dict) and "severity" in data:
        severity = data.get("severity")

    cfg = RunConfig()
    if isinstance(run_data, dict):
        for k, v in run_data.items():
            # Complex nested schemas are parsed explicitly below
            if k in {"synapses", "bg_ou", "subtypes", "two_compartment", "synapse_routing", "connectome", "plasticity", "neuromod", "hpa", "index", "treatment"}:
                continue
            if hasattr(cfg, k):
                setattr(cfg, k, v)

    cfg.patient = patient if isinstance(patient, dict) else None
    cfg.severity = float(severity) if severity is not None else None

    # Parse Set 9 neuromodulator schema explicitly ([run.neuromod])
    if isinstance(run_data, dict) and isinstance(run_data.get("neuromod"), dict):
        cfg.neuromod = NeuromodConfig.from_dict(run_data.get("neuromod", {}))

    # Parse Set 8 plasticity schema explicitly ([run.plasticity])
    if isinstance(run_data, dict) and isinstance(run_data.get("plasticity"), dict):
        cfg.plasticity = PlasticityConfig.from_dict(run_data.get("plasticity", {}))

    # Parse Set 10 HPA axis schema explicitly ([run.hpa])
    if isinstance(run_data, dict) and isinstance(run_data.get("hpa"), dict):
        cfg.hpa = HPAConfig.from_dict(run_data.get("hpa", {}))

    # Parse Set 11 index schema explicitly ([run.index])
    if isinstance(run_data, dict) and isinstance(run_data.get("index"), dict):
        cfg.index = IndexConfig.from_dict(run_data.get("index", {}))

    # Parse Set 12 treatment schema explicitly ([run.treatment])
    if isinstance(run_data, dict) and isinstance(run_data.get("treatment"), dict):
        cfg.treatment = TreatmentConfig.from_dict(run_data.get("treatment", {}))

    # Parse Set 2 synapse kinetics (top-level [synapses] or [run.synapses])
    syn_d = None
    if isinstance(data, dict):
        syn_d = data.get('synapses')
        if syn_d is None and isinstance(run_data, dict):
            syn_d = run_data.get('synapses')
    if syn_d is not None:
        cfg.synapses = SynapsesConfig.from_dict(syn_d)
    else:
        # Backwards-compat: map legacy run.synapse_params decay constants into new schema when present
        sp = cfg.synapse_params if isinstance(cfg.synapse_params, dict) else None
        if sp is not None:
            try:
                if 'tau_ampa' in sp:
                    cfg.synapses.ampa.tau_decay_s = float(sp.get('tau_ampa', cfg.synapses.ampa.tau_decay_s))
                if 'tau_gaba' in sp:
                    cfg.synapses.gaba.tau_decay_s = float(sp.get('tau_gaba', cfg.synapses.gaba.tau_decay_s))
                if 'tau_nmda' in sp:
                    cfg.synapses.nmda.tau_decay_s = float(sp.get('tau_nmda', cfg.synapses.nmda.tau_decay_s))
            except Exception:
                pass

    # Parse Set 3 background OU noise config ([run.bg_ou])
    bg_d = None
    if isinstance(run_data, dict):
        bg_d = run_data.get("bg_ou")
    if isinstance(bg_d, dict):
        cfg.bg_ou = BackgroundOUConfig.from_dict(bg_d)

    # Parse Set 4 subtype config ([run.subtypes])
    st_d = None
    if isinstance(run_data, dict):
        st_d = run_data.get("subtypes")
    if isinstance(st_d, dict):
        cfg.subtypes = SubtypesConfig.from_dict(st_d)


    # Parse Set 5 two-compartment model config ([run.two_compartment])
    tc_d = None
    if isinstance(run_data, dict):
        tc_d = run_data.get("two_compartment")
    if isinstance(tc_d, dict):
        cfg.two_compartment = TwoCompartmentConfig.from_dict(tc_d)

    # Parse Set 5 synapse routing config ([run.synapse_routing])
    sr_d = None
    if isinstance(run_data, dict):
        sr_d = run_data.get("synapse_routing")
    if isinstance(sr_d, dict):
        cfg.synapse_routing = SynapseRoutingConfig.from_dict(sr_d)

    # Parse Set 7 connectome ingestion config ([run.connectome])
    cc_d = None
    if isinstance(run_data, dict):
        cc_d = run_data.get("connectome")
    if isinstance(cc_d, dict):
        cfg.connectome = ConnectomeConfig.from_dict(cc_d)

    # Normalize optional path-like fields
    try:
        if cfg.connectome_path is not None and str(cfg.connectome_path).strip().lower() in {"", "none", "null"}:
            cfg.connectome_path = None
    except Exception:
        cfg.connectome_path = None

    # Backwards-compat: if legacy connectome_path is set but new connectome.path is not,
    # mirror it into cfg.connectome.
    try:
        if cfg.connectome_path is not None and cfg.connectome.path is None:
            cfg.connectome.path = str(cfg.connectome_path)
    except Exception:
        pass

    return cfg