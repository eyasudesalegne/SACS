from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, List, Tuple

from .config import (
    RunConfig,
    SynapsesConfig,
    BackgroundOUConfig,
    SubtypesConfig,
    TwoCompartmentConfig,
    SynapseRoutingConfig,
    ConnectomeConfig,
)

# -----------------------------------------------------------------------------
# Validation bounds (Units policy v1)
# -----------------------------------------------------------------------------

# Time step bounds (seconds)
DT_MIN_S: float = 1e-5   # 10 µs
DT_MAX_S: float = 1e-2   # 10 ms

# Generic time-constant bounds (seconds)
TAU_MIN_S: float = 1e-5
TAU_MAX_S: float = 10.0


def _is_number(x: Any) -> bool:
    try:
        float(x)
        return True
    except Exception:
        return False


def _to_jsonable(obj: Any) -> Any:
    """Convert config dataclasses into a JSON-serializable structure.

    This is used for deterministic hashing (config_hash). It must not perform I/O.
    """

    if is_dataclass(obj):
        return {k: _to_jsonable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    # Best-effort fallback for other types
    try:
        return float(obj)
    except Exception:
        return str(obj)


def compute_config_hash(cfg: RunConfig) -> str:
    """Compute a deterministic hash of the effective RunConfig.

    The hash is SHA-256 over a canonical JSON serialization (sorted keys).
    """

    payload = _to_jsonable(cfg)
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def validate_run_config(cfg: RunConfig) -> Tuple[List[str], List[str]]:
    """Validate RunConfig values for dimensional sanity and safe ranges.

    Returns:
        errors: list of human-readable error strings (fatal)
        warnings: list of human-readable warning strings (non-fatal)

    Deterministic, no I/O.
    """

    errors: List[str] = []
    warnings: List[str] = []

    def err(msg: str) -> None:
        errors.append(msg)

    def warn(msg: str) -> None:
        warnings.append(msg)

    # --- Core run parameters ---
    if not _is_number(cfg.dt):
        err("run.dt must be a number (seconds)")
    else:
        dt = float(cfg.dt)
        if dt <= 0:
            err("run.dt must be > 0 (seconds)")
        if dt < DT_MIN_S or dt > DT_MAX_S:
            err(f"run.dt={dt} s outside safe range [{DT_MIN_S}, {DT_MAX_S}] s")

    if not _is_number(cfg.duration):
        err("run.duration must be a number (seconds)")
    else:
        dur = float(cfg.duration)
        if dur <= 0:
            err("run.duration must be > 0 (seconds)")

    if cfg.seed is not None and not isinstance(cfg.seed, int):
        err("run.seed must be an int or None")

    if not _is_number(cfg.neuron_scale):
        err("run.neuron_scale must be a number")
    else:
        ns = float(cfg.neuron_scale)
        if ns <= 0:
            err("run.neuron_scale must be > 0")
        if ns > 5.0:
            warn(f"run.neuron_scale={ns} is unusually high; simulation may be slow")

    for name in ("max_synapses_per_pre", "max_post_samples"):
        val = getattr(cfg, name, None)
        if not isinstance(val, int) or val <= 0:
            err(f"run.{name} must be a positive int")

    # --- Mode strings ---
    bg_mode = str(cfg.bg_mode or "").strip()
    if bg_mode not in {"conductance_ou", "current_legacy", "off"}:
        err(f"run.bg_mode={bg_mode!r} must be one of: conductance_ou, current_legacy, off")

    neuron_model = str(cfg.neuron_model or "").strip()
    if neuron_model not in {"izhikevich_1c", "two_compartment"}:
        err(f"run.neuron_model={neuron_model!r} must be one of: izhikevich_1c, two_compartment")

    connectome_mode = str(cfg.connectome_mode or "").strip().lower()
    if connectome_mode not in {"builtin_typed", "builtin", "file"}:
        err(f"run.connectome_mode={cfg.connectome_mode!r} must be one of: builtin_typed, builtin, file")
    if connectome_mode == "file":
        # Legacy path-based ingestion (Set 7 prefers run.connectome.source/path).
        p = str(getattr(cfg, "connectome_path", "") or "").strip()
        if not p:
            err("run.connectome_path must be set when run.connectome_mode='file'")

    # --- Physiology time scaling ---
    if not _is_number(cfg.physiology_time_scale):
        err("run.physiology_time_scale must be a number")
    else:
        pts = float(cfg.physiology_time_scale)
        if pts <= 0:
            err("run.physiology_time_scale must be > 0")
        if pts > 100:
            warn(f"run.physiology_time_scale={pts} is very large; slow subsystems may evolve too fast")

    # --- Nested configs ---
    _validate_synapses(cfg.synapses, err, warn)
    _validate_bg_ou(cfg.bg_ou, err, warn)
    _validate_subtypes(cfg.subtypes, err, warn)
    _validate_two_compartment(cfg.two_compartment, err, warn)
    _validate_synapse_routing(cfg.synapse_routing, err, warn)
    _validate_connectome(cfg.connectome, err, warn)

    # --- legacy synapse_params dict (if present) ---
    if isinstance(cfg.synapse_params, dict):
        sp = cfg.synapse_params
        for k in ("tau_ampa", "tau_nmda", "tau_gaba"):
            if k in sp:
                if not _is_number(sp[k]):
                    err(f"run.synapse_params.{k} must be a number (seconds)")
                else:
                    v = float(sp[k])
                    if v <= 0:
                        err(f"run.synapse_params.{k} must be > 0")
                    if v > TAU_MAX_S:
                        warn(f"run.synapse_params.{k}={v} s is unusually large")

        for k in ("A_plus", "A_minus"):
            if k in sp and _is_number(sp[k]):
                if float(sp[k]) < 0:
                    err(f"run.synapse_params.{k} must be >= 0")
        if "w_max" in sp and _is_number(sp["w_max"]):
            if float(sp["w_max"]) <= 0:
                err("run.synapse_params.w_max must be > 0")

    # --- probabilities in external drive sections (if present) ---
    # (External drives are amplitudes in model units; we do not range-check their sign.)

    return errors, warnings


def _validate_synapses(cfg: SynapsesConfig, err, warn) -> None:
    for name, rc in (("ampa", cfg.ampa), ("gaba", cfg.gaba), ("nmda", cfg.nmda)):
        for field in ("tau_rise_s", "tau_decay_s"):
            v = getattr(rc, field, None)
            if not _is_number(v):
                err(f"synapses.{name}.{field} must be a number (seconds)")
                continue
            vf = float(v)
            if vf <= 0:
                err(f"synapses.{name}.{field} must be > 0")
            if vf < TAU_MIN_S or vf > TAU_MAX_S:
                warn(f"synapses.{name}.{field}={vf} s outside typical range [{TAU_MIN_S}, {TAU_MAX_S}] s")
        # rise should usually be smaller than decay
        try:
            if float(rc.tau_rise_s) >= float(rc.tau_decay_s):
                warn(f"synapses.{name}.tau_rise_s >= tau_decay_s (unusual; waveform may look non-physiological)")
        except Exception:
            pass

    # NMDA Mg block
    if hasattr(cfg.nmda, "mg_mM"):
        if not _is_number(cfg.nmda.mg_mM):
            err("synapses.nmda.mg_mM must be a number (mM)")
        else:
            mg = float(cfg.nmda.mg_mM)
            if mg < 0:
                err("synapses.nmda.mg_mM must be >= 0")
            if mg > 5.0:
                warn(f"synapses.nmda.mg_mM={mg} mM is unusually high")

    # Optional saturation caps
    if cfg.saturation.enabled:
        for k in ("g_max_ampa", "g_max_nmda", "g_max_gaba"):
            v = getattr(cfg.saturation, k, None)
            if not _is_number(v):
                err(f"synapses.saturation.{k} must be a number")
            else:
                if float(v) <= 0:
                    err(f"synapses.saturation.{k} must be > 0 when saturation is enabled")


def _validate_bg_ou(cfg: BackgroundOUConfig, err, warn) -> None:
    for k in ("tau_E_s", "tau_I_s"):
        v = getattr(cfg, k, None)
        if not _is_number(v):
            err(f"run.bg_ou.{k} must be a number (seconds)")
        else:
            vf = float(v)
            if vf <= 0:
                err(f"run.bg_ou.{k} must be > 0")
            if vf > TAU_MAX_S:
                warn(f"run.bg_ou.{k}={vf} s is unusually large")

    for k in ("sigma_E", "sigma_I"):
        v = getattr(cfg, k, None)
        if not _is_number(v):
            err(f"run.bg_ou.{k} must be a number")
        else:
            vf = float(v)
            if vf < 0:
                err(f"run.bg_ou.{k} must be >= 0")

    # corr_frac
    if not _is_number(cfg.corr_frac):
        err("run.bg_ou.corr_frac must be a number in [0,1]")
    else:
        cf = float(cfg.corr_frac)
        if cf < 0 or cf > 1:
            err(f"run.bg_ou.corr_frac={cf} outside [0,1]")


def _validate_subtypes(cfg: SubtypesConfig, err, warn) -> None:
    # mapping
    if not isinstance(cfg.mapping, dict) or not cfg.mapping:
        err("run.subtypes.mapping must be a dict mapping {E,I} -> subtype name")
    else:
        if "E" not in cfg.mapping or "I" not in cfg.mapping:
            warn("run.subtypes.mapping should include keys 'E' and 'I'")

    # params
    if not isinstance(cfg.params, dict) or not cfg.params:
        err("run.subtypes.params must be a dict of subtype parameters")
        return

    for name, p in cfg.params.items():
        # min_isi_ms, abs_refractory_ms >=0
        for k in ("min_isi_ms", "abs_refractory_ms"):
            v = getattr(p, k, None)
            if not _is_number(v):
                err(f"run.subtypes.params.{name}.{k} must be a number (ms)")
            else:
                if float(v) < 0:
                    err(f"run.subtypes.params.{name}.{k} must be >= 0")
        # na_inact_tau_ms >0
        v = getattr(p, "na_inact_tau_ms", None)
        if not _is_number(v):
            err(f"run.subtypes.params.{name}.na_inact_tau_ms must be a number (ms)")
        else:
            if float(v) <= 0:
                err(f"run.subtypes.params.{name}.na_inact_tau_ms must be > 0")

        # na_min in [0,1]
        v = getattr(p, "na_min", None)
        if v is not None and _is_number(v):
            vf = float(v)
            if vf < 0 or vf > 1:
                err(f"run.subtypes.params.{name}.na_min must be in [0,1]")


def _validate_two_compartment(cfg: TwoCompartmentConfig, err, warn) -> None:
    if not _is_number(cfg.dend_tau_s):
        err("run.two_compartment.dend_tau_s must be a number (seconds)")
    else:
        v = float(cfg.dend_tau_s)
        if v <= 0:
            err("run.two_compartment.dend_tau_s must be > 0")
        if v > TAU_MAX_S:
            warn(f"run.two_compartment.dend_tau_s={v} s is unusually large")

    if not _is_number(cfg.coupling_g):
        err("run.two_compartment.coupling_g must be a number")
    else:
        v = float(cfg.coupling_g)
        if v < 0:
            err("run.two_compartment.coupling_g must be >= 0")

    # nmda_nonlinearity
    nln = cfg.nmda_nonlinearity
    if not _is_number(nln.slope_mV):
        err("run.two_compartment.nmda_nonlinearity.slope_mV must be a number")
    else:
        if float(nln.slope_mV) == 0:
            err("run.two_compartment.nmda_nonlinearity.slope_mV must be non-zero")


def _validate_synapse_routing(cfg: SynapseRoutingConfig, err, warn) -> None:
    if str(cfg.ampa_target) not in {"soma", "dend"}:
        err("run.synapse_routing.ampa_target must be 'soma' or 'dend'")
    if str(cfg.nmda_target) not in {"soma", "dend"}:
        err("run.synapse_routing.nmda_target must be 'soma' or 'dend'")

    if not _is_number(cfg.gaba_soma_frac):
        err("run.synapse_routing.gaba_soma_frac must be a number in [0,1]")
    else:
        v = float(cfg.gaba_soma_frac)
        if v < 0 or v > 1:
            err(f"run.synapse_routing.gaba_soma_frac={v} outside [0,1]")


def _validate_connectome(cfg: ConnectomeConfig, err, warn) -> None:
    source = str(cfg.source or "").strip().lower()
    if source not in {"builtin", "file"}:
        err("run.connectome.source must be one of: builtin, file")

    if source == "file":
        # path must be non-empty
        if cfg.path is None or str(cfg.path).strip() == "":
            err("run.connectome.path must be set when run.connectome.source='file'")

    # Velocity parameters
    for k in ("conduction_velocity_mps_mean", "conduction_velocity_mps_std"):
        v = getattr(cfg, k, None)
        if not _is_number(v):
            err(f"run.connectome.{k} must be a number")
        else:
            vf = float(v)
            if k.endswith("_mean") and vf <= 0:
                err(f"run.connectome.{k} must be > 0")
            if k.endswith("_std") and vf < 0:
                err(f"run.connectome.{k} must be >= 0")

    for k in ("conduction_velocity_mps_clip_min", "conduction_velocity_mps_clip_max"):
        v = getattr(cfg, k, None)
        if not _is_number(v):
            err(f"run.connectome.{k} must be a number")
    try:
        vmin = float(cfg.conduction_velocity_mps_clip_min)
        vmax = float(cfg.conduction_velocity_mps_clip_max)
        if vmin <= 0:
            err("run.connectome.conduction_velocity_mps_clip.min must be > 0")
        if vmax <= vmin:
            err("run.connectome.conduction_velocity_mps_clip.max must be > min")
    except Exception:
        pass

    for k in ("delay_ms_clip_min", "delay_ms_clip_max"):
        v = getattr(cfg, k, None)
        if not _is_number(v):
            err(f"run.connectome.{k} must be a number")
    try:
        dmin = float(cfg.delay_ms_clip_min)
        dmax = float(cfg.delay_ms_clip_max)
        if dmin <= 0:
            err("run.connectome.delay_ms_clip.min must be > 0")
        if dmax <= dmin:
            err("run.connectome.delay_ms_clip.max must be > min")
        if dmax > 200:
            warn("run.connectome.delay_ms_clip.max is unusually large; delays may be non-physiological")
    except Exception:
        pass
