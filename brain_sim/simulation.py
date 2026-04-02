from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .connectome_schema import ConnectomeEdge, is_inhibitory_synapse
from .config import (
    SynapsesConfig,
    BackgroundOUConfig,
    SubtypesConfig,
    NeuromodConfig,  # Set 9
    HPAConfig,  # Set 10
    IndexConfig,  # Set 11
    TreatmentConfig,  # Set 12
    CellTypesConfig,  # Set 13
    TwoCompartmentConfig,
    SynapseRoutingConfig,
    ConnectomeConfig,
)
from .connectome_data import get_builtin_typed_connectome
from .connectome_loader import (
    load_connectome,
    ConductionVelocityParams,
    VelocityClip,
    DelayClip,
)
from .logger import (
    log_average_synaptic_weight,
    log_neuromodulator_update,
    log_region_added,
    log_simulation_step,
    log_spike_count,
    log_synapse_created,
    logger,
)
from .neuromodulator import Neuromodulator
from .plasticity import PlasticityController, PlasticityConfig
from .treatments import TreatmentManager
from .region import BrainRegion, NeuronSubclass
from .synapse_matrix import SynapseMatrix, SynapseParams
from .validate_connectome import validate_typed_connectome
from .params.priors import resolve_priors
from .science.cell_params import sample_izh_params
from .science.schema import (
    write_science_meta,
    write_model_version,
    write_neuromod_model,
    write_neuromod_saturation_report,
    write_anxiety_index_model,
    write_anxiety_index_uncertainty,
    SCIENCE_META_SCHEMA_VERSION,
    MODEL_VERSION_SCHEMA_VERSION,
    PRIORS_USED_SCHEMA_VERSION,
    PARAMS_RESOLVED_SCHEMA_VERSION,
    CELL_PARAMS_SCHEMA_VERSION,
    SPATIAL_SAMPLING_SCHEMA_VERSION,
    STRESS_MODEL_SCHEMA_VERSION,
    NEUROMOD_MODEL_SCHEMA_VERSION,
    NEUROMOD_SATURATION_REPORT_SCHEMA_VERSION,
    ANXIETY_INDEX_MODEL_SCHEMA_VERSION,
    ANXIETY_INDEX_UNCERTAINTY_SCHEMA_VERSION,
    ANXIETY_INDEX_COMPONENTS_SCHEMA_VERSION,
)

# =========================
# Defaults
# =========================
# Cross-cutting "magic numbers" are now resolved from documented priors.
DELAY = {"min_ms": 1.0, "max_ms": 50.0, "jitter_std_ms": 10.0}

EXTERNAL_DRIVES = {
    "LA_E": 0.02,
    "mPFC_E": 0.01,
    "BLA_E": 0.05,
    "DG_E": 0.03,
}

REGION_MNI_COORDS = {
    "LA": [-25, -5, -15],
    "BLA": [-30, -6, -20],
    "CeA": [-20, -4, -10],
    "DLPFC": [-40, 30, 30],
    "vmPFC": [0, 50, -10],
    "OFC": [25, 30, -15],
    "mPFC": [0, 50, 20],
    "dACC": [0, 20, 35],
    "rACC": [0, 40, 10],
    "DG": [-20, -40, -10],
    "CA3": [-30, -30, -10],
    "CA1": [-35, -25, -15],
    "CA2": [-32, -27, -12],
    "Subiculum": [-25, -35, -20],
    "AI": [32, 20, 0],
    "PI": [38, -10, 10],
    "dPAG": [0, -30, -20],
    "lPAG": [5, -32, -18],
    "vlPAG": [-5, -28, -22],
    "aBNST": [0, 0, -5],
    "pBNST": [0, -10, -5],
}


@dataclass
class NodeRef:
    key: str
    region_name: str
    pop_kind: str  # "E" or "I"
    region: BrainRegion
    pop: NeuronSubclass
    global_offset: int


@dataclass
class SynapseBlock:
    src: NodeRef
    tgt: NodeRef
    matrix: SynapseMatrix
    # Multiplicative gain on effective weight delivery (severity/treatments can modulate connectivity without overwriting w).
    gain: float = 1.0

    # Per-block STDP scale (0 disables plasticity for this block without affecting transmission).
    plasticity_scale: float = 1.0


class SimulationWithAnalytics:
    """Production-oriented circuit simulator.

    Phase coverage
    --------------
    Phase 1 (correctness): fixed packaging/imports, functional transmission.
    Phase 2 (scalability): vectorized sparse synapses (CSR/CSC), event ring buffers.
    Phase 3 (realism): conductance-based synapses, STDP + homeostatic scaling,
                       and multi-population (E/I) modeling *within* anatomical regions.
    """

    def __init__(
        self,
        dt: float = 0.001,
        duration: float = 10.0,
        plasticity_enabled: bool = True,
        # Set 8: safety toggle. Default OFF in GUI.
        learning_mode: bool = False,
        plasticity: PlasticityConfig | None = None,
        log_every_steps: int = 200,
        record_weights_every_steps: int = 200,
        physiology_time_scale: float = 1.0,
        neuromod: NeuromodConfig | None = None,
        hpa: HPAConfig | None = None,  # Set 10: structured HPA axis
        index: IndexConfig | None = None,  # Set 11: non-clinical index mapping

        # Set 12: treatment framework (dose schedules + PK/PD + therapy sessions)
        treatment: TreatmentConfig | None = None,

        # Set 13: biological cell-type taxonomy (optional)
        cell_types: CellTypesConfig | None = None,
	        # Set 3: background noise configuration (passed down to NeuronSubclass)
	        bg_mode: str = "conductance_ou",
	        bg_ou: Optional[BackgroundOUConfig] = None,
        subtypes_cfg: Optional[SubtypesConfig] = None,
        baseline_bias_exc: float = 8.0,
        baseline_bias_inh: float = 4.0,
        seed: int | None = 0,
        protocol_name: str | None = None,
        neuron_scale: float = 0.1,
        max_synapses_per_pre: int = 10,
        max_post_samples: int = 80,
        synapse_params: Optional[SynapseParams] = None,
        synapses_cfg: Optional[SynapsesConfig] = None,
        homeo_every_steps: int = 50,
        # Set 5: neuron model selection + compartment routing
        neuron_model: str = "izhikevich_1c",
        two_compartment: Optional[TwoCompartmentConfig] = None,
        synapse_routing: Optional[SynapseRoutingConfig] = None,
        connectome_mode: str = "builtin_typed",
        connectome_path: Optional[str] = None,
	        connectome_cfg: Optional[ConnectomeConfig] = None,
    ):
        if dt <= 0:
            raise ValueError("dt must be > 0")
        if duration <= 0:
            raise ValueError("duration must be > 0")

        self.dt = float(dt)
        self.duration = float(duration)

        # Non-fatal issues recorded for reproducibility (written as run_warnings.json).
        from .run_warnings import RunWarningRecorder

        self._run_warning_recorder = RunWarningRecorder()
        # Baseline tonic bias currents (I_bias) set a resting adult-like baseline.
        # These are *model units*; see diagnostics/treatments for severity modulation.
        self.baseline_bias_exc = float(baseline_bias_exc)
        self.baseline_bias_inh = float(baseline_bias_inh)
        self.steps = int(math.ceil(self.duration / self.dt))

        # Publication/production note:
        # We substep the neuron dynamics internally, but synaptic current aggregation is
        # still applied at the outer timestep. For recommended numerical stability,
        # prefer dt <= 1–2ms.
        if self.dt > 0.002:
            logger.warning(
                "dt=%.4fs (>2ms). Neuron dynamics are substepped, but synaptic aggregation "
                "is still applied at the outer dt. For stable integration use dt<=0.002s.",
                self.dt,
            )

        self.plasticity_enabled = bool(plasticity_enabled)
        # Learning experiments mode: if False, no weight updates occur.
        self.learning_mode = bool(learning_mode)
        self.learning_enabled = bool(self.plasticity_enabled and self.learning_mode)
        self.plasticity_ctl = PlasticityController(plasticity or PlasticityConfig())
        self.log_every_steps = int(log_every_steps)
        self.record_weights_every_steps = int(record_weights_every_steps)
        self.homeo_every_steps = int(homeo_every_steps)

        # Set 3: background noise configuration (passed down to NeuronSubclass)
        self.bg_mode = str(bg_mode)
        self.bg_ou = bg_ou if bg_ou is not None else BackgroundOUConfig()

        # Set 4: subtype mapping/parameters (passed down to NeuronSubclass)
        self.subtypes_cfg = subtypes_cfg if subtypes_cfg is not None else SubtypesConfig()

        # Set 5: neuron model selection + routing config (passed down to populations/synapses)
        self.neuron_model = str(neuron_model)
        self.two_compartment = two_compartment if two_compartment is not None else TwoCompartmentConfig()
        self.synapse_routing = synapse_routing if synapse_routing is not None else SynapseRoutingConfig()

        self.seed = int(seed) if seed is not None else None
        # Prefer a per-simulation Generator for reproducibility and thread-safety.
        self.rng = np.random.default_rng(self.seed)

        # -------------------------
        # Set 8: phasic gate state (cheap first-pass, deterministic)
        # -------------------------
        self._phasic_gate = 0.0
        self._phasic_refractory_s = 0.0
        # Conservative defaults; exposed via plasticity_model.json for transparency.
        self._phasic_cfg = {
            "enabled": True,
            "drive": "amyg_rate_hz",
            "threshold_hz": 12.0,
            "amp": 0.35,
            "tau_ms": 250.0,
            "refractory_ms": 500.0,
        }
        self._gate_semantics = "stress_gate"
        self._plasticity_sanity_warnings: List[str] = []

        # -------------------------
        # Magic number policy: resolve documented priors
        # -------------------------
        self._priors_resolved, self._priors_used = resolve_priors(rng=self.rng, overrides=None)

        self.neuron_scale = float(neuron_scale)
        self.max_synapses_per_pre = int(max_synapses_per_pre)
        self.max_post_samples = int(max_post_samples)

        self.conduction_velocity = float(self._priors_resolved.get("connectome.conduction_velocity_mps", 50.0))
        self.lambda_dist = float(self._priors_resolved.get("connectome.lambda_dist_mm", 30.0))
        self.p_base_default = float(self._priors_resolved.get("connectome.p_long_range", 0.10))

        self.neuromod_cfg = neuromod if neuromod is not None else NeuromodConfig()
        self.hpa_cfg = hpa if hpa is not None else HPAConfig()
        self.index_cfg = index if index is not None else IndexConfig()
        self.treatment_cfg = treatment if treatment is not None else TreatmentConfig()
        self.cell_types_cfg = cell_types if cell_types is not None else CellTypesConfig()
        self.neuromodulators = Neuromodulator(
            self.dt,
            self.duration,
            rng=self.rng,
            noise_std=float(self.neuromod_cfg.noise_std),
            sources={
                "DA": str(self.neuromod_cfg.sources.get("DA", "VTA")),
                "NE": str(self.neuromod_cfg.sources.get("NE", "LC")),
                "5-HT": str(self.neuromod_cfg.sources.get("5HT", "DRN")),
            },
            release_gain={
                "DA": float(self.neuromod_cfg.release_gain.get("DA", 0.0)),
                "NE": float(self.neuromod_cfg.release_gain.get("NE", 0.0)),
                "5-HT": float(self.neuromod_cfg.release_gain.get("5HT", 0.0)),
            },
            uptake_rates={
                "DA": float(self.neuromod_cfg.uptake_rates.get("DA", 0.1)),
                "NE": float(self.neuromod_cfg.uptake_rates.get("NE", 0.1)),
                "5-HT": float(self.neuromod_cfg.uptake_rates.get("5HT", 0.1)),
            },
            receptor_densities=dict(self.neuromod_cfg.receptor_densities),
            hpa_config={
                "enabled": bool(self.hpa_cfg.enabled),
                "hpa_substep_s": float(self.hpa_cfg.hpa_substep_s),
                "circadian": {
                    "base": float(self.hpa_cfg.circadian.base),
                    "amp": float(self.hpa_cfg.circadian.amp),
                    "phase_h": float(self.hpa_cfg.circadian.phase_h),
                },
                "stress_kernel": {
                    "tau_rise_s": float(self.hpa_cfg.stress_kernel.tau_rise_s),
                    "tau_decay_s": float(self.hpa_cfg.stress_kernel.tau_decay_s),
                },
                "params": {
                    "gain": float(self.hpa_cfg.params.gain),
                    "decay": float(self.hpa_cfg.params.decay),
                    "feedback": float(self.hpa_cfg.params.feedback),
                },
            },
            # S4: tonic vs phasic kinetics
            tau_tonic_s=float(getattr(self.neuromod_cfg, "tau_tonic_s", 120.0)),
            tau_phasic_s=float(getattr(self.neuromod_cfg, "tau_phasic_s", 5.0)),
            saturation_eps=float(getattr(self.neuromod_cfg, "saturation_eps", 1e-3)),
            saturation_warn_fraction=float(getattr(self.neuromod_cfg, "saturation_warn_fraction", 0.02)),
        )

        # Update neuromodulators on a slower cadence than spiking for performance.
        # When physiology_time_scale>1, this also acts as an implicit time-compression
        # driver for slow subsystems (HPA/neuromodulator kinetics) without requiring
        # millions of tiny updates.
        self.neuromod_update_interval = 0.05  # simulation seconds (20 Hz)
        self._neuromod_accum_sim = 0.0
        self._neuromod_spike_accum = 0
        self._neuromod_step_accum = 0

        # External drives into neuromodulator concentrations (tonic inputs). Treatments/severity can modify these.
        self.neuromod_external_inputs = {k: np.zeros(self.neuromodulators.N, dtype=float) for k in self.neuromodulators.concentrations.keys() if k != 'Cort'}
        # Set tonic baseline drives so neuromodulators remain near their default 0.2 baseline.
        for _k, _v in self.neuromod_external_inputs.items():
            _v[:] = 0.02

        # Stress proxy scaling/bias (0..1) applied to spiking-derived stress_input.
        self.stress_gain = 1.0
        self.stress_bias = 0.0
        # Stress proxy normalization (Hz). Stress is derived from mean firing rate.
        self.stress_rate_norm_hz = 10.0

        # -------------------------
        # S3: multi-signal stress proxy (Tier A) + optional HPA axis (Tier B)
        # -------------------------
        # External stressor events (optional). Each event: {t_start_s, t_end_s, amplitude}
        self.external_stress_events: list[dict] = []
        try:
            from .science.stress import StressProxyConfig

            self.stress_proxy_cfg = StressProxyConfig()
        except Exception:
            self.stress_proxy_cfg = None
        # Selected tier: "A" (proxy only) or "B" (proxy drives HPA axis / cortisol)
        self.stress_tier = "B" if bool(getattr(self.hpa_cfg, "enabled", False)) else "A"

        # Internal time series buffers for exporting HPA states (Tier B)
        self._hpa_states = {"t": [], "CRH": [], "ACTH": [], "Cort": []}
        # S6: Optional protocol runner (validation scenarios with expected directional outcomes).
        self.protocol_name = protocol_name
        self.protocol: dict | None = None
        self._protocol_outcomes: dict | None = None
        if protocol_name:
            try:
                from .protocols import get_protocol
                proto = get_protocol(str(protocol_name))
            except Exception as e:
                raise ValueError(
                    f"Protocol '{protocol_name}' requested but could not be loaded: {e}"
                ) from e
            self.protocol = proto
            # Protocols drive the external stressor timeline (unitless).
            self.external_stress_events = list(proto.get("events", []))  # type: ignore[list-item]
            # Optional protocol current-injection drives
            try:
                drive_events = list(proto.get("drive_events", []))
                if drive_events:
                    by_target: dict[str, list[dict]] = {}
                    for ev in drive_events:
                        for tgt in list(ev.get("targets", [])):
                            by_target.setdefault(str(tgt), []).append(dict(ev))

                    def _mk_fn(evs: list[dict]):
                        def fn(t: float) -> float:
                            tt = float(t)
                            s = 0.0
                            for e in evs:
                                if tt >= float(e.get("t_start_s", 0.0)) and tt <= float(e.get("t_end_s", 0.0)):
                                    s += float(e.get("amp", 0.0))
                            return float(s)
                        return fn

                    for tgt, evs in by_target.items():
                        self.external_inputs[tgt] = _mk_fn(evs)
            except Exception as e:
                record_warning(rec, 'save_run', 'Failed to write protocol artifacts (optional).', e)


        # Physiological time scaling for slow subsystems (treatments/HPA). 1.0 means real seconds.
        self.physiology_time_scale = float(physiology_time_scale)
        self.external_inputs = dict(EXTERNAL_DRIVES)

        # Circuit containers
        self.regions: Dict[str, BrainRegion] = {}
        self.nodes: Dict[str, NodeRef] = {}
        self.synapse_blocks: List[SynapseBlock] = []

        # Backwards-compatible handle (some old tests expect sim.synapses)
        self.synapses: List[SynapseBlock] = self.synapse_blocks

        # Run-time recording
        self.spikes: List[Tuple[float, int]] = []  # (t, global_gid)
        self.last_step_spike_gids: List[int] = []

        self.metrics = {"t": [], "step": [], "spike_count": [], "mean_weight": []}

        # Additional low-frequency time series for reporting / LLM summaries.
        # Recorded at the same cadence as weight recording so overhead stays small.
        self.records = {
            "t": [],
            "step": [],
            "anxiety_index": [],
            "questionnaire_proxy": [],
            "arousal": [],
            "threat_sensitivity": [],
            "control_efficacy": [],
            "amy_rate_hz": [],
            "pfc_rate_hz": [],
            "bnst_rate_hz": [],
            "stress_proxy": [],
            "cort": [],
            # S4: tonic vs phasic neuromodulator components (unitless proxies)
            "da_tonic": [],
            "da_phasic": [],
            "ne_tonic": [],
            "ne_phasic": [],
            "ht_tonic": [],
            "ht_phasic": [],
            "ne": [],
            "ht": [],
            "mean_weight": [],
            "mean_abs_delta_weight": [],
        }

        self.synapse_params = synapse_params or SynapseParams()

        # Set 2: bi-exponential receptor kinetics + NMDA Mg block + optional saturation
        self.synapses_cfg = synapses_cfg or SynapsesConfig()


        # Load + validate typed connectome (Set 1/7: typed schema + optional file ingestion)
        self.connectome_mode = str(connectome_mode)
        self.connectome_path = str(connectome_path) if connectome_path is not None else None
        self.connectome_cfg = connectome_cfg if connectome_cfg is not None else ConnectomeConfig()
        edges = self._load_typed_connectome(self.connectome_mode, self.connectome_path, self.connectome_cfg)
        self.connectome_edges = list(edges)

        node_keys = {e.pre_region for e in edges} | {e.post_region for e in edges}
        errors, _warnings = validate_typed_connectome(
            edges,
            valid_regions=node_keys,
            delay_ms_clip=(self.connectome_cfg.delay_ms_clip_min, self.connectome_cfg.delay_ms_clip_max),
            emit_logs=True,
        )
        if errors:
            # Deterministic failure: prevent silent Dale violations and malformed schemas.
            msg = 'Connectome validation failed with %d error(s): %s' % (len(errors), '; '.join(errors[:5]))
            raise ValueError(msg)

        self._build_circuit_from_connectome(edges)
        self._build_synapses_from_connectome(edges)
        self._report_initialization()

        # Set 12: optional treatment framework (config-driven). Disabled by default.
        self.treatment_manager = None
        try:
            if getattr(self.treatment_cfg, "name", None):
                tx = self.treatment_cfg
                # Per-drug engagement params (defaults in config)
                te = dict(tx.target_engagement.get(str(tx.name), {})) if isinstance(tx.target_engagement, dict) else {}
                self.treatment_manager = TreatmentManager(
                    self,
                    treatment_name=str(tx.name),
                    schedule=list(tx.schedule or []),
                    pk={"ka": float(tx.pk.ka), "ke": float(tx.pk.ke), "V": float(tx.pk.V)},
                    engagement=te,
                    therapy={
                        "enabled": bool(tx.therapy.enabled),
                        "schedule": list(tx.therapy.schedule or []),
                        "targets": {
                            "pathways": list(tx.therapy.targets.pathways or []),
                            "neuromod_gate_boost": float(tx.therapy.targets.neuromod_gate_boost),
                        },
                    },
                    log_every_steps=int(tx.log_every_steps),
                )
        except Exception as e:
            logger.warning(f"Failed to initialize treatment manager: {e}")

    # -------------------------
    # Build
    # -------------------------

    @staticmethod
    def _parse_node_key(key: str) -> Tuple[str, str]:
        """Return (region_base, pop_kind) where pop_kind in {E, I}."""
        try:
            base, suf = key.rsplit("_", 1)
        except ValueError:
            return key, "E"
        suf = suf.upper()
        if suf not in {"E", "I"}:
            return key, "E"
        return base, suf

    def _assign_cell_subtypes(self, pop: NeuronSubclass, *, region_name: str, pop_kind: str) -> None:
        """Set 13: assign per-neuron subtype labels and apply presets.

        The default behavior (cell_types disabled) is no-op to preserve demo stability.

        For excitatory populations (pop_kind='E'): use RS/IB.
        For inhibitory populations (pop_kind='I'): use PV/SOM/VIP.
        """

        if not bool(getattr(self.cell_types_cfg, "enabled", False)):
            return
        n = int(pop.count)
        if n <= 0:
            return

        rr_all = getattr(self.cell_types_cfg, "subtype_ratios", {}) or {}
        rr = rr_all.get(str(region_name), {}) if isinstance(rr_all, dict) else {}

        if str(pop_kind).upper() == "E":
            keys = ["RS", "IB"]
            default = "RS"
        else:
            keys = ["PV", "SOM", "VIP"]
            default = "PV"

        probs = []
        for k in keys:
            try:
                p = float(rr.get(k, 0.0))
            except Exception:
                p = 0.0
            probs.append(max(0.0, p))

        s = float(sum(probs))
        if s > 1.0:
            probs = [p / s for p in probs]
            s = 1.0
        # Remaining mass goes to default subtype
        labels = np.full(n, default, dtype=object)
        if s > 0.0:
            # Sample into the non-default keys first.
            # We treat the default key's configured ratio as part of the sampling mass.
            choices = keys
            pnorm = np.array(probs, dtype=float)
            if pnorm.sum() > 0:
                pnorm = pnorm / pnorm.sum()
                sampled = self.rng.choice(choices, size=n, replace=True, p=pnorm)
                # Apply only for samples where the configured mass exists.
                labels = sampled.astype(object)

        pop.set_cell_subtypes(labels, overrides=getattr(self.cell_types_cfg, "params", {}) or {})

    def _gaba_soma_frac_from_inhibitory_subtypes(self, pop: NeuronSubclass) -> Optional[float]:
        """Set 13: compute a block-level GABA soma targeting fraction.

        PV -> soma (1.0), SOM -> dendrite (0.0), VIP -> soma (0.7).
        If subtype labels are absent, returns None (use config default).
        """

        if not bool(getattr(self.cell_types_cfg, "enabled", False)):
            return None
        labs = getattr(pop, "subtype_labels", None)
        if labs is None:
            return None
        labs = np.asarray(labs).astype(str)
        if labs.size == 0:
            return None
        pv = float(np.mean(labs == "PV"))
        som = float(np.mean(labs == "SOM"))
        vip = float(np.mean(labs == "VIP"))
        frac = pv * 1.0 + som * 0.0 + vip * 0.7
        return float(np.clip(frac, 0.0, 1.0))

    def _load_typed_connectome(
        self,
        connectome_mode: str,
        connectome_path: Optional[str],
        connectome_cfg: ConnectomeConfig,
    ) -> List[ConnectomeEdge]:
        """Load a typed connectome according to config.

        Priority (Set 7):
          1) if run.connectome.source == 'file' and run.connectome.path is set: load from that file
          2) else if legacy connectome_mode == 'file' and connectome_path is set: load from that file
          3) else: use built-in typed connectome

        Supported file formats: CSV and JSON.
        """

        mode = (connectome_mode or "builtin_typed").strip().lower()
        source = str(getattr(connectome_cfg, "source", "builtin") or "builtin").strip().lower()

        # Build delay derivation policy for tract_length_mm ingestion.
        delay_params = ConductionVelocityParams(
            mean_mps=float(connectome_cfg.conduction_velocity_mps_mean),
            std_mps=float(connectome_cfg.conduction_velocity_mps_std),
            v_clip=VelocityClip(
                min_mps=float(connectome_cfg.conduction_velocity_mps_clip_min),
                max_mps=float(connectome_cfg.conduction_velocity_mps_clip_max),
            ),
            delay_clip=DelayClip(
                min_ms=float(connectome_cfg.delay_ms_clip_min),
                max_ms=float(connectome_cfg.delay_ms_clip_max),
            ),
        )

        if source == "file":
            p = str(getattr(connectome_cfg, "path", "") or "").strip()
            if not p:
                raise ValueError("run.connectome.path must be set when run.connectome.source='file'")
            return load_connectome(p, delay_params=delay_params)

        # Legacy compatibility: allow connectome_mode='file' with connectome_path.
        if mode == "file":
            p = str(connectome_path or "").strip()
            if not p:
                raise ValueError("connectome_mode='file' requires connectome_path")
            return load_connectome(p, delay_params=delay_params)

        if connectome_path not in {None, "", "none"}:
            # Previously reserved; keep a warning to avoid silent confusion.
            logger.warning(
                "connectome_path is unused unless connectome_mode='file' or run.connectome.source='file'; ignoring %r",
                connectome_path,
            )

        if mode in {"builtin_typed", "builtin"}:
            return get_builtin_typed_connectome()

        raise ValueError(
            f"Unsupported connectome_mode={connectome_mode!r}. Supported: builtin_typed, file (legacy)"
        )

    def _build_circuit_from_connectome(self, edges: Sequence[ConnectomeEdge]) -> None:
        # Collect all node keys from typed edges
        node_keys = {e.pre_region for e in edges} | {e.post_region for e in edges}

        # Build regions first
        for node_key in sorted(node_keys):
            base, _ = self._parse_node_key(node_key)
            if base not in self.regions:
                centroid = REGION_MNI_COORDS.get(base, [0, 0, 0])
                region = BrainRegion(base, centroid=centroid)
                self.regions[base] = region
                log_region_added(base, 0)


        # Build populations within regions
        # Set 4: minimal subtype taxonomy (RS/FS)
        subtype_E = str(self.subtypes_cfg.mapping.get("E", "RS"))
        subtype_I = str(self.subtypes_cfg.mapping.get("I", "FS"))
        params_E = self.subtypes_cfg.params.get(subtype_E) or self.subtypes_cfg.params.get("RS")
        params_I = self.subtypes_cfg.params.get(subtype_I) or self.subtypes_cfg.params.get("FS")

        base_params_exc = {
            "a_mean": 0.02,
            "a_std": 0.005,
            "b_mean": 0.2,
            "b_std": 0.05,
            "c_mean": -65,
            "c_std": 2,
            "d_mean": 8,
            "d_std": 2,
            # Legacy injected current noise (only used when bg_mode=current_legacy)
            "noise_amp": float(self._priors_resolved.get("noise.amplitude", 0.03)),
            "noise_rate": float(self._priors_resolved.get("noise.rate", 0.30)),
            # Resting adult-like tonic bias (model units). Calibrated for stable, low-rate background activity.
            "I_bias": self.baseline_bias_exc,
            "rate_tau": 0.5,
            "post_trace_tau": self.synapse_params.tau_plus,
            # synapse constants
            "E_ampa": self.synapse_params.E_ampa,
            "E_nmda": self.synapse_params.E_nmda,
            "E_gaba": self.synapse_params.E_gaba,
            # Set 2: bi-exponential kinetics parameters
            "tau_ampa_rise": self.synapses_cfg.ampa.tau_rise_s,
            "tau_ampa_decay": self.synapses_cfg.ampa.tau_decay_s,
            "tau_nmda_rise": self.synapses_cfg.nmda.tau_rise_s,
            "tau_nmda_decay": self.synapses_cfg.nmda.tau_decay_s,
            "tau_gaba_rise": self.synapses_cfg.gaba.tau_rise_s,
            "tau_gaba_decay": self.synapses_cfg.gaba.tau_decay_s,
            # Backwards-compatible aliases (decay constants)
            "tau_ampa": self.synapses_cfg.ampa.tau_decay_s,
            "tau_nmda": self.synapses_cfg.nmda.tau_decay_s,
            "tau_gaba": self.synapses_cfg.gaba.tau_decay_s,
            # NMDA Mg block
            "nmda_mg_mM": self.synapses_cfg.nmda.mg_mM,
            # Optional saturation (off by default)
            "saturation_enabled": self.synapses_cfg.saturation.enabled,
            "g_max_ampa": self.synapses_cfg.saturation.g_max_ampa,
            "g_max_nmda": self.synapses_cfg.saturation.g_max_nmda,
            "g_max_gaba": self.synapses_cfg.saturation.g_max_gaba,

            # Set 3: background OU conductance noise
            "bg_mode": self.bg_mode,
            "bg_ou_mu_E": self.bg_ou.mu_E,
            "bg_ou_sigma_E": self.bg_ou.sigma_E,
            "bg_ou_tau_E_s": self.bg_ou.tau_E_s,
            "bg_ou_mu_I": self.bg_ou.mu_I,
            "bg_ou_sigma_I": self.bg_ou.sigma_I,
            "bg_ou_tau_I_s": self.bg_ou.tau_I_s,
            "bg_ou_corr_frac": self.bg_ou.corr_frac,

            # Set 4: subtype-specific refractory parameters
            "subtype": subtype_E,
            "subtype_min_isi_ms": float(params_E.min_isi_ms),
            "subtype_abs_refractory_ms": float(params_E.abs_refractory_ms),
            "subtype_na_inact_tau_ms": float(params_E.na_inact_tau_ms),
            "subtype_na_spike_drop": float(getattr(params_E, "na_spike_drop", 0.5)),
            "subtype_na_min": float(getattr(params_E, "na_min", 0.1)),

            # Set 5: neuron model selection + two-compartment params
            "neuron_model": self.neuron_model,
            "two_compartment_coupling_g": float(self.two_compartment.coupling_g),
            "two_compartment_dend_tau_s": float(self.two_compartment.dend_tau_s),
            "two_compartment_nmda_nl_enabled": bool(self.two_compartment.nmda_nonlinearity.enabled),
            "two_compartment_nmda_nl_gain": float(self.two_compartment.nmda_nonlinearity.gain),
            "two_compartment_nmda_nl_v_half_mV": float(self.two_compartment.nmda_nonlinearity.v_half_mV),
            "two_compartment_nmda_nl_slope_mV": float(self.two_compartment.nmda_nonlinearity.slope_mV),
        }

        base_params_inh = {
            "a_mean": 0.1,
            "a_std": 0.02,
            "b_mean": 0.2,
            "b_std": 0.05,
            "c_mean": -65,
            "c_std": 2,
            "d_mean": 2,
            "d_std": 1,
            "noise_amp": float(self._priors_resolved.get("noise.amplitude", 0.03)),
            "noise_rate": float(self._priors_resolved.get("noise.rate", 0.30)),
            "I_bias": self.baseline_bias_inh,
            "rate_tau": 0.5,
            "post_trace_tau": self.synapse_params.tau_plus,
            "E_ampa": self.synapse_params.E_ampa,
            "E_nmda": self.synapse_params.E_nmda,
            "E_gaba": self.synapse_params.E_gaba,
            # Set 2: bi-exponential kinetics parameters
            "tau_ampa_rise": self.synapses_cfg.ampa.tau_rise_s,
            "tau_ampa_decay": self.synapses_cfg.ampa.tau_decay_s,
            "tau_nmda_rise": self.synapses_cfg.nmda.tau_rise_s,
            "tau_nmda_decay": self.synapses_cfg.nmda.tau_decay_s,
            "tau_gaba_rise": self.synapses_cfg.gaba.tau_rise_s,
            "tau_gaba_decay": self.synapses_cfg.gaba.tau_decay_s,
            # Backwards-compatible aliases (decay constants)
            "tau_ampa": self.synapses_cfg.ampa.tau_decay_s,
            "tau_nmda": self.synapses_cfg.nmda.tau_decay_s,
            "tau_gaba": self.synapses_cfg.gaba.tau_decay_s,
            # NMDA Mg block
            "nmda_mg_mM": self.synapses_cfg.nmda.mg_mM,
            # Optional saturation (off by default)
            "saturation_enabled": self.synapses_cfg.saturation.enabled,
            "g_max_ampa": self.synapses_cfg.saturation.g_max_ampa,
            "g_max_nmda": self.synapses_cfg.saturation.g_max_nmda,
            "g_max_gaba": self.synapses_cfg.saturation.g_max_gaba,

            # Set 3: background OU conductance noise
            "bg_mode": self.bg_mode,
            "bg_ou_mu_E": self.bg_ou.mu_E,
            "bg_ou_sigma_E": self.bg_ou.sigma_E,
            "bg_ou_tau_E_s": self.bg_ou.tau_E_s,
            "bg_ou_mu_I": self.bg_ou.mu_I,
            "bg_ou_sigma_I": self.bg_ou.sigma_I,
            "bg_ou_tau_I_s": self.bg_ou.tau_I_s,
            "bg_ou_corr_frac": self.bg_ou.corr_frac,

            # Set 4: subtype-specific refractory parameters
            "subtype": subtype_I,
            "subtype_min_isi_ms": float(params_I.min_isi_ms),
            "subtype_abs_refractory_ms": float(params_I.abs_refractory_ms),
            "subtype_na_inact_tau_ms": float(params_I.na_inact_tau_ms),
            "subtype_na_spike_drop": float(getattr(params_I, "na_spike_drop", 0.5)),
            "subtype_na_min": float(getattr(params_I, "na_min", 0.1)),

            # Set 5: neuron model selection + two-compartment params
            "neuron_model": self.neuron_model,
            "two_compartment_coupling_g": float(self.two_compartment.coupling_g),
            "two_compartment_dend_tau_s": float(self.two_compartment.dend_tau_s),
            "two_compartment_nmda_nl_enabled": bool(self.two_compartment.nmda_nonlinearity.enabled),
            "two_compartment_nmda_nl_gain": float(self.two_compartment.nmda_nonlinearity.gain),
            "two_compartment_nmda_nl_v_half_mV": float(self.two_compartment.nmda_nonlinearity.v_half_mV),
            "two_compartment_nmda_nl_slope_mV": float(self.two_compartment.nmda_nonlinearity.slope_mV),
        }

        # S1: cell-class preset sampling metadata (written to run artifacts on save).
        self._cell_params_by_pop = {}
        # S2: spatial sampling metadata (written to run artifacts on save).
        self._spatial_sampling_by_pop = {}

        for node_key in sorted(node_keys):
            base, kind = self._parse_node_key(node_key)
            region = self.regions[base]

            neuron_type = "excitatory" if kind == "E" else "inhibitory"
            density = int(
                self._priors_resolved.get(
                    "populations.excitatory_density" if neuron_type == "excitatory" else "populations.inhibitory_density",
                    400 if neuron_type == "excitatory" else 100,
                )
            )
            volume = float(self._priors_resolved.get("populations.region_volume_mm3", 1000))
            n = max(1, int(density * volume / 1000 * self.neuron_scale))

            # S2: spatial scatter scales with volume-derived radius.
            spatial_k = float(self._priors_resolved.get("viz.spatial_sigma_k", 0.35))
            base_params = (base_params_exc if kind == "E" else base_params_inh).copy()
            base_params["region_volume_mm3"] = float(volume)
            base_params["spatial_sigma_k"] = float(spatial_k)
            base_params["spatial_sampling_method"] = str(getattr(self, "spatial_sampling_method", "centroid_gaussian"))

            # S6: region-level timescale hints (BNST sustained vs AMY phasic).
            try:
                from .connectome_data import REGION_DYNAMICS
                base_region = str(node_key).rsplit("_", 1)[0]
                dyn = dict(REGION_DYNAMICS.get(base_region, {}))
                syn_scale = float(dyn.get("synapse_tau_scale", 1.0))
                if syn_scale != 1.0:
                    for k in (
                        "tau_ampa_rise",
                        "tau_ampa_decay",
                        "tau_nmda_rise",
                        "tau_nmda_decay",
                        "tau_gaba_rise",
                        "tau_gaba_decay",
                    ):
                        if k in base_params:
                            base_params[k] = float(base_params[k]) * syn_scale
                if "rate_tau_s" in dyn:
                    base_params["rate_tau"] = float(dyn["rate_tau_s"])
                # keep for run artifacts/debug
                base_params["region_dynamics"] = {
                    "synapse_tau_scale": float(syn_scale),
                    "rate_tau_s": float(base_params.get("rate_tau", 0.5)),
                }
            except Exception as e:
                record_warning(rec, 'save_run', 'Failed to enumerate metrics for run_manifest.json.', e)

            # S1: choose a population-level preset and sample around it.
            preset = "RS" if kind == "E" else "FS"
            sampled, meta = sample_izh_params(preset_name=preset, n=n, rng=self.rng)
            base_params["izh_sampled"] = sampled
            self._cell_params_by_pop[node_key] = meta

            pop = NeuronSubclass(
                neuron_type,
                n,
                base_params,
                self.neuromodulators,
                compartment_idx=0,
                region_centroid=region.centroid,
                rng=self.rng,
            )

            # Collect spatial sampling metadata from the population (for run artifacts).
            try:
                self._spatial_sampling_by_pop[node_key] = getattr(pop, "spatial_sampling", None)
            except Exception:
                self._spatial_sampling_by_pop[node_key] = None

            # Set 13: optional biological subtype taxonomy (no-op by default)
            self._assign_cell_subtypes(pop, region_name=base, pop_kind=kind)

            # tag for downstream routing
            pop.node_key = node_key
            region.add_population(pop)

        # Assign global offsets by region, then by pop type for contiguity
        global_cursor = 0
        for base in sorted(self.regions.keys()):
            region = self.regions[base]
            # stable ordering: E first then I
            pops_sorted = sorted(region.populations, key=lambda p: (0 if getattr(p, "node_key", "").endswith("_E") else 1, getattr(p, "node_key", "")))
            region.populations = pops_sorted
            region.global_offset = global_cursor
            for pop in region.populations:
                pop.global_offset = global_cursor
                node_key = getattr(pop, "node_key", f"{base}_E")
                _, kind = self._parse_node_key(node_key)
                self.nodes[node_key] = NodeRef(
                    key=node_key,
                    region_name=base,
                    pop_kind=kind,
                    region=region,
                    pop=pop,
                    global_offset=global_cursor,
                )
                global_cursor += int(pop.count)

    def _build_synapses_from_connectome(self, edges: Sequence[ConnectomeEdge]) -> None:
        total = 0
        for e in edges:
            total += self._connect_block(e)
        logger.info(
            f"Connectome build complete: {len(self.regions)} regions, {len(self.nodes)} populations, {total} edges"
        )

    def _connect_block(self, edge: ConnectomeEdge) -> int:
        """Create a synapse block from a typed edge.

        Set 1 change (Dale's law): inhibitory/excitatory type is determined ONLY by edge.synapse_type,
        never by numeric sign of a weight.

        Weight/delay sampling uses (w_mean, w_std) and (delay_ms_mean, delay_ms_std) and the
        simulation RNG for determinism.
        """

        src_key = edge.pre_region
        tgt_key = edge.post_region

        if src_key not in self.nodes or tgt_key not in self.nodes:
            logger.warning(f"Connection skipped: {src_key} or {tgt_key} not found")
            return 0

        src = self.nodes[src_key]
        tgt = self.nodes[tgt_key]

        # Per-block STDP scale (preserved from legacy connectome encoding)
        _p_raw = edge.plasticity_scale
        if isinstance(_p_raw, bool):
            plasticity_scale = 1.0 if _p_raw else 0.0
        else:
            try:
                plasticity_scale = float(_p_raw)
            except Exception:
                plasticity_scale = 1.0
        if not np.isfinite(plasticity_scale):
            plasticity_scale = 1.0
        plasticity_scale = float(np.clip(plasticity_scale, 0.0, 5.0))

        # Distance-dependent probability (legacy), scaled by schema p_conn
        dist_mm = float(np.linalg.norm(src.region.centroid - tgt.region.centroid))
        prob = self.p_base_default * math.exp(-dist_mm / (self.lambda_dist + 1e-12))
        prob *= float(self.rng.uniform(0.9, 1.1))
        DA = float(np.atleast_1d(self.neuromodulators.concentrations.get("DA", np.array([0.2])))[0])
        prob *= (1.0 + 0.5 * DA)
        prob *= float(edge.p_conn)
        prob = float(np.clip(prob, 0.0, 1.0))

        pre_n = int(src.pop.count)
        post_n = int(tgt.pop.count)
        max_post_samples = int(min(post_n, self.max_post_samples))
        max_syn_per_pre = int(self.max_synapses_per_pre)

        is_inhib = bool(is_inhibitory_synapse(edge.synapse_type))

        # Safety: schema requires w_std>=0 and delay_ms_mean>0, delay_ms_std>=0 (checked upstream).
        w_mean = float(edge.w_mean)
        w_std = float(edge.w_std)
        d_mean = float(edge.delay_ms_mean)
        d_std = float(edge.delay_ms_std)

        built: List[Tuple[int, int, float, int]] = []
        for pre in range(pre_n):
            if max_post_samples <= 0:
                continue
            posts = self.rng.choice(post_n, max_post_samples, replace=False)
            mask = self.rng.random(posts.size) < prob
            posts = posts[mask]
            if posts.size == 0:
                continue
            if posts.size > max_syn_per_pre:
                posts = self.rng.choice(posts, max_syn_per_pre, replace=False)

            # Per-edge delays (ms) from schema distribution
            d_ms = self.rng.normal(d_mean, d_std, size=posts.size).astype(float)
            d_ms = np.clip(d_ms, DELAY["min_ms"], DELAY["max_ms"])
            d_steps = np.maximum(1, (d_ms / 1000.0) / self.dt).astype(int)

            # Per-edge weights from schema distribution
            ww = self.rng.normal(w_mean, w_std, size=posts.size).astype(float)
            ww = np.clip(ww, 0.0, float(self.synapse_params.w_max))

            for post, w, d in zip(posts.tolist(), ww.tolist(), d_steps.tolist()):
                if w <= 0.0:
                    continue
                built.append((pre, int(post), float(w), int(d)))

        if not built:
            return 0

        # Set 13: inhibitory subtype routing bias (PV->soma, SOM->dend, VIP->soma-ish)
        gaba_soma_frac = float(self.synapse_routing.gaba_soma_frac)
        if is_inhib:
            frac = self._gaba_soma_frac_from_inhibitory_subtypes(src.pop)
            if frac is not None:
                gaba_soma_frac = float(frac)

        matrix = SynapseMatrix.from_edges(
            pre_n,
            post_n,
            built,
            is_inhibitory=is_inhib,
            params=self.synapse_params,
            rng=self.rng,
            ampa_target=str(self.synapse_routing.ampa_target),
            nmda_target=str(self.synapse_routing.nmda_target),
            gaba_soma_frac=gaba_soma_frac,
        )
        self.synapse_blocks.append(
            SynapseBlock(src=src, tgt=tgt, matrix=matrix, plasticity_scale=plasticity_scale)
        )
        log_synapse_created(src_key, tgt_key, float(abs(w_mean)), float(d_mean))
        return len(built)

    def _report_initialization(self) -> None:
        total_neurons = sum(r.neuron_count for r in self.regions.values())
        total_edges = sum(b.matrix.num_edges for b in self.synapse_blocks)
        logger.info(f"Circuit init: regions={len(self.regions)} neurons={total_neurons} populations={len(self.nodes)} edges={total_edges}")

    # -------------------------
    # Simulation
    # -------------------------

    def apply_external_drives(self, t: float) -> None:
        for node_key, drive in self.external_inputs.items():
            ref = self.nodes.get(node_key)
            if ref is None:
                continue
            val = drive(t) if callable(drive) else float(drive)
            ref.pop.I += val


    def _compute_neuromod_source_activity(self, stress_input: float) -> dict[str, float]:
        """Compute deterministic source-activity proxies for neuromodulator release (Set 9).

        Sources are nuclei names (e.g., VTA/LC/DRN) provided via config. The model uses:
        - If a region with the same name exists: its population rate_ema (Hz) normalized.
        - Else: proxy combinations from PFC/AMY/BNST rate_ema and stress_input.

        Output values are clamped to [0, 1].
        """
        stress_input = float(np.clip(stress_input, 0.0, 1.0))

        def _region_rate(base: str) -> float:
            r = self.regions.get(base)
            if r is None or getattr(r, "pop", None) is None:
                return 0.0
            try:
                return float(getattr(r.pop, "rate_ema", 0.0))
            except Exception:
                return 0.0

        pfc_hz = _region_rate("PFC") or _region_rate("mPFC")
        amy_hz = _region_rate("AMY") or _region_rate("BLA")
        bnst_hz = _region_rate("BNST")

        norm_hz = 20.0

        vta_proxy = float(np.clip((pfc_hz - 0.5 * amy_hz) / norm_hz, 0.0, 1.0))
        lc_proxy = float(np.clip(stress_input + 0.25 * (amy_hz / norm_hz), 0.0, 1.0))
        drn_proxy = float(np.clip((1.0 - stress_input) + 0.25 * (pfc_hz / norm_hz) - 0.25 * (bnst_hz / norm_hz), 0.0, 1.0))

        out: dict[str, float] = {}
        for src_name in set(self.neuromod_cfg.sources.values()):
            name = str(src_name)
            hz = _region_rate(name)
            if hz > 0.0:
                out[name] = float(np.clip(hz / norm_hz, 0.0, 1.0))
                continue

            up = name.upper()
            if up == "VTA":
                out[name] = vta_proxy
            elif up == "LC":
                out[name] = lc_proxy
            elif up in {"DRN", "RN"}:
                out[name] = drn_proxy
            else:
                out[name] = stress_input
        return out

    # ----
    # Set 12: therapy controls (plasticity-driven learning sessions)
    # ----

    def _apply_therapy_controls(self, controls: dict) -> None:
        """Apply therapy controls by gating plasticity on selected pathways.

        We do NOT directly modify synaptic weights here. Instead, we adjust
        per-block plasticity_scale (learning-rate multiplier) so that weights
        change only via the existing plasticity update paths.

        Supported pathway shorthands:
            - "PFC->AMY": PFC excitatory populations into amygdala targets
            - "AMY->PFC": amygdala excitatory populations into PFC targets
        """

        if not isinstance(controls, dict):
            return
        active = bool(controls.get("therapy_active", False))
        pathways = controls.get("pathways", []) or []
        if not isinstance(pathways, list):
            pathways = [str(pathways)]
        pathways = [str(p) for p in pathways]
        if not pathways:
            return

        # When therapy is enabled, we gate the listed pathways: outside session -> 0.0, inside -> 1.0
        # (relative to the block's baseline scale that was snapshot in Treatment.initialize).
        pfc_src = {"DLPFC_E", "mPFC_E", "vmPFC_E", "OFC_E", "dACC_E", "rACC_E"}
        # Amygdala targets vary across datasets; we keep this permissive.
        amyg_tgt_prefix = ("LA_", "BLA_", "CeA_", "AMY_", "Amyg")

        amyg_src = {"LA_E", "BLA_E"}
        pfc_tgt = {"DLPFC_E", "mPFC_E", "vmPFC_E", "OFC_E", "dACC_E", "rACC_E"}

        def _is_amyg_tgt(key: str) -> bool:
            k = str(key)
            return k.startswith(amyg_tgt_prefix) or ("AMY" in k and k.endswith(("_E", "_I")))

        for blk in getattr(self, "synapse_blocks", []):
            src = str(getattr(blk.src, "key", ""))
            tgt = str(getattr(blk.tgt, "key", ""))
            match = False
            for p in pathways:
                up = p.replace(" ", "").upper()
                if up == "PFC->AMY":
                    if src in pfc_src and _is_amyg_tgt(tgt):
                        match = True
                elif up == "AMY->PFC":
                    if src in amyg_src and tgt in pfc_tgt:
                        match = True
            if match:
                blk.plasticity_scale = float(1.0 if active else 0.0)

    def step(self, t: float) -> Tuple[int, int]:
        step_idx = int(round(t / self.dt))

        # 0) Pre-trace decay for LTD
        for blk in self.synapse_blocks:
            blk.matrix.decay_traces(self.dt)

        # 1) Deliver scheduled events (affects conductances used in this step)
        delivered = 0
        for blk in self.synapse_blocks:
            delivered += blk.matrix.deliver(
                blk.tgt.pop,
                self.dt,
                # Set 8: learning_mode gates all weight updates.
                plasticity_enabled=self.learning_enabled,
                gain=float(getattr(blk, "gain", 1.0)),
                plasticity_scale=float(getattr(blk, "plasticity_scale", 1.0)),
                plasticity_mode=str(self.plasticity_ctl.mode),
            )

        # 2) External drives
        self.apply_external_drives(t)

        # 2b) Treatments (optional; used by the GUI if a treatment is selected)
        tm = getattr(self, "treatment_manager", None)
        if tm is not None:
            try:
                tm.step(self.dt, t)
                # Apply therapy controls (plasticity pathway gating) if present.
                self._apply_therapy_controls(getattr(tm, "last_therapy_controls", {}) or {})
            except Exception as e:
                logger.warning(f"Treatment manager step failed: {e}")

        # 3) Integrate populations; gather spikes per population
        fired_by_node: Dict[str, np.ndarray] = {}
        step_spike_count = 0
        self.last_step_spike_gids = []

        for base in sorted(self.regions.keys()):
            region = self.regions[base]
            for pop in region.populations:
                node_key = getattr(pop, "node_key", None)
                if node_key is None:
                    continue
                fired = pop.step(self.dt, t)
                fired = np.asarray(fired, dtype=np.int64) if fired is not None else np.zeros(0, dtype=np.int64)
                fired_by_node[node_key] = fired
                if fired.size:
                    gids = (int(pop.global_offset) + fired).astype(int)
                    self.last_step_spike_gids.extend(gids.tolist())
                    self.spikes.extend([(t, int(g)) for g in gids.tolist()])
                    step_spike_count += int(fired.size)

        # 4) Plasticity: schedule spikes + mode-specific updates
        for blk in self.synapse_blocks:
            pre_spk = fired_by_node.get(blk.src.key)
            post_spk = fired_by_node.get(blk.tgt.key)

            pre_count = int(pre_spk.size) if pre_spk is not None else 0
            post_count = int(post_spk.size) if post_spk is not None else 0

            # Schedule synaptic events (always, regardless of plasticity mode)
            if pre_spk is not None and pre_spk.size:
                blk.matrix.enqueue_spikes(pre_spk)

            # Legacy pair-STDP LTD is applied on post spikes inside ltd_on_post_spikes()
            if post_spk is not None and post_spk.size:
                blk.matrix.ltd_on_post_spikes(
                    post_spk,
                    plasticity_enabled=self.learning_enabled,
                    plasticity_scale=float(getattr(blk, "plasticity_scale", 1.0)),
                    plasticity_mode=str(self.plasticity_ctl.mode),
                )

            # Set 8: eligibility trace update (block-level) from spike counts
            if self.learning_enabled and self.plasticity_ctl.mode == "three_factor":
                blk.matrix.update_eligibility_from_spike_counts(
                    pre_spike_count=pre_count,
                    post_spike_count=post_count,
                    dt=self.dt,
                    tau_e_s=float(self.plasticity_ctl.cfg.three_factor.elig_tau_s),
                )

            # Set 8: inhibitory stabilization - update post rate EMA per inhibitory block
            if self.plasticity_ctl.cfg.inhibitory.enabled and blk.matrix.is_inhibitory:
                blk.matrix.update_inhibitory_post_rate_ema(
                    post_spike_count=post_count,
                    dt=self.dt,
                    ema_tau_s=float(self.plasticity_ctl.cfg.inhibitory.ema_tau_s),
                )

            # Set 8: inhibitory plasticity applied on inhibitory presynaptic spikes
            if (
                self.learning_enabled
                and self.plasticity_ctl.cfg.inhibitory.enabled
                and blk.matrix.is_inhibitory
                and pre_spk is not None
                and pre_spk.size
            ):
                blk.matrix.apply_istdp_on_pre_spikes(
                    pre_spk,
                    dt=self.dt,
                    lr=float(self.plasticity_ctl.cfg.inhibitory.lr),
                    target_hz=float(self.plasticity_ctl.cfg.inhibitory.target_hz),
                )

        # 5) Homeostatic scaling (slow)
        if self.homeo_every_steps > 0 and (step_idx % self.homeo_every_steps == 0):
            for blk in self.synapse_blocks:
                blk.matrix.homeostatic_update(float(blk.tgt.pop.rate_ema))

        # 6) Neuromodulator update with stress proxy
        total_neurons = sum(r.neuron_count for r in self.regions.values())
        self._neuromod_accum_sim += self.dt
        self._neuromod_spike_accum += int(step_spike_count)
        self._neuromod_step_accum += 1

        # Use a remainder-preserving loop to avoid drift when dt does not divide the interval.
        while self._neuromod_accum_sim + 1e-12 >= self.neuromod_update_interval:
            # -------------------------
            # S3: Stress proxy (Tier A) computed from multiple circuit signals + optional external events.
            # Inputs are normalized by stress_rate_norm_hz to keep proxy stable across neuron_scale.
            # -------------------------
            try:
                from .science.stress import compute_stress_proxy, event_value_at_time

                def _region_rate(base: str) -> float:
                    r = self.regions.get(base)
                    if r is None or getattr(r, "pop", None) is None:
                        return 0.0
                    try:
                        return float(getattr(r.pop, "rate_ema", 0.0))
                    except Exception:
                        return 0.0

                pfc_hz = _region_rate("PFC") or _region_rate("mPFC")
                amy_hz = _region_rate("AMY") or _region_rate("BLA")
                bnst_hz = _region_rate("BNST")

                norm_hz = float(getattr(self, "stress_rate_norm_hz", 10.0))
                # Normalize to ~[0,1] range for the proxy.
                pfc_n = float(np.clip(pfc_hz / max(1e-9, norm_hz), 0.0, 2.0))
                amy_n = float(np.clip(amy_hz / max(1e-9, norm_hz), 0.0, 2.0))
                bnst_n = float(np.clip(bnst_hz / max(1e-9, norm_hz), 0.0, 2.0))

                # External event drive in [0,1].
                t_now = float(step_idx * self.dt)
                ev = event_value_at_time(t_now, getattr(self, "external_stress_events", []) or [])

                stress_input = compute_stress_proxy(
                    amy=amy_n,
                    bnst=bnst_n,
                    pfc=pfc_n,
                    event=ev,
                    cfg=getattr(self, "stress_proxy_cfg", None),
                )
            except Exception:
                # Fallback (legacy): mean firing rate stress proxy.
                window_s = float(self.neuromod_update_interval)
                mean_rate_hz = (self._neuromod_spike_accum / (total_neurons * window_s)) if (total_neurons and window_s > 0) else 0.0
                norm_hz = float(getattr(self, "stress_rate_norm_hz", 10.0))
                stress_unclipped = (float(getattr(self, "stress_gain", 1.0)) * (mean_rate_hz / max(1e-9, norm_hz))) + float(getattr(self, "stress_bias", 0.0))
                stress_input = float(np.clip(stress_unclipped, 0.0, 1.0))

            stress_input = float(np.clip(stress_input, 0.0, 1.0))
            # Expose last stress input for diagnostics/readouts
            self.last_stress_input = float(stress_input)

            dt_phys = float(self.neuromod_update_interval * float(getattr(self, 'physiology_time_scale', 1.0)))
            # Set 9: source nuclei activity proxies (0..1). Use region firing-rate EMA when present;
            # otherwise derive from stress/PFC/AMY/BNST proxies.
            src_act = self._compute_neuromod_source_activity(stress_input=stress_input)

            self.neuromodulators.step_dt(getattr(self, 'neuromod_external_inputs', {}), stress_input, dt_phys, source_activity=src_act)

            # Tier B export: store HPA states at the neuromod cadence.
            try:
                hpa = getattr(self.neuromodulators, "hpa_axis", None)
                if hpa is not None and bool(getattr(hpa, "enabled", False)):
                    self._hpa_states["t"].append(float(step_idx * self.dt))
                    # Map internal kernel states as CRH/ACTH proxies.
                    self._hpa_states["CRH"].append(float(getattr(hpa, "S_rise", 0.0)))
                    self._hpa_states["ACTH"].append(float(getattr(hpa, "S_eff", 0.0)))
                    self._hpa_states["Cort"].append(float(getattr(hpa, "Cort", 0.0)))
            except Exception as e:
                record_warning(rec, 'save_run', 'Failed to enumerate metrics for run_manifest.json.', e)

            # Keep fractional remainder in time accumulator; reset spike accumulator (window-based proxy).
            self._neuromod_accum_sim -= float(self.neuromod_update_interval)
            self._neuromod_spike_accum = 0
            self._neuromod_step_accum = 0

        
        # Set 8: three-factor weight update with clarified gate semantics.
        # - tonic_gate: normalized neuromod/stress-derived background in [0,1]
        # - phasic_gate: short pulses on top of tonic (optional)
        # - effective_gate: clamp(tonic + phasic, 0, 1)
        if self.learning_enabled and self.plasticity_ctl.mode == "three_factor":
            raw = float(self.plasticity_ctl.compute_gate(self.neuromodulators))
            # Set 12: therapy can transiently boost the neuromodulatory drive.
            try:
                tm = getattr(self, "treatment_manager", None)
                if tm is not None:
                    boost = float((getattr(tm, "last_therapy_controls", {}) or {}).get("neuromod_gate_boost", 0.0))
                    raw = float(raw + boost)
            except Exception as e:
                record_warning(rec, 'save_run', 'Failed to enumerate metrics for run_manifest.json.', e)

            # Respect configured clip range first (legacy gate space).
            lo, hi = -1.0, 1.0
            try:
                gc = self.plasticity_ctl.cfg.three_factor.gate_clip
                lo, hi = float(gc.min), float(gc.max)
                if hi < lo:
                    hi = lo
            except Exception as e:
                record_warning(rec, 'save_run', 'Failed to enumerate metrics for run_manifest.json.', e)
            raw = float(np.clip(raw, lo, hi))

            # Map legacy range to tonic_gate in [0, 1].
            denom = max(1e-9, float(hi - lo))
            tonic_gate = float(np.clip((raw - float(lo)) / denom, 0.0, 1.0))

            # Phasic pulse driven by amygdala/BLA activity (cheap deterministic first pass).
            phasic_gate = 0.0
            try:
                if bool(self._phasic_cfg.get("enabled", True)):
                    # Decay existing phasic state
                    tau_s = float(self._phasic_cfg.get("tau_ms", 250.0)) / 1000.0
                    if tau_s <= 0:
                        self._phasic_gate = 0.0
                    else:
                        self._phasic_gate *= math.exp(-float(self.dt) / tau_s)

                    # Refractory handling
                    self._phasic_refractory_s = max(0.0, float(self._phasic_refractory_s) - float(self.dt))

                    # Drive signal (Hz)
                    def _rate(base: str) -> float:
                        r = self.regions.get(base)
                        if r is None or getattr(r, "pop", None) is None:
                            return 0.0
                        return float(getattr(r.pop, "rate_ema", 0.0) or 0.0)

                    amyg_hz = _rate("AMY") or _rate("BLA")
                    thr = float(self._phasic_cfg.get("threshold_hz", 12.0))
                    if self._phasic_refractory_s <= 1e-12 and amyg_hz >= thr:
                        amp = float(self._phasic_cfg.get("amp", 0.35))
                        self._phasic_gate += amp
                        self._phasic_refractory_s = float(self._phasic_cfg.get("refractory_ms", 500.0)) / 1000.0

                    self._phasic_gate = float(np.clip(self._phasic_gate, 0.0, 1.0))
                    phasic_gate = float(self._phasic_gate)
            except Exception:
                phasic_gate = 0.0

            effective_gate = float(np.clip(tonic_gate + phasic_gate, 0.0, 1.0))

            # Sanity check: learning rate must be non-negative.
            base_lr = float(self.plasticity_ctl.cfg.three_factor.lr)
            if base_lr < 0.0:
                self._plasticity_sanity_warnings.append("three_factor.lr < 0; disabling learning")
                base_lr = 0.0

            for blk in self.synapse_blocks:
                lr_eff = base_lr * float(getattr(blk, "plasticity_scale", 1.0))
                blk.matrix.apply_three_factor_update(
                    effective_gate=effective_gate,
                    dt=self.dt,
                    lr=lr_eff,
                    strict=True,
                )

# 7) Metrics / logging
        if self.record_weights_every_steps > 0 and (step_idx % self.record_weights_every_steps == 0):
            mean_w = float(np.mean([b.matrix.mean_weight() for b in self.synapse_blocks])) if self.synapse_blocks else 0.0
            self.metrics["t"].append(t)
            self.metrics["step"].append(step_idx)
            self.metrics["spike_count"].append(step_spike_count)
            self.metrics["mean_weight"].append(mean_w)

            # Lightweight structured recording for reporting.
            try:
                from .diagnostics import summarize_proxy_state

                pred = summarize_proxy_state(self, cfg=getattr(self, "index_cfg", None))
            except Exception:
                pred = {}

            # Mean absolute Δw across all blocks (tracks plasticity magnitude without heavy histograms)
            mean_abs_dw = 0.0
            if self.synapse_blocks:
                vals = []
                for b in self.synapse_blocks:
                    m = b.matrix
                    if getattr(m, "num_edges", 0) <= 0:
                        continue
                    w = np.asarray(m.w, dtype=float)
                    w0 = np.asarray(getattr(m, "w0", w), dtype=float)
                    vals.append(float(np.mean(np.abs(w - w0))))
                mean_abs_dw = float(np.mean(vals)) if vals else 0.0

            self.records["t"].append(t)
            self.records["step"].append(step_idx)
            self.records["anxiety_index"].append(float(pred.get("anxiety_index", 0.0)))
            self.records["questionnaire_proxy"].append(float(pred.get("questionnaire_proxy", 0.0)))
            self.records["arousal"].append(float(pred.get("arousal", 0.0)))
            self.records["threat_sensitivity"].append(float(pred.get("threat_sensitivity", 0.0)))
            self.records["control_efficacy"].append(float(pred.get("control_efficacy", 0.0)))
            self.records["amy_rate_hz"].append(float(pred.get("amy_rate_hz", 0.0)))
            self.records["pfc_rate_hz"].append(float(pred.get("pfc_rate_hz", 0.0)))
            self.records["bnst_rate_hz"].append(float(pred.get("bnst_rate_hz", 0.0)))
            # S3: stress proxy (unitless; computed from circuit activity + events)
            self.records["stress_proxy"].append(float(getattr(self, "last_stress_input", 0.0)))
            self.records["cort"].append(float(pred.get("cort", 0.0)))
            # NOTE: total NE/5-HT series are appended below to keep cadence consistent.

            # S4: tonic/phasic neuromod components (means across compartments)
            try:
                nm = getattr(self, "neuromodulators", None)
                tonic = nm.get_tonic_state() if nm is not None and hasattr(nm, "get_tonic_state") else {}
                phasic = nm.get_phasic_state() if nm is not None and hasattr(nm, "get_phasic_state") else {}
                self.records["da_tonic"].append(float(np.mean(tonic.get("DA", np.array([0.0])))))
                self.records["da_phasic"].append(float(np.mean(phasic.get("DA", np.array([0.0])))))
                self.records["ne_tonic"].append(float(np.mean(tonic.get("NE", np.array([0.0])))))
                self.records["ne_phasic"].append(float(np.mean(phasic.get("NE", np.array([0.0])))))
                self.records["ht_tonic"].append(float(np.mean(tonic.get("5-HT", np.array([0.0])))))
                self.records["ht_phasic"].append(float(np.mean(phasic.get("5-HT", np.array([0.0])))))
            except Exception:
                self.records["da_tonic"].append(0.0)
                self.records["da_phasic"].append(0.0)
                self.records["ne_tonic"].append(0.0)
                self.records["ne_phasic"].append(0.0)
                self.records["ht_tonic"].append(0.0)
                self.records["ht_phasic"].append(0.0)
            self.records["ne"].append(float(pred.get("ne", 0.0)))
            self.records["ht"].append(float(pred.get("ht", 0.0)))
            self.records["mean_weight"].append(float(mean_w))
            self.records["mean_abs_delta_weight"].append(float(mean_abs_dw))

        if self.log_every_steps and step_idx % self.log_every_steps == 0:
            log_spike_count(step_idx, step_spike_count)
            log_average_synaptic_weight(step_idx, float(np.mean([b.matrix.mean_weight() for b in self.synapse_blocks])) if self.synapse_blocks else 0.0)
            log_neuromodulator_update(step_idx, self.neuromodulators.get_state())

        if step_idx % 1000 == 0 or step_idx == self.steps - 1:
            log_simulation_step(step_idx, self.steps)

        return delivered, step_spike_count

    def run(self, run_analytics: bool = True):
        import datetime as _dt
        import os as _os
        import traceback as _traceback

        # Record run timing for manifest/reproducibility (best-effort).
        try:
            self._run_started_utc = _dt.datetime.utcnow().replace(tzinfo=_dt.timezone.utc).isoformat()
            self._run_started_monotonic = _dt.datetime.now().timestamp()
        except Exception:
            self._run_started_utc = None
            self._run_started_monotonic = None

        # In the GUI, the simulation is executed by a cooperative step-loop so the UI can
        # stream progress and stay responsive. If anything calls `run()` during a GUI
        # session, it typically indicates an unintended extra simulation (e.g. validators).
        if _os.environ.get("BRAIN_SIM_GUI_PROCESS", "").strip().lower() in ("1", "true", "yes") and _os.environ.get(
            "BRAIN_SIM_ALLOW_SIM_RUN", ""
        ).strip().lower() not in ("1", "true", "yes"):
            logger.warning(
                "Blocked unexpected SimulationWithAnalytics.run() call during GUI session. "
                "Set BRAIN_SIM_ALLOW_SIM_RUN=1 to override.\nCall stack:\n%s",
                "".join(_traceback.format_stack(limit=20)),
            )
            return

        logger.info("Running simulation...")
        t = 0.0
        for _ in range(self.steps):
            self.step(t)
            t += self.dt

        logger.info("Simulation complete.")

        try:
            self._run_ended_utc = _dt.datetime.utcnow().replace(tzinfo=_dt.timezone.utc).isoformat()
            if getattr(self, "_run_started_monotonic", None) is not None:
                self._runtime_s = float(_dt.datetime.now().timestamp() - float(self._run_started_monotonic))
            else:
                self._runtime_s = None
        except Exception:
            self._run_ended_utc = None
            self._runtime_s = None
        # S6: if a protocol is active, compute outcomes (directional checks) from recorded signals.
        if getattr(self, "protocol", None):
            try:
                self._protocol_outcomes = self._evaluate_protocol_outcomes()
            except Exception as e:
                self._protocol_outcomes = {"error": str(e), "passed": False}


        if run_analytics:
            logger.info("Running analytics...")
            from . import analytics
            self.analytics_results = analytics.run_all_analytics(self)
            logger.info("Analytics complete.")
        return getattr(self, "analytics_results", {})

    # -------------------------
    # IO helpers (for CLI)
    # -------------------------

    def _evaluate_protocol_outcomes(self) -> dict:
        """Evaluate protocol directional signatures.

        This is intentionally *relative* (baseline vs during/after) rather than absolute.
        """
        proto = getattr(self, "protocol", None) or {}
        events = list(proto.get("events", []))
        if not events:
            return {"name": proto.get("name"), "passed": True, "notes": ["No events defined."]}

        # Use the first event as the primary validation window.
        e0 = events[0]
        t0 = float(e0.get("t_start_s", 0.0))
        t1 = float(e0.get("t_end_s", t0))
        t = np.asarray(self.records.get("t", []), dtype=float)
        if t.size < 5:
            return {"name": proto.get("name"), "passed": False, "error": "No recorded time series."}

        def _mean_in(window_start: float, window_end: float, x: np.ndarray) -> float:
            m = (t >= window_start) & (t <= window_end)
            if not np.any(m):
                return float(np.mean(x))
            return float(np.mean(x[m]))

        def _max_in(window_start: float, window_end: float, x: np.ndarray) -> float:
            m = (t >= window_start) & (t <= window_end)
            if not np.any(m):
                return float(np.max(x))
            return float(np.max(x[m]))

        amy = np.asarray(self.records.get("amy_rate_hz", np.zeros_like(t)), dtype=float)
        bnst = np.asarray(self.records.get("bnst_rate_hz", np.zeros_like(t)), dtype=float)

        # Baseline: 1s pre-event (or first second)
        base_start = max(0.0, t0 - 1.0)
        base_end = max(base_start, t0 - 0.1)
        amy_base = _mean_in(base_start, base_end, amy)
        bnst_base = _mean_in(base_start, base_end, bnst)

        # During event
        amy_peak = _max_in(t0, t1, amy)
        bnst_peak = _max_in(t0, t1, bnst)

        # Late window: last 1s of event (or 1s after for phasic)
        if (t1 - t0) >= 1.0:
            late0, late1 = t1 - 1.0, t1
        else:
            late0, late1 = t1, min(float(t[-1]), t1 + 1.0)
        amy_late = _mean_in(late0, late1, amy)
        bnst_late = _mean_in(late0, late1, bnst)

        obs = {
            "amy_base": amy_base,
            "bnst_base": bnst_base,
            "amy_peak": amy_peak,
            "bnst_peak": bnst_peak,
            "amy_late": amy_late,
            "bnst_late": bnst_late,
            "amy_peak_minus_base": amy_peak - amy_base,
            "bnst_late_minus_base": bnst_late - bnst_base,
            "amy_late_minus_base": amy_late - amy_base,
        }

        name = str(proto.get("name", "protocol"))
        checks = {}
        passed = True

        if name == "phasic_threat":
            # Expect AMY peak during event, and BNST not strongly elevated in late window.
            checks["amy_spike"] = (obs["amy_peak_minus_base"] > 0.5)
            checks["bnst_not_sustained"] = (obs["bnst_late_minus_base"] < max(0.4, 0.5 * obs["amy_peak_minus_base"]))
        elif name == "sustained_threat":
            # Expect BNST late elevation and slower recovery than AMY (relative).
            checks["bnst_sustained"] = (obs["bnst_late_minus_base"] > 0.4)
            checks["bnst_exceeds_amy_late"] = (obs["bnst_late_minus_base"] > 0.8 * max(1e-6, obs["amy_late_minus_base"]))
        else:
            # Generic: ensure signals are finite and event causes some response.
            checks["finite"] = bool(np.isfinite(list(obs.values())).all())
            checks["some_response"] = (obs["amy_peak_minus_base"] > 0.1) or (obs["bnst_late_minus_base"] > 0.1)

        for v in checks.values():
            passed = passed and bool(v)

        return {
            "name": name,
            "passed": bool(passed),
            "expected": proto.get("expected", {}),
            "observed": obs,
            "checks": checks,
            "event": {"t_start_s": t0, "t_end_s": t1, "amplitude": float(e0.get("amplitude", 0.0))},
        }

    def save_run(self, out_dir: str | Path) -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Record non-fatal issues for this run.
        from .run_warnings import record_warning
        rec = getattr(self, '_run_warning_recorder', None)
        # Save spikes (t, gid)
        if self.spikes:
            sp = np.asarray(self.spikes, dtype=float)
            np.save(out_dir / "spikes.npy", sp)
        # Save metrics
        np.savez(out_dir / "metrics.npz", **{k: np.asarray(v) for k, v in self.metrics.items()})

        # Save region mapping for offline analytics.
        # This is additive/backwards compatible (older run directories may lack
        # this file; analytics will degrade gracefully).
        try:
            import json

            regions = {}
            for name, r in getattr(self, "regions", {}).items():
                regions[str(name)] = {
                    "global_offset": int(getattr(r, "global_offset", 0)),
                    "neuron_count": int(getattr(r, "neuron_count", 0)),
                }
            (out_dir / "regions.json").write_text(json.dumps(regions, indent=2), encoding="utf-8")
        except Exception as e:
            record_warning(rec, 'save_run', 'Failed to write regions.json (optional metadata).', e)

        # Set 7: connectome provenance artifact (non-fatal).
        try:
            import json

            from .connectome_data import build_connectome_provenance_for_edges

            prov = build_connectome_provenance_for_edges(list(getattr(self, "connectome_edges", []) or []))
            (out_dir / "connectome_provenance.json").write_text(
                json.dumps(prov, indent=2, sort_keys=True, default=str),
                encoding="utf-8",
            )
        except Exception as e:
            record_warning(rec, 'save_run', 'Failed to write connectome_provenance.json (optional).', e)

        # -------------------------
        # Set 8: plasticity model artifact (machine-readable; non-fatal)
        # -------------------------
        try:
            import json

            # Bounds are per-synapse-matrix params (may differ), so export a representative default.
            w_min = None
            w_max = None
            if getattr(self, "synapse_blocks", None):
                try:
                    p0 = self.synapse_blocks[0].matrix.params
                    w_min = float(getattr(p0, "w_min", 0.0))
                    w_max = float(getattr(p0, "w_max", 1.0))
                except Exception as e:
                    record_warning(rec, 'save_run', 'Failed to infer plasticity weight bounds.', e)

            pm = {
                "schema_version": 1,
                "rule_type": str(getattr(self.plasticity_ctl, "mode", "off")),
                "learning_mode": bool(getattr(self, "learning_mode", False)),
                "plasticity_enabled": bool(getattr(self, "plasticity_enabled", False)),
                "gate_semantics": str(getattr(self, "_gate_semantics", "stress_gate")),
                "gate_definition": {
                    "tonic_source": "neuromod_gate (clipped then normalized)",
                    "phasic_enabled": bool(getattr(self, "_phasic_cfg", {}).get("enabled", True)),
                    "phasic_drive": str(getattr(self, "_phasic_cfg", {}).get("drive", "amyg_rate_hz")),
                    "phasic_threshold_hz": float(getattr(self, "_phasic_cfg", {}).get("threshold_hz", 12.0)),
                    "phasic": {
                        "amp": float(getattr(self, "_phasic_cfg", {}).get("amp", 0.35)),
                        "tau_ms": float(getattr(self, "_phasic_cfg", {}).get("tau_ms", 250.0)),
                        "refractory_ms": float(getattr(self, "_phasic_cfg", {}).get("refractory_ms", 500.0)),
                    },
                },
                "bounds": {
                    "default_w_min": 0.0 if w_min is None else float(w_min),
                    "default_w_max": 1.0 if w_max is None else float(w_max),
                    "policy": "hard_clip_after_each_update",
                },
                "learning_rates": {
                    "three_factor_lr": float(getattr(getattr(self.plasticity_ctl.cfg, "three_factor", None), "lr", 0.0)),
                    "inhibitory_lr": float(getattr(getattr(self.plasticity_ctl.cfg, "inhibitory", None), "lr", 0.0)),
                    "dt": float(getattr(self, "dt", 0.0)),
                    "sanity": {
                        "warnings": list(getattr(self, "_plasticity_sanity_warnings", []) or []),
                    },
                },
                "disclaimer": "Fitting/learning adjusts weights within bounds for schematic experiments; not a biological inference.",
            }
            (out_dir / "plasticity_model.json").write_text(
                json.dumps(pm, indent=2, sort_keys=True, default=str),
                encoding="utf-8",
            )
        except Exception as e:
            record_warning(rec, 'save_run', 'Failed to write plasticity_model.json (optional).', e)

        # Save structured records for downstream reporting/visualization.
        try:
            if getattr(self, "records", None):
                np.savez(out_dir / "records.npz", **{k: np.asarray(v) for k, v in self.records.items()})
        except Exception as e:
            record_warning(rec, 'save_run', 'Failed to write records.npz (optional).', e)

        # -------------------------
        # Set 9: functional connectivity artifacts (correlation; not causal)
        # -------------------------
        try:
            import json

            from .analytics_core import SimulationData
            from .functional_connectivity import compute_functional_connectivity, region_binned_counts

            # Default FC computation is cheap; keep it bounded.
            data = SimulationData.from_sim(self)
            labels, M = region_binned_counts(data, bin_s=0.05, max_regions=32)
            fc_out = compute_functional_connectivity(
                labels,
                M,
                method="correlation",
                bin_s=0.05,
                global_signal_removal=False,
                max_lag_s=0.2,
            )

            fc = np.asarray(fc_out.get("fc_matrix", np.zeros((0, 0))), dtype=float)
            # NPZ matrix payload (for downstream use)
            np.savez_compressed(
                out_dir / "fc_matrix.npz",
                fc_matrix=fc,
                labels=np.asarray(labels, dtype=str),
                lag_s=np.asarray(fc_out.get("lag_s")) if fc_out.get("lag_s") is not None else np.asarray([], dtype=float),
            )

            fc_meta = {
                "schema_version": 1,
                "method": fc_out.get("method"),
                "preprocessing": fc_out.get("preprocessing"),
                "confounds": fc_out.get("confounds"),
                "disclaimer": "Functional connectivity (correlation; undirected; not causal).",
            }
            (out_dir / "fc_meta.json").write_text(
                json.dumps(fc_meta, indent=2, sort_keys=True, default=str),
                encoding="utf-8",
            )

            # Human-readable + machine-readable combined artifact.
            fc_json = dict(fc_meta)
            fc_json["labels"] = list(labels)
            fc_json["fc_matrix"] = fc.tolist() if fc.size else []
            if fc_out.get("lag_s") is not None:
                fc_json["lag_s"] = np.asarray(fc_out.get("lag_s"), dtype=float).tolist()
            (out_dir / "functional_connectivity.json").write_text(
                json.dumps(fc_json, indent=2, sort_keys=True, default=str),
                encoding="utf-8",
            )
        except Exception as e:
            record_warning(rec, 'save_run', 'Failed to write functional connectivity artifacts (optional).', e)

        # -------------------------
        # Global Spec A: scientific metadata contract
        # -------------------------
        try:
            present_signals = []
            if getattr(self, "records", None):
                present_signals.extend(list(self.records.keys()))
            if getattr(self, "metrics", None):
                present_signals.extend([k for k in self.metrics.keys() if k not in ("t", "step")])
            write_science_meta(out_dir, present_signals=present_signals)
        except Exception as e:
            raise RuntimeError(f"Failed to write science_meta.json: {e}") from e

        # -------------------------
        # Global Spec B: magic number policy artifacts
        # -------------------------
        try:
            import json

            (out_dir / "priors_used.json").write_text(
                json.dumps(self._priors_used, indent=2, sort_keys=True, default=str),
                encoding="utf-8",
            )
        except Exception as e:
            raise RuntimeError(f"Failed to write priors_used.json: {e}") from e

        # params_resolved.json: concrete runtime values used by the run.
        try:
            import json

            params_resolved = {
                "schema_version": PARAMS_RESOLVED_SCHEMA_VERSION,
                "dt": float(getattr(self, "dt", 0.0)),
                "duration": float(getattr(self, "duration", 0.0)),
                "steps": int(getattr(self, "steps", 0)),
                "seed": getattr(self, "seed", None),
                "neuron_scale": float(getattr(self, "neuron_scale", 1.0)),
                "max_synapses_per_pre": int(getattr(self, "max_synapses_per_pre", 0)),
                "max_post_samples": int(getattr(self, "max_post_samples", 0)),
                "connectome": {
                    "lambda_dist_mm": float(getattr(self, "lambda_dist", 0.0)),
                    "conduction_velocity_mps": float(getattr(self, "conduction_velocity", 0.0)),
                    "p_long_range": float(getattr(self, "p_base_default", 0.0)),
                },
                "bg_mode": str(getattr(self, "bg_mode", "")),
                "neuron_model": str(getattr(self, "neuron_model", "")),
                "plasticity_enabled": bool(getattr(self, "plasticity_enabled", False)),
                "learning_mode": bool(getattr(self, "learning_mode", False)),
            }
            (out_dir / "params_resolved.json").write_text(
                json.dumps(params_resolved, indent=2, sort_keys=True, default=str),
                encoding="utf-8",
            )
        except Exception as e:
            raise RuntimeError(f"Failed to write params_resolved.json: {e}") from e

        # model_version.json: provenance + params hash
        try:
            import datetime as _dt
            import brain_sim as _pkg

            schema_versions = {
                "science_meta": SCIENCE_META_SCHEMA_VERSION,
                "model_version": MODEL_VERSION_SCHEMA_VERSION,
                "priors_used": PRIORS_USED_SCHEMA_VERSION,
                "params_resolved": PARAMS_RESOLVED_SCHEMA_VERSION,
                "cell_params": CELL_PARAMS_SCHEMA_VERSION,
                "spatial_sampling": SPATIAL_SAMPLING_SCHEMA_VERSION,
                "stress_model": STRESS_MODEL_SCHEMA_VERSION,
                "neuromod_model": NEUROMOD_MODEL_SCHEMA_VERSION,
                "neuromod_saturation_report": NEUROMOD_SATURATION_REPORT_SCHEMA_VERSION,
                "anxiety_index_model": ANXIETY_INDEX_MODEL_SCHEMA_VERSION,
                "anxiety_index_uncertainty": ANXIETY_INDEX_UNCERTAINTY_SCHEMA_VERSION,
                "anxiety_index_components": ANXIETY_INDEX_COMPONENTS_SCHEMA_VERSION,
            }
            write_model_version(
                out_dir,
                code_commit=str(getattr(self, "code_commit", "unknown")),
                package_version=str(getattr(_pkg, "__version__", "unknown")),
                schema_versions=schema_versions,
                params_resolved=params_resolved,
                timestamp=_dt.datetime.now().isoformat(),
            )
        except Exception as e:
            raise RuntimeError(f"Failed to write model_version.json: {e}") from e

        # -------------------------
        # S1: cell parameter artifacts
        # -------------------------
        try:
            import json
            from .science.cell_params import write_cell_params, write_cell_params_summary

            cell_payload = {
                "schema_version": CELL_PARAMS_SCHEMA_VERSION,
                "per_population": getattr(self, "_cell_params_by_pop", {}) or {},
            }
            write_cell_params(out_dir, payload=cell_payload)
            # Summary across presets
            counts: Dict[str, int] = {}
            for _k, m in (getattr(self, "_cell_params_by_pop", {}) or {}).items():
                p = str(m.get("preset", "UNKNOWN"))
                counts[p] = counts.get(p, 0) + 1
            summary = {
                "schema_version": CELL_PARAMS_SCHEMA_VERSION,
                "population_counts_by_preset": counts,
            }
            write_cell_params_summary(out_dir, payload=summary)
        except Exception as e:
            raise RuntimeError(f"Failed to write cell_params artifacts: {e}") from e

        # -------------------------
        # S2: spatial sampling artifacts
        # -------------------------
        try:
            from .science.schema import write_spatial_sampling

            payload = {
                "schema_version": SPATIAL_SAMPLING_SCHEMA_VERSION,
                "per_population": getattr(self, "_spatial_sampling_by_pop", {}) or {},
                "note": "Neuron points are synthetic within-region scatter unless mask/mesh sampling is enabled.",
            }
            write_spatial_sampling(out_dir, payload)
        except Exception as e:
            raise RuntimeError(f"Failed to write spatial_sampling.json: {e}") from e

        # -------------------------
        # S3: stress proxy / HPA model artifacts
        # -------------------------
        try:
            from .science.schema import write_stress_model

            proxy_cfg = getattr(self, "stress_proxy_cfg", None)
            proxy_json = proxy_cfg.to_json() if proxy_cfg is not None and hasattr(proxy_cfg, "to_json") else {}
            stress_payload = {
                "schema_version": STRESS_MODEL_SCHEMA_VERSION,
                "tier": str(getattr(self, "stress_tier", "A")),
                "proxy": proxy_json,
                "notes": "Stress proxy is unitless and computed from circuit activity + optional events; not a measured hormone concentration.",
                "external_events": list(getattr(self, "external_stress_events", []) or []),
            }
            # Document HPA mapping if enabled.
            hpa = getattr(getattr(self, "neuromodulators", None), "hpa_axis", None)
            if hpa is not None and bool(getattr(hpa, "enabled", False)):
                stress_payload["hpa"] = {
                    "enabled": True,
                    "export": "hpa_states.npz",
                    "mapping": {"CRH": "S_rise", "ACTH": "S_eff", "Cort": "Cort"},
                }
            write_stress_model(out_dir, stress_payload)
        except Exception as e:
            raise RuntimeError(f"Failed to write stress_model.json: {e}") from e

        # Tier B: export HPA state time series (CRH/ACTH/Cort proxies)
        try:
            hpa = getattr(getattr(self, "neuromodulators", None), "hpa_axis", None)
            if hpa is not None and bool(getattr(hpa, "enabled", False)):
                hs = getattr(self, "_hpa_states", None) or {}
                np.savez(
                    out_dir / "hpa_states.npz",
                    t=np.asarray(hs.get("t", []), dtype=float),
                    CRH=np.asarray(hs.get("CRH", []), dtype=float),
                    ACTH=np.asarray(hs.get("ACTH", []), dtype=float),
                    Cort=np.asarray(hs.get("Cort", []), dtype=float),
                )
        except Exception:
            # Optional; don't fail save if export can't be written.
            pass

        # -------------------------
        # S4: neuromod model + saturation report
        # -------------------------
        try:
            nm = getattr(self, "neuromodulators", None)
            payload = {
                "schema_version": NEUROMOD_MODEL_SCHEMA_VERSION,
                "bounds": {"min": 0.0, "max": 1.0},
                "tonic_phasic": {"enabled": True},
                "kinetics": {
                    "tau_tonic_s": float(getattr(nm, "tau_tonic_s", float(getattr(self.neuromod_cfg, "tau_tonic_s", 120.0)))),
                    "tau_phasic_s": float(getattr(nm, "tau_phasic_s", float(getattr(self.neuromod_cfg, "tau_phasic_s", 5.0)))),
                },
                "notes": "All neuromod variables are unitless proxies. Phasic drive corresponds to projection-based release; tonic corresponds to external baseline inputs. See docs/NEUROMOD_MODEL.md.",
            }
            write_neuromod_model(out_dir, payload)
        except Exception as e:
            raise RuntimeError(f"Failed to write neuromod_model.json: {e}") from e

        try:
            nm = getattr(self, "neuromodulators", None)
            rep = nm.get_saturation_report() if nm is not None and hasattr(nm, "get_saturation_report") else {
                "schema_version": NEUROMOD_SATURATION_REPORT_SCHEMA_VERSION,
                "per_neuromod": {},
                "warnings": [],
            }
            rep = dict(rep)
            rep["schema_version"] = NEUROMOD_SATURATION_REPORT_SCHEMA_VERSION
            write_neuromod_saturation_report(out_dir, rep)
        except Exception as e:
            raise RuntimeError(f"Failed to write neuromod_saturation_report.json: {e}") from e

        # -------------------------
        # S5: anxiety index model + components + uncertainty
        # -------------------------
        try:
            from .science.anxiety_index import AnxietyIndexConfig, compute_index_and_components, compute_uncertainty_bands

            # Model definition artifact
            cfg = getattr(self, "anxiety_index_cfg", None)
            if cfg is None or not isinstance(cfg, AnxietyIndexConfig):
                cfg = AnxietyIndexConfig()

            model_payload = {
                "schema_version": ANXIETY_INDEX_MODEL_SCHEMA_VERSION,
                "mapping_choice": str(getattr(cfg, "mapping", "logistic")),
                "params": cfg.to_json(),
                "label": "Anxiety index (heuristic; arbitrary units)",
                "notes": "Not clinical; see science_meta.json for limitations.",
            }
            write_anxiety_index_model(out_dir, model_payload)

            # Components time series
            rec = getattr(self, "records", None) or {}
            series = {k: np.asarray(v, dtype=float) for k, v in rec.items()}
            idx, comps, contrib = compute_index_and_components(series, cfg=cfg)

            # Uncertainty (optional but enabled by default for transparency)
            n_sweep = int(getattr(self, "anxiety_uncertainty_sweep_n", 12) or 0)
            if n_sweep >= 2 and idx.size > 0:
                lo, hi, meta = compute_uncertainty_bands(series, cfg=cfg, n_sweep=n_sweep, seed=int(getattr(self, "seed", 0) or 0))
                unc_payload = {
                    "schema_version": ANXIETY_INDEX_UNCERTAINTY_SCHEMA_VERSION,
                    "ci_method": meta.get("method"),
                    "seed_sweep_summary": {"n": int(meta.get("n_sweep", n_sweep)), "seed": int(meta.get("seed", 0))},
                    "notes": meta.get("notes"),
                    "arrays_in": "anxiety_index_components.npz (ci_lower/ci_upper)",
                }
                ci_lower = lo
                ci_upper = hi
            else:
                unc_payload = {
                    "schema_version": ANXIETY_INDEX_UNCERTAINTY_SCHEMA_VERSION,
                    "ci_method": "none",
                    "seed_sweep_summary": {"n": int(n_sweep)},
                    "notes": "Uncertainty not computed for this run.",
                }
                ci_lower = np.asarray([], dtype=float)
                ci_upper = np.asarray([], dtype=float)

            write_anxiety_index_uncertainty(out_dir, unc_payload)

            # Store contributions (signed) and normalized comps for interpretability
            from brain_sim.io.safe_np import safe_npz_save

            safe_npz_save(
                out_dir / "anxiety_index_components.npz",
                schema_version=np.asarray([str(ANXIETY_INDEX_COMPONENTS_SCHEMA_VERSION)], dtype=str),
                anxiety_index=np.asarray(idx, dtype=float),
                ci_lower=np.asarray(ci_lower, dtype=float),
                ci_upper=np.asarray(ci_upper, dtype=float),
                amy=np.asarray(contrib.get("amy", []), dtype=float),
                bnst=np.asarray(contrib.get("bnst", []), dtype=float),
                pfc=np.asarray(contrib.get("pfc", []), dtype=float),
                cort=np.asarray(contrib.get("cort", []), dtype=float),
                ne=np.asarray(contrib.get("ne", []), dtype=float),
                ht=np.asarray(contrib.get("ht", []), dtype=float),
                pre_sigmoid_sum=np.asarray(contrib.get("pre_sigmoid_sum", []), dtype=float),
                amy_norm=np.asarray(comps.get("amy", []), dtype=float),
                bnst_norm=np.asarray(comps.get("bnst", []), dtype=float),
                pfc_norm=np.asarray(comps.get("pfc", []), dtype=float),
                cort_norm=np.asarray(comps.get("cort", []), dtype=float),
                ne_norm=np.asarray(comps.get("ne", []), dtype=float),
                ht_norm=np.asarray(comps.get("ht", []), dtype=float),
            )
        except Exception as e:
            raise RuntimeError(f"Failed to write anxiety index artifacts: {e}") from e

        # VAL-01: write validation_report.json for each run.
        try:
            from .validation_report import write_validation_report

            write_validation_report(out_dir)
        except Exception as e:
            raise RuntimeError(f"Failed to write validation_report.json: {e}") from e

        # S6: protocol artifacts (optional)
        if getattr(self, "protocol", None):
            try:
                import json as _json
                (out_dir / "protocol.json").write_text(_json.dumps(self.protocol, indent=2))
                if getattr(self, "_protocol_outcomes", None) is not None:
                    (out_dir / "protocol_outcomes.json").write_text(_json.dumps(self._protocol_outcomes, indent=2))
            except Exception as e:
                record_warning(rec, 'save_run', 'Failed to enumerate metrics for run_manifest.json.', e)

        # -------------------------
        # Phase 1: run_manifest.json (reproducibility)
        # -------------------------
        try:
            import json as _json

            from .science.manifest import write_run_manifest

            # Best-effort snapshots (do not crash if missing).
            params_resolved = {}
            priors_used = {}
            try:
                pr = out_dir / "params_resolved.json"
                if pr.exists():
                    params_resolved = _json.loads(pr.read_text(encoding="utf-8"))
            except Exception as e:
                record_warning(rec, 'save_run', 'Failed to read params_resolved.json (optional).', e)
                params_resolved = {}
            try:
                pu = out_dir / "priors_used.json"
                if pu.exists():
                    priors_used = _json.loads(pu.read_text(encoding="utf-8"))
            except Exception as e:
                record_warning(rec, 'save_run', 'Failed to read priors_used.json (optional).', e)
                priors_used = {}

            # Selected metrics: infer from saved metrics and/or analytics.
            selected_metrics = []
            try:
                if getattr(self, "metrics", None):
                    selected_metrics.extend(sorted([str(k) for k in self.metrics.keys() if str(k) not in ("t", "step")]))
            except Exception as e:
                record_warning(rec, 'save_run', 'Failed to enumerate metrics for run_manifest.json.', e)
            try:
                aj = out_dir / "analytics.json"
                if aj.exists():
                    selected_metrics.append("analytics")
            except Exception as e:
                record_warning(rec, 'save_run', 'Failed to enumerate metrics for run_manifest.json.', e)
            selected_metrics = sorted(list(dict.fromkeys(selected_metrics)))

            project_root = Path(__file__).resolve().parents[1]
            write_run_manifest(
                out_dir,
                project_root=project_root,
                seed=getattr(self, "seed", None),
                run_started_utc=getattr(self, "_run_started_utc", None),
                run_ended_utc=getattr(self, "_run_ended_utc", None),
                runtime_s=getattr(self, "_runtime_s", None),
                params_resolved=params_resolved,
                priors_used=priors_used,
                selected_metrics=selected_metrics,
            )
        except Exception as e:
            record_warning(rec, 'save_run', 'Failed to write run_manifest.json (optional).', e)


        # -------------------------
        # Set 12: treatment validation artifact (unitless proxies)
        # -------------------------
        try:
            import json as _json
            tm = getattr(self, 'treatment_manager', None)
            payload = {
                'schema_version': 1,
                'treatment_active': bool(tm and getattr(tm, 'treatment', None) is not None),
                'treatment_name': getattr(getattr(tm, 'treatment', None), 'name', '') if tm else '',
                'dose_proxy_unitless': float(getattr(getattr(tm, 'treatment', None), 'legacy_continuous_infusion', 0.0)) if tm else 0.0,
                'notes': 'Dose/frequency/intensity are unitless proxies; PK/PD are schematic; not clinically validated.',
            }
            (out_dir / 'treatment_validation.json').write_text(_json.dumps(payload, indent=2, sort_keys=True, default=str), encoding='utf-8')
        except Exception as e:
            record_warning(rec, 'save_run', 'Failed to write treatment_validation.json (optional).', e)
        # -------------------------
        # Phase 5: metrics_schema.json (methods-grade registry)
        # -------------------------
        try:
            from .science.metrics_schema import write_metrics_schema

            write_metrics_schema(out_dir, selected_registry_metrics=None)
        except Exception as e:
            record_warning(rec, 'save_run', 'Failed to write metrics_schema.json (optional).', e)


        return out_dir