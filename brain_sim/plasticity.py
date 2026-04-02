from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Literal, Mapping, Optional

import numpy as np

PlasticityMode = Literal["stdp_pair", "three_factor", "off"]


@dataclass
class GateClip:
    min: float = -1.0
    max: float = 1.0

    @staticmethod
    def from_dict(d: dict) -> "GateClip":
        cfg = GateClip()
        if not isinstance(d, dict):
            return cfg
        cfg.min = float(d.get("min", cfg.min))
        cfg.max = float(d.get("max", cfg.max))
        if cfg.max < cfg.min:
            cfg.max = cfg.min
        return cfg


@dataclass
class ThreeFactorConfig:
    """Three-factor plasticity configuration.

    Eligibility trace is maintained per synapse block (scalar).
    Weight update: Δw = lr * gate(t) * elig(t) * dt
    """
    elig_tau_s: float = 0.25
    lr: float = 1e-3
    gate_weights: Dict[str, float] = field(default_factory=lambda: {"DA": 1.0, "NE": 0.0, "5HT": 0.0, "Cort": 0.0})
    gate_clip: GateClip = field(default_factory=GateClip)

    @staticmethod
    def from_dict(d: dict) -> "ThreeFactorConfig":
        cfg = ThreeFactorConfig()
        if not isinstance(d, dict):
            return cfg
        cfg.elig_tau_s = float(d.get("elig_tau_s", cfg.elig_tau_s))
        cfg.lr = float(d.get("lr", cfg.lr))
        if isinstance(d.get("gate_weights"), dict):
            gw = dict(cfg.gate_weights)
            for k, v in d.get("gate_weights", {}).items():
                if k in gw:
                    gw[k] = float(v)
            cfg.gate_weights = gw
        if isinstance(d.get("gate_clip"), dict):
            cfg.gate_clip = GateClip.from_dict(d.get("gate_clip", {}))
        if cfg.elig_tau_s <= 0:
            cfg.elig_tau_s = 1e-3
        if cfg.lr < 0:
            cfg.lr = 0.0
        return cfg


@dataclass
class InhibitoryPlasticityConfig:
    """Vogels-like inhibitory stabilization.

    We maintain a block-level EMA estimate of postsynaptic firing rate r_post (Hz).
    When inhibitory presynaptic spikes occur, all outgoing inhibitory weights for those
    presynaptic neurons are updated:

        Δw_I = lr * (r_post - target_hz)

    (So if post rate is above target, inhibition strengthens.)
    """
    enabled: bool = True
    target_hz: float = 2.0
    lr: float = 1e-4
    ema_tau_s: float = 0.25

    @staticmethod
    def from_dict(d: dict) -> "InhibitoryPlasticityConfig":
        cfg = InhibitoryPlasticityConfig()
        if not isinstance(d, dict):
            return cfg
        cfg.enabled = bool(d.get("enabled", cfg.enabled))
        cfg.target_hz = float(d.get("target_hz", cfg.target_hz))
        cfg.lr = float(d.get("lr", cfg.lr))
        cfg.ema_tau_s = float(d.get("ema_tau_s", cfg.ema_tau_s))
        if cfg.target_hz < 0:
            cfg.target_hz = 0.0
        if cfg.lr < 0:
            cfg.lr = 0.0
        if cfg.ema_tau_s <= 0:
            cfg.ema_tau_s = 1e-3
        return cfg


@dataclass
class PlasticityConfig:
    mode: PlasticityMode = "stdp_pair"
    three_factor: ThreeFactorConfig = field(default_factory=ThreeFactorConfig)
    inhibitory: InhibitoryPlasticityConfig = field(default_factory=InhibitoryPlasticityConfig)

    @staticmethod
    def from_dict(d: dict) -> "PlasticityConfig":
        cfg = PlasticityConfig()
        if not isinstance(d, dict):
            return cfg
        mode = d.get("mode", cfg.mode)
        if mode in {"stdp_pair", "three_factor", "off"}:
            cfg.mode = mode
        if isinstance(d.get("three_factor"), dict):
            cfg.three_factor = ThreeFactorConfig.from_dict(d.get("three_factor", {}))
        if isinstance(d.get("inhibitory"), dict):
            cfg.inhibitory = InhibitoryPlasticityConfig.from_dict(d.get("inhibitory", {}))
        return cfg


class PlasticityController:
    """Thin orchestration layer for plasticity modes.

    The simulation loop can use this to compute a neuromodulatory gate scalar and
    decide which SynapseMatrix update hooks to call.
    """

    def __init__(self, cfg: PlasticityConfig):
        self.cfg = cfg

    @property
    def mode(self) -> PlasticityMode:
        return self.cfg.mode

    def compute_gate(self, neuromodulator) -> float:
        """Compute scalar gate m(t) = Σ_k w_k * signal_k(t), then clip."""
        if self.cfg.mode != "three_factor":
            return 0.0

        if neuromodulator is None or not hasattr(neuromodulator, "get_gate_signals"):
            return 0.0

        signals: Mapping[str, float] = neuromodulator.get_gate_signals()
        m = 0.0
        for k, w in self.cfg.three_factor.gate_weights.items():
            try:
                m += float(w) * float(signals.get(k, 0.0))
            except Exception:
                continue
        lo = float(self.cfg.three_factor.gate_clip.min)
        hi = float(self.cfg.three_factor.gate_clip.max)
        return float(np.clip(m, lo, hi))
