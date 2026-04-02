from __future__ import annotations

"""Anxiety index definition (S5).

Goal
----
Replace pseudo-precision from hard thresholds with a transparent, parameterized
logistic mapping and provide:

* Component contribution terms (AMY/BNST/PFC/Cort/NE/5HT)
* Optional uncertainty bands (CI) via a lightweight post-hoc sweep

This index is a **heuristic, unitless proxy** intended for hypothesis
exploration and demos. It is not clinical.
"""

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np


def _clip01(x: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(x, dtype=float), 0.0, 1.0)


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class AnxietyIndexConfig:
    """Config for the heuristic anxiety index."""

    mapping: str = "logistic"  # logistic | learned (placeholder)

    # Weighted sum: w_amy*amy + w_bnst*bnst - w_pfc*pfc + w_cort*cort + w_ne*ne - w_ht*ht
    weights: Dict[str, float] | None = None

    midpoint: float = 0.0
    slope: float = 3.0
    bias: float = 0.0

    amy_rate_band_hz: float = 15.0
    pfc_rate_band_hz: float = 15.0
    bnst_rate_band_hz: float = 10.0

    neuromod_base: float = 0.2
    neuromod_span: float = 0.3

    clamp_min: float = 0.0
    clamp_max: float = 1.0

    def __post_init__(self) -> None:
        if self.weights is None:
            self.weights = {
                "amy": 1.0,
                "bnst": 0.8,
                "pfc": 1.8,
                # Principled Set 11 calibration: stronger (negative) control term for PFC.
                "cort": 0.5,
                "ne": 0.4,
                "ht": 0.4,
            }

    def to_json(self) -> Dict[str, Any]:
        return {
            "mapping": self.mapping,
            "weights": dict(self.weights or {}),
            "logistic": {
                "midpoint": float(self.midpoint),
                "slope": float(self.slope),
                "bias": float(self.bias),
                "clamp": {"min": float(self.clamp_min), "max": float(self.clamp_max)},
            },
            "normalization": {
                "amy_rate_band_hz": float(self.amy_rate_band_hz),
                "pfc_rate_band_hz": float(self.pfc_rate_band_hz),
                "bnst_rate_band_hz": float(self.bnst_rate_band_hz),
                "neuromod_base": float(self.neuromod_base),
                "neuromod_span": float(self.neuromod_span),
            },
            "notes": "Heuristic, unitless index. Not clinically validated.",
        }


def _nm_to_01(x: np.ndarray, base: float, span: float) -> np.ndarray:
    span = float(max(span, 1e-6))
    return _clip01(0.5 + (np.asarray(x, dtype=float) - float(base)) / span * 0.5)


def compute_components_from_series(
    series: Mapping[str, np.ndarray],
    cfg: Optional[AnxietyIndexConfig] = None,
) -> Dict[str, np.ndarray]:
    """Compute normalized component terms (each in ~[0,1]) from recorded series."""

    cfg = cfg or AnxietyIndexConfig()

    amy = np.asarray(series.get("amy_rate_hz", np.zeros(0)), dtype=float)
    pfc = np.asarray(series.get("pfc_rate_hz", np.zeros_like(amy)), dtype=float)
    bnst = np.asarray(series.get("bnst_rate_hz", np.zeros_like(amy)), dtype=float)
    cort = np.asarray(series.get("cort", np.zeros_like(amy)), dtype=float)
    ne = np.asarray(series.get("ne", np.zeros_like(amy)), dtype=float)
    ht = np.asarray(series.get("ht", np.zeros_like(amy)), dtype=float)

    amy_n = _clip01(amy / max(cfg.amy_rate_band_hz, 1e-6))
    pfc_n = _clip01(pfc / max(cfg.pfc_rate_band_hz, 1e-6))
    bnst_n = _clip01(bnst / max(cfg.bnst_rate_band_hz, 1e-6))

    cort_n = _nm_to_01(cort, cfg.neuromod_base, cfg.neuromod_span)
    ne_n = _nm_to_01(ne, cfg.neuromod_base, cfg.neuromod_span)
    ht_n = _nm_to_01(ht, cfg.neuromod_base, cfg.neuromod_span)

    return {"amy": amy_n, "bnst": bnst_n, "pfc": pfc_n, "cort": cort_n, "ne": ne_n, "ht": ht_n}


def compute_index_from_components(
    comps: Mapping[str, np.ndarray],
    cfg: Optional[AnxietyIndexConfig] = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Compute anxiety index series and contribution terms."""

    cfg = cfg or AnxietyIndexConfig()
    w = dict(cfg.weights or {})

    c_amy = float(w.get("amy", 0.0)) * np.asarray(comps.get("amy", 0.0), dtype=float)
    c_bnst = float(w.get("bnst", 0.0)) * np.asarray(comps.get("bnst", 0.0), dtype=float)
    c_pfc = -float(w.get("pfc", 0.0)) * np.asarray(comps.get("pfc", 0.0), dtype=float)
    c_cort = float(w.get("cort", 0.0)) * np.asarray(comps.get("cort", 0.0), dtype=float)
    c_ne = float(w.get("ne", 0.0)) * np.asarray(comps.get("ne", 0.0), dtype=float)
    c_ht = -float(w.get("ht", 0.0)) * np.asarray(comps.get("ht", 0.0), dtype=float)

    x = c_amy + c_bnst + c_pfc + c_cort + c_ne + c_ht + float(cfg.bias)
    z = float(cfg.slope) * (x - float(cfg.midpoint))
    idx = sigmoid(z)
    idx = np.clip(idx, float(cfg.clamp_min), float(cfg.clamp_max))
    return idx, {
        "amy": c_amy,
        "bnst": c_bnst,
        "pfc": c_pfc,
        "cort": c_cort,
        "ne": c_ne,
        "ht": c_ht,
        "pre_sigmoid_sum": x,
    }


def compute_index_and_components(
    series: Mapping[str, np.ndarray],
    cfg: Optional[AnxietyIndexConfig] = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    comps = compute_components_from_series(series, cfg=cfg)
    idx, contrib = compute_index_from_components(comps, cfg=cfg)
    return idx, comps, contrib


def compute_uncertainty_bands(
    series: Mapping[str, np.ndarray],
    cfg: Optional[AnxietyIndexConfig] = None,
    n_sweep: int = 12,
    seed: int = 0,
    weight_sigma: float = 0.08,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Compute 95% CI bands via perturbation sweep of mapping weights.

    This intentionally does *not* rerun the full simulator.
    It quantifies mapping sensitivity only.
    """

    cfg = cfg or AnxietyIndexConfig()
    rng = np.random.default_rng(int(seed))
    base_w = dict(cfg.weights or {})

    comps = compute_components_from_series(series, cfg=cfg)
    samples = []
    for _ in range(int(max(2, n_sweep))):
        w = {}
        for k, v in base_w.items():
            eps = float(rng.normal(0.0, float(weight_sigma)))
            w[k] = float(v) * float(max(0.0, 1.0 + eps))
        cfg_i = AnxietyIndexConfig(
            mapping=cfg.mapping,
            weights=w,
            midpoint=cfg.midpoint,
            slope=cfg.slope,
            bias=cfg.bias,
            amy_rate_band_hz=cfg.amy_rate_band_hz,
            pfc_rate_band_hz=cfg.pfc_rate_band_hz,
            bnst_rate_band_hz=cfg.bnst_rate_band_hz,
            neuromod_base=cfg.neuromod_base,
            neuromod_span=cfg.neuromod_span,
            clamp_min=cfg.clamp_min,
            clamp_max=cfg.clamp_max,
        )
        idx_i, _ = compute_index_from_components(comps, cfg=cfg_i)
        samples.append(idx_i)

    S = np.asarray(samples, dtype=float)
    lo = np.percentile(S, 2.5, axis=0)
    hi = np.percentile(S, 97.5, axis=0)
    meta = {
        "method": "mapping_weight_perturbation_sweep",
        "n_sweep": int(S.shape[0]),
        "weight_sigma": float(weight_sigma),
        "seed": int(seed),
        "percentiles": [2.5, 97.5],
        "notes": "CI reflects uncertainty of heuristic mapping only (no simulation reruns).",
    }
    return lo, hi, meta
