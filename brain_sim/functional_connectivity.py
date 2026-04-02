"""Functional connectivity utilities (correlation-based; *not causal*).

This module provides a lightweight, IO-friendly computation of region-level
functional connectivity from simulation outputs.

Design goals:
 - Keep dependencies minimal (NumPy only).
 - Provide confound diagnostics for common drive / global signal.
 - Optionally compute a simple lagged correlation summary.

Important:
Functional connectivity here means *correlation of activity*. It is undirected
and does not imply causation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .analytics_core import SimulationData


def _bin_edges(dur_s: float, bin_s: float) -> np.ndarray:
    n = max(1, int(np.ceil(max(0.0, dur_s) / max(1e-9, bin_s))))
    return np.linspace(0.0, float(dur_s), n + 1, dtype=float)


def _region_masks(data: SimulationData) -> Dict[str, np.ndarray]:
    edges, labels = data.gid_to_region()
    if edges.size < 2:
        return {}
    if not isinstance(data.spikes, np.ndarray) or data.spikes.size == 0:
        return {}
    gids = np.asarray(data.spikes[:, 1], dtype=int)
    idx = np.searchsorted(edges, gids, side="right") - 1
    idx = np.clip(idx, 0, max(0, len(labels) - 1))
    masks: Dict[str, np.ndarray] = {}
    for i, nm in enumerate(labels):
        if nm == "_gap_":
            continue
        masks[str(nm)] = (idx == i)
    return masks


def region_binned_counts(
    data: SimulationData,
    *,
    bin_s: float = 0.05,
    max_regions: int = 64,
) -> Tuple[List[str], np.ndarray]:
    """Return (region_names, M) where M is shape (R, T) binned spike counts."""

    dur_s = float(data.get_duration_s(default=0.0))
    if dur_s <= 0:
        return [], np.zeros((0, 0), dtype=float)
    names = sorted(list((data.regions or {}).keys()))[: int(max_regions)]
    if not names:
        return [], np.zeros((0, 0), dtype=float)

    edges = _bin_edges(dur_s, float(bin_s))
    masks = _region_masks(data)
    ts_all = np.asarray(data.spikes[:, 0], dtype=float) if data.spikes.size else np.asarray([], dtype=float)

    X = []
    for rn in names:
        m = masks.get(rn)
        ts = ts_all[m] if (m is not None and ts_all.size) else np.asarray([], dtype=float)
        counts, _ = np.histogram(ts, bins=edges)
        X.append(counts.astype(float))
    M = np.stack(X, axis=0) if X else np.zeros((0, 0), dtype=float)
    return names, M


def _demean_rows(M: np.ndarray) -> np.ndarray:
    if M.size == 0:
        return M
    return M - np.mean(M, axis=1, keepdims=True)


def _global_signal(M: np.ndarray) -> np.ndarray:
    if M.size == 0:
        return np.zeros((0,), dtype=float)
    return np.mean(M, axis=0)


def _remove_global_signal(M: np.ndarray) -> np.ndarray:
    if M.size == 0:
        return M
    return M - _global_signal(M)[None, :]


def _safe_corrcoef(M: np.ndarray) -> np.ndarray:
    if M.ndim != 2 or M.shape[0] == 0:
        return np.zeros((0, 0), dtype=float)
    if M.shape[1] < 3:
        return np.full((M.shape[0], M.shape[0]), np.nan, dtype=float)
    return np.corrcoef(M)


def _pc1_var_fraction(M: np.ndarray) -> float:
    if M.size == 0 or M.shape[1] < 3 or M.shape[0] < 2:
        return float("nan")
    X = M - np.mean(M, axis=1, keepdims=True)
    C = np.cov(X)
    try:
        w = np.linalg.eigvalsh(C)
    except Exception:
        return float("nan")
    w = np.sort(np.asarray(w, dtype=float))[::-1]
    tot = float(np.sum(w))
    return float(w[0] / tot) if tot > 0 else float("nan")


def confound_report(
    M_raw: np.ndarray,
    corr_raw: np.ndarray,
    *,
    corr_gsr: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Return diagnostics suggesting common-drive/global-signal confounds."""

    rep: Dict[str, Any] = {
        "schema_version": 1,
        "common_drive_flag": False,
        "signals": {},
        "warnings": [],
        "notes": "Heuristics only. High values suggest common input/global signal may inflate correlations.",
    }

    if M_raw.size == 0 or corr_raw.size == 0:
        rep["warnings"].append("No activity data available for confound checks.")
        return rep

    g = _global_signal(M_raw)
    gv = float(np.var(g))
    rv = float(np.mean(np.var(M_raw, axis=1))) if M_raw.shape[0] else float("nan")
    rep["signals"]["global_var_fraction"] = float(gv / rv) if (rv and rv > 0) else float("nan")
    rep["signals"]["pc1_var_fraction"] = _pc1_var_fraction(M_raw)

    if corr_raw.ndim == 2 and corr_raw.shape[0] >= 2:
        C = corr_raw.copy()
        np.fill_diagonal(C, np.nan)
        rep["signals"]["mean_abs_corr"] = float(np.nanmean(np.abs(C)))

    if corr_gsr is not None and isinstance(corr_gsr, np.ndarray) and corr_gsr.size:
        C2 = corr_gsr.copy()
        np.fill_diagonal(C2, np.nan)
        rep["signals"]["mean_abs_corr_after_gsr"] = float(np.nanmean(np.abs(C2)))
        try:
            rep["signals"]["mean_abs_corr_delta_gsr"] = float(
                rep["signals"].get("mean_abs_corr", float("nan"))
                - rep["signals"]["mean_abs_corr_after_gsr"]
            )
        except Exception:
            pass

    pc1 = rep["signals"].get("pc1_var_fraction")
    gvf = rep["signals"].get("global_var_fraction")
    mad = rep["signals"].get("mean_abs_corr")
    drop = rep["signals"].get("mean_abs_corr_delta_gsr", 0.0)

    if isinstance(pc1, float) and pc1 == pc1 and pc1 > 0.55:
        rep["warnings"].append("PC1 explains >55% of across-region variance (possible global/common-drive component).")
    if isinstance(gvf, float) and gvf == gvf and gvf > 0.40:
        rep["warnings"].append("Global signal variance is high relative to regional variance (possible common input).")
    if isinstance(mad, float) and mad == mad and mad > 0.35:
        rep["warnings"].append("Mean absolute correlation is high; interpret as functional coupling only.")
    if isinstance(drop, float) and drop == drop and drop > 0.12:
        rep["warnings"].append("Global-signal removal substantially reduced correlations (global signal likely confound).")

    rep["common_drive_flag"] = bool(rep["warnings"])  # any warning triggers flag
    return rep


def lagged_correlation_max(
    M: np.ndarray,
    *,
    max_lag_bins: int,
    bin_s: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute max correlation over lags for each pair.

    Returns (max_corr, argmax_lag_s) each NxN.
    Lag is positive when j lags i (i leads j).
    """

    R, T = M.shape
    if R == 0 or T < 3:
        return np.full((R, R), np.nan), np.full((R, R), np.nan)

    X = M - np.mean(M, axis=1, keepdims=True)
    s = np.std(X, axis=1, keepdims=True)
    s = np.where(s <= 1e-9, 1.0, s)
    X = X / s

    max_corr = np.full((R, R), np.nan, dtype=float)
    arglag = np.full((R, R), np.nan, dtype=float)
    lags = list(range(-max_lag_bins, max_lag_bins + 1))

    for i in range(R):
        xi = X[i]
        for j in range(R):
            xj = X[j]
            best = 0.0
            best_l = 0
            best_abs = -1.0
            for l in lags:
                if l == 0:
                    a, b = xi, xj
                elif l > 0:
                    a, b = xi[:-l], xj[l:]
                else:
                    a, b = xi[-l:], xj[:l]
                if a.size < 3:
                    continue
                c = float(np.mean(a * b))
                if abs(c) > best_abs:
                    best_abs = abs(c)
                    best = c
                    best_l = l
            max_corr[i, j] = best
            arglag[i, j] = float(best_l) * float(bin_s)
    return max_corr, arglag


def compute_functional_connectivity(
    labels: List[str],
    M_counts: np.ndarray,
    *,
    method: str = "correlation",
    bin_s: float = 0.05,
    global_signal_removal: bool = False,
    max_lag_s: float = 0.2,
) -> Dict[str, Any]:
    """Compute functional connectivity + confound report."""

    method = (method or "correlation").strip().lower()
    M0 = np.asarray(M_counts, dtype=float)
    M = _demean_rows(M0)
    corr_raw = _safe_corrcoef(M)

    corr_used = corr_raw
    corr_gsr = None
    preprocessing = {"demean": True, "global_signal_removal": bool(global_signal_removal)}
    if global_signal_removal:
        Mg = _remove_global_signal(M)
        corr_gsr = _safe_corrcoef(Mg)
        corr_used = corr_gsr

    out: Dict[str, Any] = {
        "schema_version": 1,
        "labels": list(labels),
        "method": "lagged_correlation" if method.startswith("lag") else "correlation",
        "preprocessing": preprocessing,
        "disclaimer": "Functional connectivity (correlation; undirected; not causal).",
    }

    if method.startswith("lag"):
        max_lag_bins = int(np.ceil(max(0.0, float(max_lag_s)) / max(1e-9, float(bin_s))))
        base = _remove_global_signal(M) if global_signal_removal else M
        fc, lag_s = lagged_correlation_max(base, max_lag_bins=max_lag_bins, bin_s=bin_s)
        out["fc_matrix"] = fc
        out["lag_s"] = lag_s
    else:
        out["fc_matrix"] = corr_used

    out["confounds"] = confound_report(M0, corr_raw, corr_gsr=corr_gsr)
    return out
