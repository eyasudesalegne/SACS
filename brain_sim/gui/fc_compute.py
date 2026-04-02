
"""Functional-connectivity computation helpers for the 3D Correlation Graph.

This module is **pure Python + NumPy** (no Qt, no PyVista) so it can be unit tested
headlessly and reused by both GUI and CLI-style tooling.

Core idea
---------
- Mechanistic 3D Brain Network: model-defined wiring (weights/sign/types).
- 3D Correlation Graph: **data-derived** functional connectivity computed from run signals.

No new runtime dependencies are introduced here.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import json
import math
import numpy as np


# -------------------------
# Settings (serializable)
# -------------------------

@dataclass(frozen=True)
class FCPreprocessSettings:
    zscore: bool = True
    detrend: bool = False
    remove_global: bool = False
    smoothing_win: int = 1  # moving-average window in samples (1 = off)


@dataclass(frozen=True)
class FCMetricSettings:
    metric: str = "pearson"  # pearson | spearman | partial_global | lagged
    ridge: float = 1e-3  # used for partial corr / covariance inversion


@dataclass(frozen=True)
class FCRollingSettings:
    enabled: bool = False
    window_s: float = 10.0
    step_s: float = 1.0


@dataclass(frozen=True)
class FCLagSettings:
    enabled: bool = False
    max_lag_s: float = 2.0
    max_pairs: int = 2500  # safety cap for lagged search (pairs)


@dataclass(frozen=True)
class FCSparsifySettings:
    mode: str = "threshold"  # threshold | topk | density | mst
    abs_threshold: float = 0.3
    top_k: int = 8
    density: float = 0.10  # 0..1
    mst_extras: int = 0  # extra strongest edges beyond MST


@dataclass(frozen=True)
class FCViewKey:
    """Cache key for computed matrices (selection is intentionally excluded)."""

    run_id: str
    preprocess: FCPreprocessSettings
    metric: FCMetricSettings
    rolling: FCRollingSettings
    lag: FCLagSettings

    def stable_hash(self) -> str:
        payload = {
            "run_id": self.run_id,
            "preprocess": asdict(self.preprocess),
            "metric": asdict(self.metric),
            "rolling": asdict(self.rolling),
            "lag": asdict(self.lag),
        }
        s = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        import hashlib
        return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


# -------------------------
# Signal extraction
# -------------------------

def list_candidate_signals(records: Optional[Dict[str, Any]]) -> List[str]:
    """Return candidate signal keys from records.npz-style dict.

    We consider 1D numeric arrays with a length matching records['t'].
    """
    if not records:
        return []
    t = np.asarray(records.get("t", []), dtype=float)
    if t.ndim != 1 or t.size < 2:
        return []
    out: List[str] = []
    for k, v in records.items():
        if k == "t":
            continue
        try:
            arr = np.asarray(v, dtype=float).reshape(-1)
        except Exception:
            continue
        if arr.ndim == 1 and arr.size == t.size and np.all(np.isfinite(arr) | ~np.isfinite(arr)):
            out.append(str(k))
    out.sort()
    return out


def build_signal_matrix(
    records: Optional[Dict[str, Any]],
    selected: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Return (t, X, labels) where X is shape (T, N)."""
    if not records:
        return np.zeros((0,), dtype=float), np.zeros((0, 0), dtype=float), []
    t = np.asarray(records.get("t", []), dtype=float).reshape(-1)
    if t.size < 2:
        return t, np.zeros((t.size, 0), dtype=float), []
    cols: List[np.ndarray] = []
    labels: List[str] = []
    for k in selected:
        if k == "t":
            continue
        if k not in records:
            continue
        try:
            x = np.asarray(records[k], dtype=float).reshape(-1)
        except Exception:
            continue
        if x.size != t.size:
            continue
        cols.append(x)
        labels.append(str(k))
    if not cols:
        return t, np.zeros((t.size, 0), dtype=float), []
    X = np.stack(cols, axis=1)  # (T, N)
    return t, X, labels


# -------------------------
# Preprocessing
# -------------------------

def _nanmean(a: np.ndarray, axis: int = 0) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.nanmean(a, axis=axis)


def _nanstd(a: np.ndarray, axis: int = 0) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.nanstd(a, axis=axis)


def preprocess_signals(
    t: np.ndarray,
    X: np.ndarray,
    s: FCPreprocessSettings,
) -> np.ndarray:
    """Apply lightweight preprocessing (NumPy-only)."""
    if X.size == 0:
        return X
    Y = np.asarray(X, dtype=float)

    # Optional smoothing (moving average per column)
    w = int(max(1, s.smoothing_win))
    if w > 1:
        # Causal-ish centered MA using convolution; keep length constant via padding.
        pad = w // 2
        Yp = np.pad(Y, ((pad, pad), (0, 0)), mode="edge")
        kernel = np.ones((w,), dtype=float) / float(w)
        Y = np.vstack([np.convolve(Yp[:, i], kernel, mode="valid") for i in range(Y.shape[1])]).T

    # Detrend: subtract best-fit line per column (stable, no SciPy)
    if s.detrend:
        tt = np.asarray(t, dtype=float)
        if tt.ndim != 1 or tt.size != Y.shape[0]:
            tt = np.arange(Y.shape[0], dtype=float)
        tt = tt - float(tt[0])
        denom = float(np.dot(tt, tt)) + 1e-12
        # slope = (tt·y)/ (tt·tt), intercept absorbed by mean removal
        y_mean = _nanmean(Y, axis=0)
        Yc = Y - y_mean
        slope = (tt[:, None] * Yc).sum(axis=0) / denom
        trend = tt[:, None] * slope[None, :]
        Y = Yc - trend

    # Remove global signal (mean across signals at each time)
    if s.remove_global and Y.shape[1] >= 2:
        g = _nanmean(Y, axis=1)
        Y = Y - g[:, None]

    # Z-score per signal
    if s.zscore:
        mu = _nanmean(Y, axis=0)
        sd = _nanstd(Y, axis=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        Y = (Y - mu) / sd

    return Y


# -------------------------
# Metrics
# -------------------------

def _pearson_corrcoef(X: np.ndarray) -> np.ndarray:
    # X: (T, N)
    if X.shape[1] < 2 or X.shape[0] < 2:
        return np.zeros((X.shape[1], X.shape[1]), dtype=float)
    with np.errstate(invalid="ignore"):
        c = np.corrcoef(X, rowvar=False)
    c = np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)
    return c


def _rankdata_1d(x: np.ndarray) -> np.ndarray:
    # Simple average rank for ties using argsort twice (ties handled approximately).
    # For FC visualization this is sufficient and avoids SciPy.
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, x.size + 1, dtype=float)
    # Tie handling: average ranks for equal values
    xs = x[order]
    i = 0
    while i < xs.size:
        j = i + 1
        while j < xs.size and xs[j] == xs[i]:
            j += 1
        if j - i > 1:
            r = ranks[order[i:j]].mean()
            ranks[order[i:j]] = r
        i = j
    return ranks


def _spearman_corrcoef(X: np.ndarray) -> np.ndarray:
    if X.size == 0:
        return np.zeros((0, 0), dtype=float)
    R = np.zeros_like(X, dtype=float)
    for i in range(X.shape[1]):
        R[:, i] = _rankdata_1d(np.asarray(X[:, i], dtype=float))
    return _pearson_corrcoef(R)


def partial_corr_with_confounds(
    X: np.ndarray,
    C: np.ndarray,
    *,
    ridge: float = 1e-3,
) -> np.ndarray:
    """Partial correlation between columns of X controlling for confounds C.

    Implementation: regress out C (with intercept) from each signal via least squares,
    then compute Pearson correlation on residuals. This avoids large covariance inversions.
    """
    if X.size == 0:
        return np.zeros((0, 0), dtype=float)
    T, N = X.shape
    if C.size == 0:
        return _pearson_corrcoef(X)
    C = np.asarray(C, dtype=float)
    if C.ndim == 1:
        C = C.reshape(T, 1)
    # Add intercept
    A = np.concatenate([np.ones((T, 1), dtype=float), C], axis=1)  # (T, K+1)
    # Ridge-stabilized normal equations
    AtA = A.T @ A
    AtA = AtA + float(ridge) * np.eye(AtA.shape[0], dtype=float)
    AtX = A.T @ X
    beta = np.linalg.solve(AtA, AtX)  # (K+1, N)
    Xhat = A @ beta
    resid = X - Xhat
    return _pearson_corrcoef(resid)


def compute_fc_matrix(
    t: np.ndarray,
    X: np.ndarray,
    preprocess: FCPreprocessSettings,
    metric: FCMetricSettings,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute a functional connectivity matrix and metadata."""
    Y = preprocess_signals(t, X, preprocess)
    meta: Dict[str, Any] = {
        "preprocess": asdict(preprocess),
        "metric": asdict(metric),
        "n_time": int(Y.shape[0]),
        "n_signals": int(Y.shape[1]),
    }

    m = str(metric.metric).strip().lower()
    if m == "pearson":
        return _pearson_corrcoef(Y), meta
    if m == "spearman":
        return _spearman_corrcoef(Y), meta
    if m in ("partial_global", "partial"):
        # Global confound is the mean across signals BEFORE remove_global.
        if Y.shape[1] < 2:
            return _pearson_corrcoef(Y), meta
        # Use the preprocessed signals but WITHOUT global removal as confound; if remove_global is enabled,
        # the confound is near-zero and this becomes similar to Pearson on Y.
        g = np.nanmean(np.asarray(X, dtype=float), axis=1)
        return partial_corr_with_confounds(Y, g, ridge=float(metric.ridge)), meta

    # Fallback to pearson
    return _pearson_corrcoef(Y), meta


# -------------------------
# Rolling connectivity
# -------------------------

def rolling_fc(
    t: np.ndarray,
    X: np.ndarray,
    preprocess: FCPreprocessSettings,
    metric: FCMetricSettings,
    *,
    window_s: float,
    step_s: float,
    max_windows: int = 512,
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    if X.size == 0 or t.size < 2:
        return [], {"n_windows": 0}
    dt = float(np.median(np.diff(t)))
    dt = max(dt, 1e-6)
    w = max(2, int(round(float(window_s) / dt)))
    step = max(1, int(round(float(step_s) / dt)))
    T = X.shape[0]
    wins = []
    idx = 0
    while idx + w <= T and len(wins) < int(max_windows):
        sub_t = t[idx: idx + w]
        sub_X = X[idx: idx + w, :]
        mat, _meta = compute_fc_matrix(sub_t, sub_X, preprocess, metric)
        wins.append(mat)
        idx += step
    meta = {
        "window_s": float(window_s),
        "step_s": float(step_s),
        "dt_est_s": float(dt),
        "window_len": int(w),
        "step_len": int(step),
        "n_windows": int(len(wins)),
        "max_windows": int(max_windows),
    }
    return wins, meta


# -------------------------
# Lagged connectivity
# -------------------------

def lagged_fc_peak(
    t: np.ndarray,
    X: np.ndarray,
    preprocess: FCPreprocessSettings,
    *,
    max_lag_s: float,
    max_pairs: int = 2500,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Compute peak correlation over lags +-L.

    Returns (peak_r, best_lag_steps, meta).
    Safety: only evaluates up to max_pairs pairs (strongest |r| at zero-lag first).
    """
    if X.size == 0 or t.size < 2:
        return np.zeros((0, 0), dtype=float), np.zeros((0, 0), dtype=int), {"n_pairs": 0}
    dt = float(np.median(np.diff(t)))
    dt = max(dt, 1e-6)
    L = int(round(float(max_lag_s) / dt))
    L = max(0, L)

    # Preprocess (zscore is important for lagged corr)
    Y = preprocess_signals(t, X, FCPreprocessSettings(zscore=True, detrend=preprocess.detrend, remove_global=preprocess.remove_global, smoothing_win=preprocess.smoothing_win))
    base = _pearson_corrcoef(Y)
    N = base.shape[0]
    peak = base.copy()
    lag = np.zeros((N, N), dtype=int)

    # Build candidate pairs ordered by |r0|
    pairs: List[Tuple[int, int, float]] = []
    for i in range(N):
        for j in range(i + 1, N):
            pairs.append((i, j, float(abs(base[i, j]))))
    pairs.sort(key=lambda t: t[2], reverse=True)
    pairs = pairs[: int(max_pairs)]

    # Evaluate
    for (i, j, _s) in pairs:
        xi = Y[:, i]
        xj = Y[:, j]
        best_r = float(base[i, j])
        best_l = 0
        # Correlate at integer lags (cheap, bounded)
        for l in range(-L, L + 1):
            if l == 0:
                continue
            if l > 0:
                a = xi[:-l]
                b = xj[l:]
            else:
                ll = -l
                a = xi[ll:]
                b = xj[:-ll]
            if a.size < 3:
                continue
            r = float(np.corrcoef(a, b)[0, 1])
            if abs(r) > abs(best_r):
                best_r = r
                best_l = l
        peak[i, j] = peak[j, i] = best_r
        lag[i, j] = best_l
        lag[j, i] = -best_l

    meta = {
        "dt_est_s": float(dt),
        "max_lag_s": float(max_lag_s),
        "max_lag_steps": int(L),
        "max_pairs": int(max_pairs),
        "n_pairs": int(len(pairs)),
    }
    return peak, lag, meta


# -------------------------
# Sparsification
# -------------------------

def sparsify_edges(
    mat: np.ndarray,
    s: FCSparsifySettings,
    *,
    mask: Optional[np.ndarray] = None,
    seed_index: Optional[int] = None,
    focus_mode: str = "all",  # all | seed | among_selected
    top_k_neighbors: Optional[int] = None,
    max_edges: int = 50_000,
) -> List[Tuple[int, int, float]]:
    """Return list of (i, j, value) edges to render."""
    M = np.asarray(mat, dtype=float)
    n = int(M.shape[0])
    if n < 2:
        return []
    if mask is None:
        mask = np.ones((n,), dtype=bool)
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    if mask.size != n:
        mask = np.ones((n,), dtype=bool)

    # Candidate function to consider an (i,j) pair given focus selection.
    def _pair_ok(i: int, j: int) -> bool:
        if not (mask[i] and mask[j]):
            return False
        if focus_mode == "seed" and seed_index is not None:
            return (i == seed_index) ^ (j == seed_index) or (i == seed_index and j == seed_index)
        if focus_mode == "among_selected":
            return True
        return True

    edges: List[Tuple[int, int, float]] = []
    mode = str(s.mode).lower().strip()

    if mode == "threshold":
        thr = float(s.abs_threshold)
        for i in range(n):
            if not mask[i]:
                continue
            for j in range(i + 1, n):
                if not _pair_ok(i, j):
                    continue
                v = float(M[i, j])
                if abs(v) >= thr:
                    edges.append((i, j, v))

    elif mode == "density":
        # Choose top |r| edges among allowed pairs
        cand: List[Tuple[int, int, float]] = []
        for i in range(n):
            if not mask[i]:
                continue
            for j in range(i + 1, n):
                if not _pair_ok(i, j):
                    continue
                cand.append((i, j, float(M[i, j])))
        cand.sort(key=lambda t: abs(t[2]), reverse=True)
        keep = int(max(0, min(len(cand), round(float(s.density) * len(cand)))))
        edges = cand[:keep]

    elif mode == "topk":
        k = int(max(0, s.top_k))
        # For each node, take top-k neighbors (by |r|)
        pick: set[Tuple[int, int]] = set()
        for i in range(n):
            if not mask[i]:
                continue
            vals: List[Tuple[int, float]] = []
            for j in range(n):
                if i == j:
                    continue
                if j < 0 or j >= n:
                    continue
                if not _pair_ok(min(i, j), max(i, j)):
                    continue
                if not mask[j]:
                    continue
                vals.append((j, float(M[i, j])))
            vals.sort(key=lambda t: abs(t[1]), reverse=True)
            for j, _v in vals[:k]:
                a, b = (i, j) if i < j else (j, i)
                pick.add((a, b))
        edges = [(a, b, float(M[a, b])) for (a, b) in pick]

    elif mode == "mst":
        # MST on distance = 1 - |r| (only among allowed nodes)
        nodes = [i for i in range(n) if mask[i]]
        if len(nodes) < 2:
            return []
        # Prim's algorithm
        in_tree = {nodes[0]}
        remaining = set(nodes[1:])
        mst_edges: List[Tuple[int, int, float]] = []
        while remaining:
            best = None
            best_d = 1e9
            for i in in_tree:
                for j in list(remaining):
                    if not _pair_ok(min(i, j), max(i, j)):
                        continue
                    d = 1.0 - abs(float(M[i, j]))
                    if d < best_d:
                        best_d = d
                        best = (i, j)
            if best is None:
                # disconnected selection; fall back to strongest edge bridging
                j = remaining.pop()
                i = list(in_tree)[0]
                best = (i, j)
            i, j = best
            remaining.discard(j)
            in_tree.add(j)
            a, b = (i, j) if i < j else (j, i)
            mst_edges.append((a, b, float(M[a, b])))
        mst_edges.sort(key=lambda t: abs(t[2]), reverse=True)
        edges = mst_edges
        # add extras
        extras = int(max(0, s.mst_extras))
        if extras > 0:
            cand: List[Tuple[int, int, float]] = []
            used = {(a, b) for a, b, _ in mst_edges}
            for i in nodes:
                for j in nodes:
                    if j <= i:
                        continue
                    if (i, j) in used:
                        continue
                    if not _pair_ok(i, j):
                        continue
                    cand.append((i, j, float(M[i, j])))
            cand.sort(key=lambda t: abs(t[2]), reverse=True)
            edges = mst_edges + cand[:extras]

    else:
        # default
        return sparsify_edges(M, FCSparsifySettings(mode="threshold", abs_threshold=s.abs_threshold, top_k=s.top_k, density=s.density, mst_extras=s.mst_extras),
                             mask=mask, seed_index=seed_index, focus_mode=focus_mode, top_k_neighbors=top_k_neighbors, max_edges=max_edges)

    # Focus: top-k neighbors (for seed mode)
    if focus_mode == "seed" and seed_index is not None and top_k_neighbors is not None and top_k_neighbors > 0:
        # Filter to edges touching seed then keep strongest K
        se = [e for e in edges if e[0] == seed_index or e[1] == seed_index]
        se.sort(key=lambda t: abs(t[2]), reverse=True)
        edges = se[: int(top_k_neighbors)]

    # Safety cap: keep strongest edges
    edges.sort(key=lambda t: abs(t[2]), reverse=True)
    if max_edges > 0:
        edges = edges[: int(max_edges)]
    return edges


# -------------------------
# Multi-run aggregation / delta
# -------------------------

def fc_mean_std_prevalence(
    mats: Sequence[np.ndarray],
    *,
    abs_threshold: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not mats:
        return np.zeros((0, 0), dtype=float), np.zeros((0, 0), dtype=float), np.zeros((0, 0), dtype=float)
    stack = np.stack([np.asarray(m, dtype=float) for m in mats], axis=0)  # (R, N, N)
    mean = np.mean(stack, axis=0)
    std = np.std(stack, axis=0)
    prev = np.mean(np.abs(stack) >= float(abs_threshold), axis=0)
    return mean, std, prev


def fc_delta(b: np.ndarray, a: np.ndarray) -> np.ndarray:
    return np.asarray(b, dtype=float) - np.asarray(a, dtype=float)


# -------------------------
# Rolling summaries (window aggregation)
# -------------------------

def rolling_mean_std(
    wins: Sequence[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute mean/std across rolling windows.

    Kept separate so the GUI can display:
    - the current window matrix
    - the mean FC across windows
    - the std FC across windows

    Prevalence is computed in the GUI because it depends on the user-selected
    |r| threshold and should not force a full recompute.
    """
    if not wins:
        return np.zeros((0, 0), dtype=float), np.zeros((0, 0), dtype=float)
    stack = np.stack([np.asarray(w, dtype=float) for w in wins], axis=0)  # (W, N, N)
    return np.mean(stack, axis=0), np.std(stack, axis=0)
