"""Build a compact, cost-controlled payload from a run directory.

This module is intentionally deterministic and conservative: it reads existing
run artifacts (if present) and summarizes them into a small JSON payload.

Design goals:
- Robust: missing/corrupt artifacts do not crash payload generation.
- Cheap: never include full arrays; include downsampled series only on demand.
- Reproducible: include which files were used and truncation warnings.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


MAX_PAYLOAD_BYTES_DEFAULT = 60_000


def build_ai_payload(run_dir: Path, deep_dive: bool) -> dict:
    """Build a compact payload for AI analysis.

    Parameters
    ----------
    run_dir:
        Run folder containing artifacts.
    deep_dive:
        If True, include downsampled (<=300 points) series for up to 3 signals.

    Returns
    -------
    dict
        JSON-serializable payload.
    """
    run_dir = Path(run_dir)

    used_files: List[str] = []
    warnings: List[str] = []
    trunc_warnings: List[str] = []

    payload: Dict[str, Any] = {
        "run_dir": str(run_dir),
        "run_id": run_dir.name,
        "deep_dive": bool(deep_dive),
        "artifacts": {},
        "key_metrics": {},
        "series": {},
        "_used_files": used_files,
        "_warnings": warnings,
    }

    # ---- JSON helpers ----
    def read_json(name: str) -> Optional[dict]:
        p = run_dir / name
        if not p.exists():
            return None
        try:
            used_files.append(name)
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            warnings.append(f"Failed to read {name}: {e}")
            return None

    def put_artifact_summary(key: str, obj: Any) -> None:
        if obj is not None:
            payload["artifacts"][key] = obj

    # ---- validation ----
    put_artifact_summary("validation_report", read_json("validation_report.json"))

    # ---- meta/config ----
    meta = read_json("science_meta.json")
    params_resolved = read_json("params_resolved.json")
    if meta is None and params_resolved is None:
        # some runs store priors_used/params_resolved/other meta
        params_resolved = read_json("params_resolved.json")
    if meta is not None:
        put_artifact_summary("science_meta", _shallow_compact(meta, max_items=120))
    if params_resolved is not None:
        put_artifact_summary("params_resolved", _shallow_compact(params_resolved, max_items=160))

    # ---- connectome provenance (summarize only) ----
    cp = read_json("connectome_provenance.json")
    if cp is not None:
        put_artifact_summary("connectome", summarize_connectome_provenance(cp))

    # ---- plasticity model ----
    pm = read_json("plasticity_model.json")
    if pm is not None:
        put_artifact_summary("plasticity_model", _shallow_compact(pm, max_items=120))

    # ---- functional connectivity ----
    fc = read_json("functional_connectivity.json")
    if fc is not None:
        put_artifact_summary("functional_connectivity", summarize_functional_connectivity(fc))

    # ---- weight fitting + sensitivity (summaries) ----
    wfr = read_json("weight_fit_report.json")
    if wfr is not None:
        put_artifact_summary("weight_fit", summarize_weight_fit_report(wfr))

    sr = read_json("sensitivity_report.json")
    if sr is not None:
        put_artifact_summary("sensitivity", summarize_sensitivity_report(sr))

    # ---- records.npz key metrics ----
    records_npz = run_dir / "records.npz"
    if records_npz.exists():
        try:
            used_files.append("records.npz")
            with np.load(records_npz, allow_pickle=False) as z:
                t = z["t"] if "t" in z.files else None
                signals = ["anxiety_index", "amy_rate_hz", "pfc_rate_hz"]
                for sig in signals:
                    if sig in z.files:
                        arr = np.asarray(z[sig]).astype(float)
                        payload["key_metrics"][sig] = summarize_series(arr, t=t)
                if deep_dive:
                    # include downsampled series for up to 3 signals (priority order)
                    for sig in signals:
                        if sig in z.files and len(payload["series"]) < 3:
                            arr = np.asarray(z[sig]).astype(float)
                            payload["series"][sig] = downsample_series(arr, t=t, max_points=300)
        except Exception as e:
            warnings.append(f"Failed to read records.npz: {e}")

    # ---- Enforce payload size limits ----
    payload_bytes = _payload_size_bytes(payload)
    if payload_bytes > MAX_PAYLOAD_BYTES_DEFAULT:
        trunc_warnings.append(
            f"Payload size {payload_bytes} bytes exceeds {MAX_PAYLOAD_BYTES_DEFAULT}; truncating."
        )
        # 1) drop deep dive series first
        if payload.get("series"):
            payload["series"] = {}
            trunc_warnings.append("Removed downsampled series to reduce payload size.")
        payload_bytes = _payload_size_bytes(payload)

        # 2) reduce connectome edge lists
        conn = payload.get("artifacts", {}).get("connectome")
        if isinstance(conn, dict):
            for k in ("top_weight_edges", "lowest_confidence_edges"):
                if isinstance(conn.get(k), list) and len(conn[k]) > 10:
                    conn[k] = conn[k][:10]
                    trunc_warnings.append(f"Truncated connectome.{k} to 10 entries.")
        payload_bytes = _payload_size_bytes(payload)

        if payload_bytes > MAX_PAYLOAD_BYTES_DEFAULT and isinstance(conn, dict):
            # more aggressive
            for k in ("top_weight_edges", "lowest_confidence_edges"):
                if isinstance(conn.get(k), list) and len(conn[k]) > 5:
                    conn[k] = conn[k][:5]
                    trunc_warnings.append(f"Truncated connectome.{k} to 5 entries.")

        # 3) trim FC top pairs
        fc_s = payload.get("artifacts", {}).get("functional_connectivity")
        if isinstance(fc_s, dict) and isinstance(fc_s.get("top_pairs"), list):
            if len(fc_s["top_pairs"]) > 15:
                fc_s["top_pairs"] = fc_s["top_pairs"][:15]
                trunc_warnings.append("Truncated functional_connectivity.top_pairs to 15 entries.")

        payload_bytes = _payload_size_bytes(payload)
        if payload_bytes > MAX_PAYLOAD_BYTES_DEFAULT and isinstance(conn, dict):
            # last resort: minimal connectome summary
            conn.pop("top_weight_edges", None)
            conn.pop("lowest_confidence_edges", None)
            trunc_warnings.append("Removed connectome edge lists as a last resort.")


        payload_bytes = _payload_size_bytes(payload)
        if payload_bytes > MAX_PAYLOAD_BYTES_DEFAULT:
            # Final safeguard: truncate very long strings anywhere in payload.
            before = payload_bytes
            payload = _truncate_long_strings(payload, max_len=500)
            payload_bytes = _payload_size_bytes(payload)
            trunc_warnings.append(
                f"Truncated long strings (max_len=500) to reduce payload from {before} to {payload_bytes} bytes."
            )

    if trunc_warnings:
        payload["_truncation_warnings"] = trunc_warnings

    return payload



def _truncate_long_strings(obj: Any, *, max_len: int = 500) -> Any:
    """Recursively truncate long strings in JSON-like structures."""
    if isinstance(obj, str):
        if len(obj) > max_len:
            return obj[:max_len] + "…"
        return obj
    if isinstance(obj, dict):
        return {k: _truncate_long_strings(v, max_len=max_len) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_truncate_long_strings(v, max_len=max_len) for v in obj]
    return obj


def summarize_series(x: np.ndarray, t: Optional[np.ndarray] = None) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)] if x.size else x
    if x.size == 0:
        return {"n": 0}

    n = int(x.size)
    start = float(x[0])
    end = float(x[-1])
    mean = float(np.mean(x))
    std = float(np.std(x))
    xmin = float(np.min(x))
    xmax = float(np.max(x))

    # slope: mean(last 20%) - mean(first 20%), normalized by duration if time exists
    k = max(1, int(0.2 * n))
    early = float(np.mean(x[:k]))
    late = float(np.mean(x[-k:]))
    delta = late - early
    slope_per_s: Optional[float] = None
    duration_s: Optional[float] = None
    if t is not None:
        try:
            t = np.asarray(t, dtype=float)
            if t.size >= 2 and np.isfinite(t[0]) and np.isfinite(t[-1]):
                duration_s = float(t[-1] - t[0])
                if duration_s and duration_s > 1e-12:
                    slope_per_s = float(delta / duration_s)
        except Exception:
            pass

    out = {
        "n": n,
        "start": start,
        "end": end,
        "mean": mean,
        "std": std,
        "min": xmin,
        "max": xmax,
        "early_mean": early,
        "late_mean": late,
        "delta_early_to_late": float(delta),
    }
    if duration_s is not None:
        out["duration_s"] = duration_s
    if slope_per_s is not None:
        out["slope_per_s"] = slope_per_s
    return out


def downsample_series(x: np.ndarray, t: Optional[np.ndarray], max_points: int = 300) -> dict:
    x = np.asarray(x, dtype=float)
    n = int(x.size)
    if n == 0:
        return {"t": [], "y": []}
    if n <= max_points:
        idx = np.arange(n)
    else:
        idx = np.linspace(0, n - 1, max_points).round().astype(int)
        idx = np.unique(idx)

    y = x[idx]
    if t is not None:
        tt = np.asarray(t, dtype=float)
        if tt.size == n:
            tt = tt[idx]
            return {"t": tt.tolist(), "y": y.tolist(), "n": n, "downsampled_to": int(y.size)}
    return {"t": None, "y": y.tolist(), "n": n, "downsampled_to": int(y.size)}


def summarize_connectome_provenance(cp: dict) -> dict:
    edges = cp.get("edges") or cp.get("edge_list") or []
    if not isinstance(edges, list):
        return {"edge_count": None}

    def edge_weight(e: dict) -> float:
        w = e.get("weight")
        try:
            return float(w)
        except Exception:
            return float("nan")

    def edge_conf(e: dict) -> float:
        c = e.get("confidence")
        try:
            return float(c)
        except Exception:
            return float("nan")

    # Filter edges with valid weight
    valid_edges = [e for e in edges if isinstance(e, dict)]
    w_sorted = sorted(valid_edges, key=lambda e: abs(edge_weight(e)), reverse=True)
    c_sorted = sorted(valid_edges, key=lambda e: edge_conf(e))

    def slim(e: dict) -> dict:
        return {
            "pre": e.get("pre"),
            "post": e.get("post"),
            "sign": e.get("sign"),
            "weight": e.get("weight"),
            "confidence": e.get("confidence"),
            "citations": _safe_list(e.get("citations"), max_len=8),
        }

    out = {
        "edge_count": len(valid_edges),
        "top_weight_edges": [slim(e) for e in w_sorted[:15]],
        "lowest_confidence_edges": [slim(e) for e in c_sorted[:15]],
    }
    # Add optional high-level fields if present
    for k in ("schema_version", "source", "notes"):
        if k in cp:
            out[k] = cp.get(k)
    return out


def summarize_functional_connectivity(fc: dict) -> dict:
    out: Dict[str, Any] = {
        "method": fc.get("method") or fc.get("fc_method"),
        "preprocessing": fc.get("preprocessing") or fc.get("preprocess"),
        "confounds": fc.get("confounds") or fc.get("confound_report"),
        "top_pairs": [],
    }

    # Compute top pairs only if matrix is present and small enough.
    m = fc.get("matrix") or fc.get("fc_matrix")
    labels = fc.get("labels") or fc.get("regions")
    if isinstance(m, list) and isinstance(labels, list):
        try:
            mat = np.asarray(m, dtype=float)
            n = mat.shape[0]
            if mat.ndim == 2 and mat.shape[0] == mat.shape[1] and 2 <= n <= 25:
                pairs = []
                for i in range(n):
                    for j in range(i + 1, n):
                        v = float(mat[i, j])
                        if np.isfinite(v):
                            pairs.append((abs(v), v, labels[i], labels[j]))
                pairs.sort(reverse=True, key=lambda x: x[0])
                out["top_pairs"] = [
                    {"a": a, "b": b, "r": float(r)} for _, r, a, b in pairs[:20]
                ]
        except Exception:
            pass

    # Keep tiny matrices only
    if isinstance(m, list):
        try:
            mat = np.asarray(m, dtype=float)
            if mat.size <= 12 * 12:
                out["matrix_small"] = m
                out["labels"] = labels
        except Exception:
            pass
    return _shallow_compact(out, max_items=140)


def summarize_weight_fit_report(wfr: dict) -> dict:
    out: Dict[str, Any] = {
        "objective": wfr.get("objective") or wfr.get("best_objective"),
        "fit_quality": wfr.get("fit_quality"),
        "bounds": wfr.get("bounds"),
        "targets": wfr.get("targets"),
    }
    fitted = wfr.get("fitted_weights") or wfr.get("weights")
    if isinstance(fitted, dict):
        # Keep only a small subset: top absolute changes if available
        items = list(fitted.items())
        out["fitted_weights_count"] = len(items)
        out["fitted_weights_sample"] = dict(items[:12])
    return _shallow_compact(out, max_items=160)


def summarize_sensitivity_report(sr: dict) -> dict:
    out: Dict[str, Any] = {
        "method": sr.get("method"),
        "delta_rel": sr.get("delta_rel"),
        "ranking": [],
    }
    ranking = sr.get("ranking") or sr.get("influences") or sr.get("tornado")
    if isinstance(ranking, list):
        out["ranking"] = ranking[:20]
    return _shallow_compact(out, max_items=160)


def _safe_list(x: Any, max_len: int) -> list:
    if not isinstance(x, list):
        return []
    return x[:max_len]


def _payload_size_bytes(payload: dict) -> int:
    try:
        return len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    except Exception:
        # fallback rough
        return len(str(payload).encode("utf-8"))


def _shallow_compact(obj: Any, max_items: int = 120) -> Any:
    """Best-effort compaction for dicts/lists to keep payload small."""
    if isinstance(obj, dict):
        out = {}
        for i, (k, v) in enumerate(obj.items()):
            if i >= max_items:
                out["_truncated"] = True
                break
            out[k] = _shallow_compact(v, max_items=max_items)
        return out
    if isinstance(obj, list):
        return [_shallow_compact(v, max_items=max_items) for v in obj[:max_items]]
    return obj
