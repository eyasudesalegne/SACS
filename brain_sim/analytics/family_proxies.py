from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np

from .io import safe_json_save, safe_npz_save_wrapper
from .plot_utils import maybe_save_lineplot
from .registry import register
from .types import AnalysisSpec, Json


def _as_1d(records: Mapping[str, Any], key: str) -> np.ndarray:
    try:
        x = np.asarray(records.get(key, []), dtype=float)
        return x.reshape(-1)
    except Exception:
        return np.asarray([], dtype=float)


def _zscore(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    m = float(np.nanmean(x))
    s = float(np.nanstd(x))
    if not np.isfinite(s) or s == 0.0:
        return x * 0.0
    return (x - m) / s


@register(
    AnalysisSpec(
        name="proxy_indices",
        description="Composite proxy indices (schematic; not clinical).",
        required_signals=("t",),
        default_params={
            "signals": None,
            "definitions": {
                "threat_avoidance": {
                    "type": "linear",
                    "terms": {"amy_rate_hz": 1.0, "bnst_rate_hz": 1.0, "pfc_rate_hz": -1.0},
                    "normalize": "zscore",
                },
                "recovery": {
                    "type": "linear",
                    "terms": {"control_efficacy": 1.0, "anxiety_index": -1.0},
                    "normalize": "zscore",
                },
                "instability": {
                    "type": "linear",
                    "terms": {"arousal": 1.0, "threat_sensitivity": 1.0},
                    "normalize": "zscore",
                },
            },
            "plot": False,
        },
    )
)
def proxy_indices(ctx: Json) -> Json:
    """Compute composite proxy indices from available time-series.

    Notes
    -----
    - These are schematic composite proxies (hypothesis generator).
    - They are NOT clinically validated and must be interpreted cautiously.
    """

    records = ctx.get("records") or {}
    t = _as_1d(records, "t")
    params = ctx.get("params") or {}
    defs: Dict[str, Any] = dict(params.get("definitions") or {})
    do_plot = bool(params.get("plot", False))

    run_dir = Path((ctx.get("context") or {}).get("run_dir", ctx.get("run_dir", ".")))
    plots_dir = Path((ctx.get("context") or {}).get("plots_dir", run_dir / "plots"))
    plots_dir.mkdir(parents=True, exist_ok=True)

    report: Json = {
        "status": "ok",
        "n": int(t.size),
        "indices": {},
        "disclaimer": (
            "Composite indices are schematic proxies for exploration only; "
            "not clinically validated and not biological inference."
        ),
    }

    if t.size < 2:
        report["status"] = "skipped"
        report["reason"] = "Not enough time points"
        return report

    # Compute each proxy index.
    ts_out: Dict[str, np.ndarray] = {}
    for name, spec in defs.items():
        try:
            stype = (spec or {}).get("type", "linear")
            if stype != "linear":
                report["indices"][name] = {"status": "skipped", "reason": f"Unsupported type '{stype}'"}
                continue

            terms: Dict[str, float] = dict((spec or {}).get("terms") or {})
            if not terms:
                report["indices"][name] = {"status": "skipped", "reason": "No terms"}
                continue

            y = np.zeros_like(t, dtype=float)
            missing: List[str] = []
            for k, w in terms.items():
                x = _as_1d(records, k)
                if x.size != t.size:
                    missing.append(k)
                    continue
                y = y + float(w) * x

            if missing and len(missing) == len(terms):
                report["indices"][name] = {"status": "skipped", "reason": f"Missing signals: {missing}"}
                continue

            norm = (spec or {}).get("normalize", None)
            if norm == "zscore":
                y_out = _zscore(y)
            elif norm in (None, "none"):
                y_out = y
            else:
                report["indices"][name] = {"status": "skipped", "reason": f"Unknown normalize '{norm}'"}
                continue

            ts_out[name] = y_out
            report["indices"][name] = {
                "status": "ok",
                "terms": terms,
                "normalize": norm,
                "mean": float(np.nanmean(y_out)),
                "std": float(np.nanstd(y_out)),
                "min": float(np.nanmin(y_out)),
                "max": float(np.nanmax(y_out)),
                "units": "unitless/proxy",
                "interpretation": "Higher/lower indicates relative change in the proxy definition; exploratory only.",
                "missing_terms": missing,
            }
        except Exception as e:
            report["indices"][name] = {"status": "error", "error": f"{type(e).__name__}: {e}"}

    # Persist time-series to NPZ (safe dtypes only)
    if ts_out:
        arrays: Dict[str, np.ndarray] = {"t": t.astype(float)}
        for k, v in ts_out.items():
            arrays[k] = np.asarray(v, dtype=float)
        safe_npz_save_wrapper(run_dir / "proxy_timeseries.npz", **arrays)

        if do_plot:
            # Plot all proxies on one plot for quick comparison.
            maybe_save_lineplot(
                t,
                ts_out,
                plots_dir / "proxy_indices.png",
                title="Proxy indices (schematic)",
                ylabel="unitless/proxy",
                recipe_recorder=context.get("recipe_recorder"),
                recipe={
                    "analysis": "proxy_indices",
                    "plot_kind": "multi_line",
                    "title": "Proxy indices (schematic)",
                    "params": params,
                    "inputs": {"signals": list(ts_out.keys())},
                },
            )

    # Also write a stable filename for downstream tooling
    safe_json_save(run_dir / "proxy_scores.json", report)
    return report

