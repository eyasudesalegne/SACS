from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .plot_utils import can_plot, save_lineplot, save_tornado
from .registry import register
from .types import AnalysisSpec, Json


def _bootstrap_ci(vals: np.ndarray, n_boot: int = 500, alpha: float = 0.05, rng: Optional[np.random.Generator] = None) -> Tuple[float, float]:
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size < 2:
        return (float("nan"), float("nan"))
    rng = rng or np.random.default_rng(0)
    boots = np.empty((n_boot,), dtype=float)
    for i in range(n_boot):
        samp = rng.choice(vals, size=vals.size, replace=True)
        boots[i] = float(np.nanmean(samp))
    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1 - alpha / 2))
    return lo, hi


def _coerce_records_list(obj: Any) -> List[Dict[str, Any]]:
    if isinstance(obj, list) and all(isinstance(x, dict) for x in obj):
        return obj
    if isinstance(obj, dict):
        return [obj]
    return []


def _write_sweep_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    # union keys
    keys: List[str] = sorted({k for r in rows for k in r.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


@register(
    AnalysisSpec(
        name="uncertainty",
        description="Seed/replicate uncertainty summaries (mean/CI), plus optional sensitivity screening. Proxy only.",
        required_signals=("t",),
        default_params={
            "signals": [],
            "bootstrap": 500,
            "plot": True,
        },
    )
)
def uncertainty(ctx: Json) -> Json:
    """Compute uncertainty summaries from multiple replicate record dicts.

    Expected context:
      ctx['context']['replicates']: list[records_dict]
    Optionally:
      ctx['context']['replicate_ids']: list[str]
      ctx['context']['sensitivity']: {'samples': list[dict], 'outcomes': list[float]}

    This analysis does NOT run simulations; it summarizes already-produced data.
    """

    records = ctx.get("records") or {}
    params = ctx.get("params") or {}
    context = ctx.get("context") or {}
    plots_dir = context.get("plots_dir")
    run_dir = context.get("run_dir")

    base_t = np.asarray(records.get("t", []), dtype=float)
    if base_t.size < 3:
        return {"status": "skipped", "reason": "missing/short t"}

    reps = _coerce_records_list(context.get("replicates"))
    if not reps:
        return {
            "status": "skipped",
            "reason": "no replicates provided (context.replicates)",
            "interpretation": "Provide replicate records to compute uncertainty summaries.",
        }

    rep_ids = context.get("replicate_ids")
    if not (isinstance(rep_ids, list) and len(rep_ids) == len(reps)):
        rep_ids = [f"rep{i}" for i in range(len(reps))]

    signals: List[str] = list(params.get("signals") or [])
    if not signals:
        # infer numeric 1D signals common to all reps
        cand = [k for k in records.keys() if k != "t"]
        for k in cand:
            ok = True
            for r in reps:
                try:
                    arr = np.asarray(r.get(k, []), dtype=float)
                    if arr.ndim != 1:
                        ok = False
                        break
                except Exception:
                    ok = False
                    break
            if ok:
                signals.append(k)
        signals = signals[:6]

    n_boot = int(params.get("bootstrap", 500) or 500)
    rng = np.random.default_rng(0)

    report: Json = {
        "status": "ok",
        "n_replicates": int(len(reps)),
        "signals": {},
        "units": "unitless/proxy",
        "interpretation": "Uncertainty summaries across replicates/seeds; proxy only; not clinically validated.",
    }

    sweep_rows: List[Dict[str, Any]] = []

    for s in signals:
        aucs: List[float] = []
        peaks: List[float] = []
        # time-series aggregation only if all have identical t
        ts_stack: List[np.ndarray] = []
        t_ok = True
        for rid, r in zip(rep_ids, reps):
            tt = np.asarray(r.get("t", []), dtype=float)
            xx = np.asarray(r.get(s, []), dtype=float)
            if tt.size != base_t.size or xx.size != base_t.size or not np.allclose(tt, base_t, atol=1e-9, rtol=0):
                t_ok = False
            if xx.size == base_t.size and base_t.size > 1:
                auc = float(np.trapz(xx, base_t))
                pk = float(np.nanmax(xx))
                aucs.append(auc)
                peaks.append(pk)
                sweep_rows.append({"replicate": rid, "signal": s, "auc": auc, "peak": pk})
            if t_ok and xx.size == base_t.size:
                ts_stack.append(xx)

        auc_arr = np.asarray(aucs, dtype=float)
        peak_arr = np.asarray(peaks, dtype=float)

        auc_ci = _bootstrap_ci(auc_arr, n_boot=n_boot, rng=rng)
        peak_ci = _bootstrap_ci(peak_arr, n_boot=n_boot, rng=rng)

        sig_rep: Json = {
            "auc": {
                "mean": float(np.nanmean(auc_arr)) if auc_arr.size else None,
                "std": float(np.nanstd(auc_arr)) if auc_arr.size else None,
                "ci95": [auc_ci[0], auc_ci[1]] if np.isfinite(auc_ci[0]) else None,
                "n": int(auc_arr.size),
            },
            "peak": {
                "mean": float(np.nanmean(peak_arr)) if peak_arr.size else None,
                "std": float(np.nanstd(peak_arr)) if peak_arr.size else None,
                "ci95": [peak_ci[0], peak_ci[1]] if np.isfinite(peak_ci[0]) else None,
                "n": int(peak_arr.size),
            },
        }

        if t_ok and ts_stack:
            X = np.vstack(ts_stack)
            mu = np.nanmean(X, axis=0)
            sd = np.nanstd(X, axis=0)
            sig_rep["timeseries"] = {
                "mean": mu.tolist(),
                "std": sd.tolist(),
                "t": base_t.tolist(),
            }
            if bool(params.get("plot", True)) and can_plot():
                save_lineplot(
                    out_dir=plots_dir,
                    fname=f"uncertainty_{s}.png",
                    x=base_t,
                    y=mu,
                    title=f"Uncertainty mean: {s}",
                    xlabel="t (s)",
                    ylabel="proxy",
                    band=sd,
                    recipe_recorder=context.get("recipe_recorder"),
                    recipe={
                        "analysis": "uncertainty",
                        "plot_kind": "line_band",
                        "title": f"Uncertainty mean: {s}",
                        "params": params,
                        "inputs": {"signal": s, "kind": "mean±std"},
                    },
                )

        report["signals"][s] = sig_rep

    # Write sweep results CSV if run_dir available
    if run_dir is not None:
        try:
            _write_sweep_csv(Path(run_dir) / "sweep_results.csv", sweep_rows)
        except Exception:
            pass

    # Sensitivity screening (optional)
    sens = context.get("sensitivity")
    if isinstance(sens, dict) and isinstance(sens.get("samples"), list) and isinstance(sens.get("outcomes"), list):
        samples = sens.get("samples")
        outcomes = np.asarray(sens.get("outcomes"), dtype=float)
        if len(samples) == outcomes.size and outcomes.size >= 3:
            # score each param by abs Spearman corr
            param_names = sorted({k for row in samples if isinstance(row, dict) for k in row.keys()})
            ranks: List[Tuple[str, float]] = []
            for p in param_names:
                vals = np.asarray([float(row.get(p, float("nan"))) for row in samples], dtype=float)
                m = np.isfinite(vals) & np.isfinite(outcomes)
                if m.sum() < 3:
                    continue
                vx = vals[m]
                vy = outcomes[m]
                # Spearman via rank correlation
                rx = np.argsort(np.argsort(vx))
                ry = np.argsort(np.argsort(vy))
                if np.std(rx) < 1e-9 or np.std(ry) < 1e-9:
                    continue
                corr = float(np.corrcoef(rx, ry)[0, 1])
                ranks.append((p, abs(corr)))
            ranks.sort(key=lambda x: x[1], reverse=True)
            report["sensitivity"] = {
                "method": "spearman_abs",
                "ranking": [{"param": p, "score": float(sc)} for p, sc in ranks],
                "interpretation": "Cheap screening (abs Spearman rank correlation); exploratory.",
            }
            if bool(params.get("plot", True)) and can_plot() and ranks:
                save_tornado(
                    out_dir=plots_dir,
                    fname="sensitivity_tornado.png",
                    labels=[p for p, _ in ranks[:10]],
                    values=[sc for _, sc in ranks[:10]],
                    title="Sensitivity screening (abs Spearman)",
                    xlabel="score (0–1)",
                    recipe_recorder=context.get("recipe_recorder"),
                    recipe={
                        "analysis": "uncertainty",
                        "plot_kind": "tornado",
                        "title": "Sensitivity screening (abs Spearman)",
                        "params": params,
                        "inputs": {"kind": "spearman_abs"},
                    },
                )

    return report
