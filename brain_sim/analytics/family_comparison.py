from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .io import safe_json_save
from .plot_utils import ensure_plots_dir, set_matplotlib_headless
from .registry import register
from .types import AnalysisSpec, Json


def _as_seed_list(obj: Any) -> List[Dict[str, Any]]:
    if obj is None:
        return []
    if isinstance(obj, list):
        return [o for o in obj if isinstance(o, dict)]
    if isinstance(obj, dict):
        return [obj]
    return []


def _metric_summary(t: np.ndarray, x: np.ndarray) -> Dict[str, float]:
    x = np.asarray(x, dtype=float)
    t = np.asarray(t, dtype=float)
    out: Dict[str, float] = {}
    out["mean"] = float(np.nanmean(x))
    out["median"] = float(np.nanmedian(x))
    out["var"] = float(np.nanvar(x))
    out["peak"] = float(np.nanmax(x))
    out["t_peak"] = float(t[int(np.nanargmax(x))]) if t.size == x.size and x.size else float("nan")
    if t.size == x.size and t.size > 1:
        out["auc"] = float(np.trapz(x, t))
    else:
        out["auc"] = float("nan")
    return out


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size < 2 or b.size < 2:
        return float("nan")
    va = np.nanvar(a, ddof=1)
    vb = np.nanvar(b, ddof=1)
    pooled = np.sqrt(((a.size - 1) * va + (b.size - 1) * vb) / max(a.size + b.size - 2, 1))
    if pooled == 0 or not np.isfinite(pooled):
        return float("nan")
    return float((np.nanmean(b) - np.nanmean(a)) / pooled)


def _bootstrap_ci(deltas: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    deltas = np.asarray(deltas, dtype=float)
    deltas = deltas[np.isfinite(deltas)]
    if deltas.size == 0:
        return (float("nan"), float("nan"))
    if deltas.size == 1:
        v = float(deltas[0])
        return (v, v)
    idx = rng.integers(0, deltas.size, size=(n_boot, deltas.size))
    samples = np.nanmean(deltas[idx], axis=1)
    lo = float(np.nanquantile(samples, alpha / 2))
    hi = float(np.nanquantile(samples, 1 - alpha / 2))
    return lo, hi


@register(
    AnalysisSpec(
        name="comparison_effects",
        description="Exploratory baseline vs condition comparison + effect sizes (proxy only).",
        required_signals=("t",),
        default_params={
            "signal": None,
            "bootstrap_n": 2000,
            "alpha": 0.05,
            "permutation_n": 0,  # OFF by default
        },
    )
)
def comparison_effects(ctx: Json) -> Json:
    """Compare baseline vs condition from ctx['context'].

    Expected inputs (any of):
    - context['baseline_records'], context['condition_records'] as dict or list[dict]

    Each dict is a records mapping with at least t and the chosen signal.
    """

    params = ctx.get("params") or {}
    context = ctx.get("context") or {}
    run_dir = Path(ctx.get("run_dir") or ".")

    baseline_list = _as_seed_list(context.get("baseline_records"))
    condition_list = _as_seed_list(context.get("condition_records"))

    out: Json = {
        "status": "ok",
        "units": "unitless/proxy",
        "interpretation": "Exploratory comparison statistics; not clinically validated.",
        "warnings": [],
    }

    if not baseline_list or not condition_list:
        out["status"] = "skipped"
        out["warnings"].append("baseline_records and/or condition_records missing; skipping comparison.")
        return out

    # pick signal
    sig = params.get("signal")
    if not sig:
        # find first common 1D numeric signal
        common = set(baseline_list[0].keys()) & set(condition_list[0].keys())
        common.discard("t")
        for k in sorted(common):
            try:
                xb = np.asarray(baseline_list[0][k], dtype=float)
                xc = np.asarray(condition_list[0][k], dtype=float)
                if xb.ndim == 1 and xc.ndim == 1 and xb.size and xc.size:
                    sig = k
                    break
            except Exception:
                continue
    if not sig:
        out["status"] = "skipped"
        out["warnings"].append("No common numeric signal found between baseline and condition.")
        return out

    # seed-level metrics
    def per_seed_metrics(recs: Dict[str, Any]) -> Dict[str, float]:
        t = np.asarray(recs.get("t", []), dtype=float)
        x = np.asarray(recs.get(sig, []), dtype=float)
        if t.size != x.size or x.size < 2:
            return {"mean": float("nan"), "median": float("nan"), "var": float("nan"), "auc": float("nan"), "peak": float("nan"), "t_peak": float("nan")}
        return _metric_summary(t, x)

    base_m = [per_seed_metrics(r) for r in baseline_list]
    cond_m = [per_seed_metrics(r) for r in condition_list]
    n = min(len(base_m), len(cond_m))
    if n == 0:
        out["status"] = "skipped"
        out["warnings"].append("No valid seed metrics available.")
        return out

    # align seeds by index (simple; caller can provide same ordering)
    deltas: Dict[str, np.ndarray] = {}
    for key in ["mean", "median", "auc", "peak", "t_peak", "var"]:
        deltas[key] = np.asarray([cond_m[i].get(key, np.nan) - base_m[i].get(key, np.nan) for i in range(n)], dtype=float)

    # effect sizes across seeds
    d_mean = _cohens_d(
        np.asarray([base_m[i].get("mean", np.nan) for i in range(n)], dtype=float),
        np.asarray([cond_m[i].get("mean", np.nan) for i in range(n)], dtype=float),
    )

    lo, hi = _bootstrap_ci(deltas["auc"], n_boot=int(params.get("bootstrap_n", 2000)), alpha=float(params.get("alpha", 0.05)))

    out.update(
        {
            "signal": sig,
            "n_seeds": int(n),
            "delta": {k: float(np.nanmean(v)) for k, v in deltas.items()},
            "delta_seed_values": {k: v.tolist() for k, v in deltas.items()},
            "cohens_d_mean": d_mean,
            "bootstrap_ci": {"metric": "delta_auc", "alpha": float(params.get("alpha", 0.05)), "low": lo, "high": hi},
        }
    )

    # Write required outputs
    report_path = safe_json_save(run_dir / "comparison_report.json", out)
    summary_md = (
        f"# Comparison summary (proxy only)\n\n"
        f"Signal: **{sig}**\n\n"
        f"Seeds compared: **{n}**\n\n"
        f"ΔAUC (mean across seeds): **{out['delta']['auc']:.4g}** (bootstrap {100*(1-float(params.get('alpha',0.05))):.0f}% CI: [{lo:.4g}, {hi:.4g}])\n\n"
        f"Cohen's d (mean): **{d_mean:.4g}**\n\n"
        f"**Interpretation:** {out['interpretation']}\n"
    )
    (run_dir / "comparison_summary.md").write_text(summary_md, encoding="utf-8")

    # Plots (optional)
    try:
        set_matplotlib_headless()
        import matplotlib.pyplot as plt

        plots_dir = ensure_plots_dir(run_dir)
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.set_title(f"ΔAUC across seeds (signal={sig})")
        ax.set_xlabel("seed index")
        ax.set_ylabel("ΔAUC (condition - baseline)")
        ax.plot(np.arange(n), deltas["auc"], marker="o", linestyle="-")
        fig.tight_layout()
        out_path = plots_dir / "comparison_delta_auc.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        out["plots"] = ["plots/comparison_delta_auc.png"]
        rec = context.get("recipe_recorder")
        if rec is not None:
            rec.record(
                analysis="comparison_effects",
                output_path=out_path,
                title=f"ΔAUC across seeds (signal={sig})",
                plot_kind="delta_auc",
                params=params,
                inputs={"signal": sig, "n_seeds": int(n)},
            )
    except Exception as e:
        out["warnings"].append(f"Plotting skipped: {type(e).__name__}: {e}")

    out["artifacts"] = ["comparison_report.json", "comparison_summary.md"]
    return out
