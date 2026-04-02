from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .io import safe_json_save
from .plot_utils import can_plot, ensure_plots_dir, set_matplotlib_headless
from .registry import register
from .types import AnalysisSpec, Json


def _auc(t: np.ndarray, x: np.ndarray) -> float:
    if t.size < 2 or x.size != t.size:
        return float("nan")
    return float(np.trapz(x, t))


def _stat(t: np.ndarray, x: np.ndarray, which: str) -> float:
    which = (which or "mean").strip().lower()
    if which == "mean":
        return float(np.nanmean(x))
    if which == "auc":
        return _auc(t, x)
    if which == "peak":
        return float(np.nanmax(x))
    raise ValueError(f"Unknown stat '{which}' (expected mean/auc/peak)")


def _load_targets(run_dir: Path, ctx: Dict[str, Any]) -> Dict[str, Any] | None:
    # context override
    if isinstance(ctx.get("calibration_targets"), dict):
        return ctx.get("calibration_targets")
    p = run_dir / "calibration_targets.json"
    if p.exists():
        import json

        return json.loads(p.read_text(encoding="utf-8"))
    return None


def _fit_scales(
    t: np.ndarray,
    records: Dict[str, Any],
    targets: List[Dict[str, Any]],
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Fit per-signal scale multipliers to match target stats.

    This is intentionally lightweight: it does not modify simulation internals.
    It produces a report that can be used to guide parameter tuning.
    """

    fitted: Dict[str, float] = {}
    per_target: List[Dict[str, Any]] = []

    for row in targets:
        sig = str(row.get("signal"))
        stat = str(row.get("stat", "mean"))
        goal = float(row.get("target"))
        lo = float(row.get("lower", 0.1))
        hi = float(row.get("upper", 10.0))

        x = np.asarray(records.get(sig, []), dtype=float)
        base = _stat(t, x, stat)
        if not np.isfinite(base) or abs(base) < 1e-12:
            scale = 1.0
            pred = float("nan")
        else:
            # closed-form scale for linear scaling: scale*base ~ goal
            scale = goal / base
            scale = float(np.clip(scale, lo, hi))
            pred = float(scale * base)

        fitted[sig] = scale
        per_target.append(
            {
                "signal": sig,
                "stat": stat,
                "target": goal,
                "base_value": base,
                "fitted_scale": scale,
                "predicted": pred,
                "residual": None if not np.isfinite(pred) else float(pred - goal),
                "bounds": {"lower": lo, "upper": hi},
            }
        )

    return fitted, per_target


@register(
    AnalysisSpec(
        name="calibration",
        description="Calibration-to-targets (bounded, schematic tuning aid). Writes weight_fit_report.json.",
        required_signals=("t",),
        default_params={"plot": True},
    )
)
def calibration(ctx: Json) -> Json:
    """Calibration-to-targets (schematic).

    Reads `calibration_targets.json` from the run directory (or context override) and
    fits simple per-signal scale multipliers so selected summary statistics match
    user-provided targets.

    Output is a *guidance report* (not biological inference).
    """

    records = ctx.get("records") or {}
    context = (ctx.get("context") or {}) if isinstance(ctx.get("context"), dict) else {}
    params = ctx.get("params") or {}
    run_dir = Path(ctx.get("run_dir") or context.get("run_dir") or ".").resolve()

    t = np.asarray(records.get("t", []), dtype=float)
    if t.size < 2:
        rep = {
            "status": "skipped",
            "reason": "missing_or_short_timebase",
            "disclaimer": "Calibration is schematic guidance only; not biological inference.",
        }
        safe_json_save(run_dir / "weight_fit_report.json", rep)
        return rep

    target_doc = _load_targets(run_dir, context)
    if not isinstance(target_doc, dict) or not isinstance(target_doc.get("targets"), list):
        rep = {
            "status": "skipped",
            "reason": "missing_calibration_targets",
            "expected_format": {
                "targets": [
                    {
                        "signal": "anxiety_index",
                        "stat": "mean|auc|peak",
                        "target": 1.0,
                        "lower": 0.1,
                        "upper": 10.0,
                    }
                ]
            },
            "disclaimer": "Calibration is schematic guidance only; not biological inference.",
        }
        safe_json_save(run_dir / "weight_fit_report.json", rep)
        return rep

    targets: List[Dict[str, Any]] = list(target_doc.get("targets") or [])

    fitted, per_target = _fit_scales(t, records, targets)
    residuals = [row.get("residual") for row in per_target if isinstance(row.get("residual"), (int, float))]
    rmse = float(math.sqrt(float(np.nanmean(np.square(np.asarray(residuals, dtype=float)))))) if residuals else float("nan")

    rep = {
        "status": "ok",
        "method": "per_signal_scale_closed_form",
        "targets_path": str((run_dir / "calibration_targets.json").name),
        "fitted_params": {"scale_by_signal": fitted},
        "per_target": per_target,
        "fit_quality": {"rmse": rmse},
        "disclaimer": (
            "Calibration ≠ biological inference. This is a schematic, bounded tuning aid "
            "that adjusts simple scale multipliers on summary statistics only."
        ),
    }

    safe_json_save(run_dir / "weight_fit_report.json", rep)

    # Residual plot (optional)
    if bool(params.get("plot", True)) and can_plot() and per_target:
        try:
            set_matplotlib_headless()
            import matplotlib.pyplot as plt

            plots_dir = ensure_plots_dir(run_dir)
            labels = [f"{r['signal']}:{r['stat']}" for r in per_target]
            res = [0.0 if r.get("residual") is None else float(r.get("residual")) for r in per_target]

            fig = plt.figure(figsize=(max(6, 0.6 * len(labels)), 3.5))
            ax = fig.add_subplot(111)
            ax.bar(range(len(labels)), res)
            ax.axhline(0.0)
            ax.set_title("Calibration residuals (predicted - target)")
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
            ax.set_ylabel("residual")
            fig.tight_layout()
            out = plots_dir / "calibration_residuals.png"
            fig.savefig(out, dpi=160)
            plt.close(fig)

            rec = context.get("recipe_recorder")
            if rec is not None:
                rec.record(
                    analysis="calibration",
                    output_path=out,
                    title="Calibration residuals (predicted - target)",
                    plot_kind="bar",
                    params=params,
                    inputs={"n_targets": len(per_target)},
                )

            rep["plots"] = ["plots/calibration_residuals.png"]
        except Exception:
            pass

    return rep
