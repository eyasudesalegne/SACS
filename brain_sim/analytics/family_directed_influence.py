from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .io import safe_json_save, safe_npz_save_wrapper
from .plot_utils import can_plot, set_matplotlib_headless
from .registry import register
from .types import AnalysisSpec, Json


def _as_1d(records: Dict[str, Any], key: str) -> np.ndarray:
    try:
        return np.asarray(records.get(key, []), dtype=float).reshape(-1)
    except Exception:
        return np.asarray([], dtype=float)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or b.size < 3:
        return float("nan")
    if not np.isfinite(a).any() or not np.isfinite(b).any():
        return float("nan")
    a = a - np.nanmean(a)
    b = b - np.nanmean(b)
    sa = float(np.nanstd(a))
    sb = float(np.nanstd(b))
    if sa == 0.0 or sb == 0.0 or not np.isfinite(sa) or not np.isfinite(sb):
        return float("nan")
    return float(np.nanmean(a * b) / (sa * sb))


def _best_lag_xcorr(x: np.ndarray, y: np.ndarray, max_lag_steps: int) -> Tuple[int, float]:
    """Return (lag, corr) maximizing absolute correlation.

    lag>0 means x leads y by lag steps (x shifted earlier).
    """
    best_lag = 0
    best_val = float("nan")
    best_abs = -1.0
    n = min(x.size, y.size)
    if n < 5:
        return best_lag, float("nan")
    x = x[:n]
    y = y[:n]
    for lag in range(-max_lag_steps, max_lag_steps + 1):
        if lag < 0:
            a = x[-lag:]
            b = y[: n + lag]
        elif lag > 0:
            a = x[: n - lag]
            b = y[lag:]
        else:
            a = x
            b = y
        c = _safe_corr(a, b)
        if not np.isfinite(c):
            continue
        ac = abs(c)
        if ac > best_abs:
            best_abs = ac
            best_val = c
            best_lag = lag
    return best_lag, float(best_val)


@register(
    AnalysisSpec(
        name="directed_influence",
        description="Lagged cross-correlation influence (schematic; not causal).",
        required_signals=("t",),
        default_params={
            "signals": None,
            "max_lag_s": 0.5,
            "top_k": 20,
            "plot": False,
        },
    )
)
def directed_influence(ctx: Json) -> Json:
    records = ctx.get("records") or {}
    t = _as_1d(records, "t")
    params = ctx.get("params") or {}
    run_dir = Path((ctx.get("context") or {}).get("run_dir", ctx.get("run_dir", ".")))
    plots_dir = Path((ctx.get("context") or {}).get("plots_dir", run_dir / "plots"))
    plots_dir.mkdir(parents=True, exist_ok=True)

    if t.size < 5:
        rep: Json = {"status": "skipped", "reason": "Not enough samples"}
        safe_json_save(run_dir / "directed_influence.json", rep)
        return rep

    dt = float(np.nanmedian(np.diff(t))) if t.size > 1 else float("nan")
    if not np.isfinite(dt) or dt <= 0:
        rep = {"status": "skipped", "reason": "Invalid dt"}
        safe_json_save(run_dir / "directed_influence.json", rep)
        return rep

    max_lag_s = float(params.get("max_lag_s", 0.5))
    max_lag_steps = max(1, int(round(max_lag_s / dt)))

    # Choose signals: by default, use 1D numeric signals excluding 't'.
    sigs: List[str] = list(params.get("signals") or [])
    if not sigs:
        for k, v in records.items():
            if k == "t":
                continue
            try:
                x = np.asarray(v, dtype=float)
                if x.ndim == 1 and x.size == t.size:
                    sigs.append(k)
            except Exception:
                continue
    sigs = sigs[:30]  # guard

    if len(sigs) < 2:
        rep = {"status": "skipped", "reason": "Need at least 2 signals"}
        safe_json_save(run_dir / "directed_influence.json", rep)
        return rep

    X = np.vstack([_as_1d(records, k)[: t.size] for k in sigs]).astype(float)
    n = X.shape[0]

    lag_mat = np.zeros((n, n), dtype=int)
    val_mat = np.full((n, n), np.nan, dtype=float)

    edges: List[Dict[str, Any]] = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            lag, corr = _best_lag_xcorr(X[i], X[j], max_lag_steps=max_lag_steps)
            lag_mat[i, j] = int(lag)
            val_mat[i, j] = float(corr)
            if np.isfinite(corr):
                edges.append(
                    {
                        "source": sigs[i],
                        "target": sigs[j],
                        "lag_steps": int(lag),
                        "lag_s": float(lag * dt),
                        "corr": float(corr),
                        "abs_corr": float(abs(corr)),
                    }
                )

    edges.sort(key=lambda e: e.get("abs_corr", -1.0), reverse=True)
    top_k = int(params.get("top_k", 20))

    # Save matrices as safe NPZ
    safe_npz_save_wrapper(
        run_dir / "directed_influence_matrices.npz",
        node_names=np.asarray(sigs, dtype=str),
        lag_steps=lag_mat,
        corr=val_mat,
    )

    rep = {
        "status": "ok",
        "dt": dt,
        "max_lag_s": max_lag_s,
        "max_lag_steps": int(max_lag_steps),
        "nodes": sigs,
        "top_edges": edges[:top_k],
        "disclaimer": (
            "Lagged correlation is an exploratory influence heuristic; "
            "it does not establish causal biological relationships."
        ),
    }
    safe_json_save(run_dir / "directed_influence.json", rep)

    if bool(params.get("plot", False)) and can_plot():
        set_matplotlib_headless()
        try:
            import matplotlib.pyplot as plt

            fig = plt.figure()
            ax = fig.add_subplot(111)
            im = ax.imshow(val_mat, vmin=-1, vmax=1)
            ax.set_title("Directed influence (lagged corr)")
            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            ax.set_xticklabels(sigs, rotation=90, fontsize=6)
            ax.set_yticklabels(sigs, fontsize=6)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            out = plots_dir / "directed_influence_matrix.png"
            fig.tight_layout()
            fig.savefig(out, dpi=160)
            plt.close(fig)
            rec = context.get("recipe_recorder")
            if rec is not None:
                rec.record(
                    analysis="directed_influence",
                    output_path=out,
                    title="Directed influence (lagged corr)",
                    plot_kind="matrix",
                    params=params,
                    inputs={"nodes": sigs},
                )
        except Exception:
            pass

    return rep

