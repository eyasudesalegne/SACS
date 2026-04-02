from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .io import safe_json_save, safe_npz_save
from .plot_utils import ensure_plots_dir, set_matplotlib_headless
from .registry import register
from .types import AnalysisSpec, Json


def _collect_node_signals(records: Dict[str, Any]) -> Tuple[List[str], np.ndarray]:
    """Treat each 1D numeric signal (excluding 't') as a node time series."""
    t = np.asarray(records.get("t", []), dtype=float)
    names: List[str] = []
    series: List[np.ndarray] = []
    for k, v in records.items():
        if k == "t":
            continue
        try:
            x = np.asarray(v, dtype=float)
        except Exception:
            continue
        if x.ndim == 1 and t.size and x.size == t.size and np.isfinite(np.nanmean(x)):
            names.append(k)
            series.append(np.nan_to_num(x, nan=float(np.nanmean(x))))
    if not series:
        return [], np.empty((0, 0), dtype=float)
    X = np.vstack(series)  # (n_nodes, T)
    return names, X


def _corr_matrix(X: np.ndarray) -> np.ndarray:
    if X.size == 0:
        return np.empty((0, 0), dtype=float)
    C = np.corrcoef(X)
    C = np.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0)
    C = np.clip(C, -1.0, 1.0)
    return C


def _sliding_fc(X: np.ndarray, win: int, step: int) -> np.ndarray:
    n, T = X.shape
    if win <= 1 or T < win:
        return np.empty((0, n, n), dtype=float)
    mats: List[np.ndarray] = []
    for s in range(0, T - win + 1, max(step, 1)):
        mats.append(_corr_matrix(X[:, s : s + win]))
    return np.stack(mats, axis=0) if mats else np.empty((0, n, n), dtype=float)


def _graph_metrics_from_adj(adj: np.ndarray) -> Dict[str, Any]:
    n = int(adj.shape[0])
    out: Dict[str, Any] = {"n_nodes": n}
    # basic degree
    deg = np.sum(adj != 0, axis=1).astype(float)
    out["degree_mean"] = float(np.mean(deg)) if n else 0.0
    out["degree_std"] = float(np.std(deg)) if n else 0.0
    # optional networkx
    try:
        import networkx as nx

        G = nx.from_numpy_array((adj != 0).astype(int))
        out["density"] = float(nx.density(G))
        out["avg_clustering"] = float(nx.average_clustering(G)) if n > 1 else 0.0
        # only compute path length if connected
        if n > 1 and nx.is_connected(G):
            out["avg_shortest_path"] = float(nx.average_shortest_path_length(G))
        else:
            out["avg_shortest_path"] = float("nan")
    except Exception:
        out["density"] = float(np.sum(adj != 0) / max(n * (n - 1), 1)) if n else 0.0
        out["avg_clustering"] = float("nan")
        out["avg_shortest_path"] = float("nan")
    return out


@register(
    AnalysisSpec(
        name="network",
        description="Functional connectivity + lightweight network metrics (proxy only).",
        required_signals=("t",),
        default_params={
            "sliding_window": 0,  # OFF by default
            "sliding_step": 0,
            "structure_adj_key": None,  # if provided in records
        },
    )
)
def network(ctx: Json) -> Json:
    records = ctx.get("records") or {}
    params = ctx.get("params") or {}
    run_dir = Path(ctx.get("run_dir") or ".")

    names, X = _collect_node_signals(records)
    report: Json = {
        "status": "ok",
        "n_nodes": int(X.shape[0]),
        "node_names": names,
        "warnings": [],
        "units": "unitless/proxy",
        "interpretation": "Connectivity is computed from simulated proxy signals; not clinically validated.",
    }

    if X.size == 0 or X.shape[0] < 2:
        report["status"] = "skipped"
        report["warnings"].append("Need >=2 node time-series signals to compute connectivity.")
        safe_json_save(run_dir / "network_metrics.json", report)
        report["artifacts"] = ["network_metrics.json"]
        return report

    C = _corr_matrix(X)
    safe_npz_save(run_dir / "functional_connectivity_static.npz", fc=C.astype(np.float32), node_names=np.asarray(names, dtype=str))
    report["functional_connectivity_static"] = {
        "path": "functional_connectivity_static.npz",
        "shape": [int(s) for s in C.shape],
    }

    # sliding-window FC
    win = int(params.get("sliding_window", 0) or 0)
    step = int(params.get("sliding_step", 0) or 0) or max(win // 4, 1)
    if win and X.shape[1] >= win:
        Cdyn = _sliding_fc(X, win=win, step=step)
        safe_npz_save(
            run_dir / "functional_connectivity_dynamic.npz",
            fc_dyn=Cdyn.astype(np.float32),
            node_names=np.asarray(names, dtype=str),
        )
        report["functional_connectivity_dynamic"] = {
            "path": "functional_connectivity_dynamic.npz",
            "shape": [int(s) for s in Cdyn.shape],
            "window": win,
            "step": step,
        }
    else:
        report["functional_connectivity_dynamic"] = {"status": "skipped", "reason": "disabled or run too short"}

    # structure-function coupling
    struct_key = params.get("structure_adj_key")
    struct = None
    if struct_key and struct_key in records:
        try:
            struct = np.asarray(records[struct_key], dtype=float)
        except Exception:
            struct = None
    if struct is not None and struct.ndim == 2 and struct.shape == C.shape:
        iu = np.triu_indices_from(C, k=1)
        s = struct[iu].ravel()
        f = C[iu].ravel()
        # correlation between structure weights and FC
        if np.nanstd(s) > 0 and np.nanstd(f) > 0:
            coupling = float(np.corrcoef(s, f)[0, 1])
        else:
            coupling = float("nan")
        report["structure_function_coupling"] = coupling
        report["structure_metrics"] = _graph_metrics_from_adj(struct)
    else:
        report["structure_function_coupling"] = float("nan")
        report["structure_metrics"] = {"status": "skipped", "reason": "no structural adjacency provided"}

    safe_json_save(run_dir / "network_metrics.json", report)

    # plots (optional)
    try:
        set_matplotlib_headless()
        import matplotlib.pyplot as plt

        plots_dir = ensure_plots_dir(run_dir)

        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.set_title("Functional connectivity (static)")
        im = ax.imshow(C, vmin=-1.0, vmax=1.0)
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        out_path = plots_dir / "fc_static.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

        rec = context.get("recipe_recorder")
        if rec is not None:
            rec.record(
                analysis="network",
                output_path=out_path,
                title="Functional connectivity (static)",
                plot_kind="fc_heatmap",
                params=params,
                inputs={"nodes": node_names},
            )

        report["plots"] = ["plots/fc_static.png"]
    except Exception as e:
        report["warnings"].append(f"Plotting skipped: {type(e).__name__}: {e}")

    report["artifacts"] = [
        "network_metrics.json",
        "functional_connectivity_static.npz",
        "functional_connectivity_dynamic.npz" if report.get("functional_connectivity_dynamic", {}).get("path") else None,
    ]
    report["artifacts"] = [a for a in report["artifacts"] if a]
    return report
