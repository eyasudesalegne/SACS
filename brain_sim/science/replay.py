"""Deterministic replay from a saved run directory.

Minimal viable goal: regenerate a small set of plots/exports from *saved*
artifacts without rerunning the simulation.

This is intentionally conservative: if an artifact is missing, replay should
still produce a partial output and never crash.
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from brain_sim.io.safe_np import safe_np_load


def _utc_now_iso() -> str:
    return _dt.datetime.utcnow().replace(tzinfo=_dt.timezone.utc).isoformat()


def _load_npz(path: Path) -> Dict[str, np.ndarray]:
    with safe_np_load(path) as z:
        return {k: z[k] for k in z.files}


def replay_run(run_dir: str | Path, *, out_subdir: str = "replay_exports") -> Path:
    """Replay a run directory by regenerating plots/exports.

    Writes into ``run_dir/out_subdir``:
      - overview_timeseries.png
      - replay_meta.json

    Returns the output directory.
    """

    run_dir = Path(run_dir)
    out_dir = run_dir / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    used: List[str] = []

    # Prefer analytics.json if present (richer, versioned).
    analytics_json = run_dir / "analytics.json"
    if analytics_json.exists():
        try:
            from ..analytics_io import load_analytics
            from ..analytics_plotting import plot_time_series

            res = load_analytics(analytics_json)
            used.append("analytics.json")

            # Plot a small set of canonical series if present.
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            series = [
                ("anxiety_index", "Anxiety index"),
                ("amy_rate_hz", "Amygdala rate"),
                ("pfc_rate_hz", "mPFC rate"),
            ]
            avail = [k for k, _ in series if k in (res.time_series or {})]
            if avail:
                fig, axes = plt.subplots(len(avail), 1, figsize=(10, 3.2 * len(avail)), sharex=True)
                if len(avail) == 1:
                    axes = [axes]
                for ax, key in zip(axes, avail):
                    plot_time_series(res, key, ax=ax)
                fig.tight_layout()
                fig.savefig(out_dir / "overview_timeseries.png", dpi=140)
                plt.close(fig)
        except Exception:
            # Fall back to records.npz below
            pass

    # Fallback: use records.npz for a minimal overview plot.
    records_npz = run_dir / "records.npz"
    if not (out_dir / "overview_timeseries.png").exists() and records_npz.exists():
        try:
            data = _load_npz(records_npz)
            used.append("records.npz")
            t = np.asarray(data.get("t", []), dtype=float)
            if t.size == 0:
                t = np.arange(len(next(iter(data.values())))) if data else np.asarray([], dtype=float)

            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            keys = [k for k in ("anxiety_index", "amy_rate_hz", "pfc_rate_hz") if k in data]
            if keys:
                fig, axes = plt.subplots(len(keys), 1, figsize=(10, 3.2 * len(keys)), sharex=True)
                if len(keys) == 1:
                    axes = [axes]
                for ax, k in zip(axes, keys):
                    y = np.asarray(data.get(k, []), dtype=float)
                    ax.plot(t[: len(y)], y)
                    ax.set_title(k)
                    ax.set_ylabel("value")
                axes[-1].set_xlabel("t (s)")
                fig.tight_layout()
                fig.savefig(out_dir / "overview_timeseries.png", dpi=140)
                plt.close(fig)
        except Exception:
            pass

    # Minimal replay metadata
    meta: Dict[str, Any] = {
        "schema_version": 1,
        "created_utc": _utc_now_iso(),
        "run_dir": str(run_dir),
        "used_files": used,
        "outputs": sorted([p.name for p in out_dir.glob("*") if p.is_file()]),
        "note": "Replay regenerates plots/exports from saved artifacts only (no simulation rerun).",
    }
    (out_dir / "replay_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return out_dir
