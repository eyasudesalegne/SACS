from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from .figure_recipes import FigureRecipeRecorder


def ensure_plots_dir(run_dir: str | Path) -> Path:
    p = Path(run_dir) / "plots"
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_matplotlib_headless() -> None:
    """Force a headless backend so plotting works in CI/servers."""
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
    except Exception:
        # Plotting is optional; analyses must not crash if matplotlib isn't usable.
        return


def can_plot() -> bool:
    """Return True if matplotlib is importable (and we can use a headless backend)."""
    try:
        set_matplotlib_headless()
        import matplotlib  # noqa: F401
        import matplotlib.pyplot as plt  # noqa: F401

        return True
    except Exception:
        return False


def _coerce_out_dir(out_dir: str | Path | None) -> Optional[Path]:
    if out_dir is None:
        return None
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_lineplot(
    *,
    out_dir: str | Path | None,
    fname: str,
    x,
    y,
    title: str,
    xlabel: str,
    ylabel: str,
    band=None,
    spans: Optional[Sequence[tuple[tuple[float, float], str]]] = None,
    recipe_recorder: FigureRecipeRecorder | None = None,
    recipe: dict | None = None,
) -> Optional[Path]:
    """Save a simple line plot, optionally with +/- band and shaded spans."""
    if not can_plot():
        return None
    p = _coerce_out_dir(out_dir)
    if p is None:
        return None
    set_matplotlib_headless()
    import matplotlib.pyplot as plt

    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(x, y)
    if band is not None:
        import numpy as np

        band = np.asarray(band, dtype=float)
        ax.fill_between(x, np.asarray(y, dtype=float) - band, np.asarray(y, dtype=float) + band, alpha=0.2)
    if spans:
        for (lo, hi), label in spans:
            ax.axvspan(lo, hi, alpha=0.15)
            ax.text((lo + hi) / 2.0, 0.98, label, transform=ax.get_xaxis_transform(), ha="center", va="top")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    out = p / fname
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)

    if recipe_recorder is not None:
        meta = dict(recipe or {})
        recipe_recorder.record(
            analysis=str(meta.get("analysis", "unknown")),
            output_path=out,
            title=str(meta.get("title", title)),
            plot_kind=str(meta.get("plot_kind", "line")),
            params=dict(meta.get("params", {})),
            inputs=dict(meta.get("inputs", {})),
            notes=str(meta.get("notes", "")),
        )
    return out


def save_tornado(
    *,
    out_dir: str | Path | None,
    fname: str,
    labels: Sequence[str],
    values: Sequence[float],
    title: str,
    xlabel: str,
    recipe_recorder: FigureRecipeRecorder | None = None,
    recipe: dict | None = None,
) -> Optional[Path]:
    if not can_plot():
        return None
    p = _coerce_out_dir(out_dir)
    if p is None:
        return None
    set_matplotlib_headless()
    import matplotlib.pyplot as plt
    import numpy as np

    fig = plt.figure()
    ax = fig.add_subplot(111)
    y = np.arange(len(labels))
    ax.barh(y, values)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    out = p / fname
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)

    if recipe_recorder is not None:
        meta = dict(recipe or {})
        recipe_recorder.record(
            analysis=str(meta.get("analysis", "unknown")),
            output_path=out,
            title=str(meta.get("title", title)),
            plot_kind=str(meta.get("plot_kind", "tornado")),
            params=dict(meta.get("params", {})),
            inputs=dict(meta.get("inputs", {})),
            notes=str(meta.get("notes", "")),
        )
    return out


def maybe_save_lineplot(
    t,
    series: dict,
    out_path: str | Path,
    *,
    title: str,
    ylabel: str,
    recipe_recorder: FigureRecipeRecorder | None = None,
    recipe: dict | None = None,
) -> None:
    """Best-effort helper to plot multiple named series on one figure.

    This is intentionally optional: if matplotlib is unavailable, it no-ops.
    """

    if not can_plot():
        return
    set_matplotlib_headless()
    try:
        import matplotlib.pyplot as plt

        fig = plt.figure()
        ax = fig.add_subplot(111)
        for name, y in (series or {}).items():
            ax.plot(t, y, label=str(name))
        ax.set_title(title)
        ax.set_xlabel("time (s)")
        ax.set_ylabel(ylabel)
        ax.legend(loc="best", fontsize=8)
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out, dpi=160)
        plt.close(fig)

        if recipe_recorder is not None:
            meta = dict(recipe or {})
            recipe_recorder.record(
                analysis=str(meta.get("analysis", "unknown")),
                output_path=out,
                title=str(meta.get("title", title)),
                plot_kind=str(meta.get("plot_kind", "multi_line")),
                params=dict(meta.get("params", {})),
                inputs=dict(meta.get("inputs", {})),
                notes=str(meta.get("notes", "")),
            )
    except Exception:
        return
