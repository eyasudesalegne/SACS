from __future__ import annotations

import traceback as _tb
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from . import builtin  # noqa: F401  (registers built-in analyses)
from .io import safe_json_save
from .provenance import collect_provenance
from .figure_recipes import FigureRecipeRecorder
from .registry import get as get_analysis, has as has_analysis, list_names
from .types import AnalysisOutcome, AnalyticsSummary, Json


def _ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def run_analytics(
    run_dir: str | Path,
    records: Dict[str, Any],
    spikes: Any,
    config: Dict[str, Any],
    *,
    analyses: Optional[Sequence[str]] = None,
    context: Optional[Dict[str, Any]] = None,
) -> AnalyticsSummary:
    """Run selected analyses and write artifacts to the run directory.

    Parameters
    ----------
    run_dir:
        Run directory to write artifacts into.
    records:
        Simulation records dict (expects at least `t` for time).
    spikes:
        Spike/event structure (optional; unused in stage 1).
    config:
        Config snapshot to embed into provenance.
    analyses:
        List of analysis names to run. Defaults to ["basic_summary"].

    Returns
    -------
    AnalyticsSummary
        Lightweight summary for GUI use.
    """

    out_dir = _ensure_dir(Path(run_dir))
    plots_dir = _ensure_dir(out_dir / "plots")
    repo_root = Path(__file__).resolve().parents[2]

    selected = list(analyses) if analyses is not None else ["basic_summary"]
    outcomes: List[AnalysisOutcome] = []

    prov = collect_provenance(repo_root=repo_root, config_snapshot=config)
    recipe_recorder = FigureRecipeRecorder(run_dir=out_dir)

    validation: Json = {
        "ok": True,
        "run_dir": str(out_dir),
        "provenance": prov,
        "analyses": {},
    }

    for name in selected:
        if not has_analysis(name):
            msg = f"Unknown analysis '{name}'. Available: {', '.join(list_names())}"
            outcomes.append(AnalysisOutcome(name=name, ok=False, error=msg))
            validation["ok"] = False
            validation["analyses"][name] = {"ok": False, "error": msg}
            continue

        reg = get_analysis(name)
        params = dict(reg.spec.default_params or {})
        # Optional per-analysis parameter overrides passed via context.
        overrides = (context or {}).get("analysis_params") if isinstance((context or {}).get("analysis_params"), dict) else None
        if overrides and isinstance(overrides.get(name), dict):
            params.update(overrides.get(name) or {})
        ctx: Json = {
            "records": records,
            "spikes": spikes,
            "config": config,
            "params": params,
            "run_dir": str(out_dir),
            "context": {
                **(context or {}),
                "run_dir": str(out_dir),
                "plots_dir": str(plots_dir),
                "recipe_recorder": recipe_recorder,
            },
        }

        try:
            report = reg.compute(ctx)
            outcomes.append(AnalysisOutcome(name=name, ok=True, report=report))
            # Write per-analysis report
            safe_json_save(out_dir / f"analysis_{name}.json", report)
            validation["analyses"][name] = {"ok": True, "warnings": []}
        except Exception as e:
            validation["ok"] = False
            tb = _tb.format_exc()
            outcomes.append(
                AnalysisOutcome(
                    name=name,
                    ok=False,
                    error=f"{type(e).__name__}: {e}",
                    traceback=tb,
                )
            )
            validation["analyses"][name] = {
                "ok": False,
                "error": f"{type(e).__name__}: {e}",
                "traceback": tb,
            }
            # continue; never crash the orchestrator

    # Always write validation, even if everything skipped/failed
    vpath = safe_json_save(out_dir / "analytics_validation.json", validation)

    # Always write figure recipes (may be empty)
    try:
        safe_json_save(out_dir / "figure_recipes.json", recipe_recorder.to_json())
    except Exception:
        pass

    return AnalyticsSummary(
        ok=bool(validation.get("ok", False)),
        run_dir=str(out_dir),
        analyses=outcomes,
        provenance=prov,
        validation_path=str(vpath),
    )
