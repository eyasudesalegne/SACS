"""Saving/loading analytics results.

Backwards compatibility: we continue to write ``analytics.json`` but now it
stores a versioned :class:`~brain_sim.analytics_core.AnalyticsResult` schema.

In addition, we write a numeric ``analytics_metrics.npz`` file for downstream
analysis and fast loading without JSON parsing.

The NPZ is *not* intended as a stable long-term schema; the JSON is the
versioned reference.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from .logger import logger

from brain_sim.io.safe_np import safe_np_load

from .analytics_core import AnalyticsResult


def save_analytics(result: AnalyticsResult, out_dir: str | Path) -> Path:
    """Save analytics outputs to ``out_dir``.

    Writes:
      - analytics.json (versioned, human-readable)
      - analytics_metrics.npz (numeric arrays, quick load)

    Returns the directory as a :class:`~pathlib.Path`.
    """

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # JSON (canonical schema)
    # If the result is linked to a run directory, copy the scientific disclaimer.
    try:
        run_dir = (result.sim_metadata or {}).get("run_dir")
        if run_dir:
            from pathlib import Path as _P

            p = _P(str(run_dir)) / "science_meta.json"
            sp = _P(str(run_dir)) / "spatial_sampling.json"
            aim = _P(str(run_dir)) / "anxiety_index_model.json"
            aiu = _P(str(run_dir)) / "anxiety_index_uncertainty.json"
            if p.exists():
                meta = json.loads(p.read_text(encoding="utf-8"))
                disc = meta.get("ui_disclaimer")
                if disc:
                    result.misc = dict(result.misc or {})
                    result.misc["ui_disclaimer"] = str(disc)
                    caption_lines = [
                        "Points indicate simulated neuron positions sampled from region geometry (see spatial_sampling.json).",
                        "Anxiety index is a heuristic, unitless proxy shown in arbitrary units (see anxiety_index_model.json).",
                        "Functional connectivity matrices are correlations (undirected) and do not imply causation. Common input/global signal can inflate correlations; see fc_meta.json / functional_connectivity.json when present.",
                    ]
                    (out / "DISCLAIMER.txt").write_text(str(disc) + "\n\n" + "\n".join(caption_lines) + "\n", encoding="utf-8")
                # Also include the whole file for provenance.
                (out / "science_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")

            # Include spatial sampling metadata if present.
            if sp.exists():
                try:
                    ss = json.loads(sp.read_text(encoding="utf-8"))
                    (out / "spatial_sampling.json").write_text(json.dumps(ss, indent=2, sort_keys=True), encoding="utf-8")
                except Exception as e:
                    logger.warning("Failed to copy spatial_sampling.json into analytics bundle: %s", e)

            # Include anxiety index metadata if present.
            for src, dst in ((aim, "anxiety_index_model.json"), (aiu, "anxiety_index_uncertainty.json")):
                if src.exists():
                    try:
                        obj = json.loads(src.read_text(encoding="utf-8"))
                        (out / dst).write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
                    except Exception as e:
                        logger.warning("Failed to copy anxiety index metadata into analytics bundle: %s", e)
    except Exception as e:
        logger.warning("Failed to copy optional run metadata into analytics output: %s", e)

    (out / "analytics.json").write_text(result.to_json(indent=2), encoding="utf-8")

    # Save analytics selection used by UI/CLI (if provided).
    try:
        cfg_used = None
        if isinstance(result.misc, dict):
            cfg_used = result.misc.get("analytics_config_used")
        if cfg_used:
            payload = {
                "schema_version": "1.0",
                "created_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc)
                .replace(microsecond=0)
                .isoformat(),
            }
            if isinstance(cfg_used, dict):
                payload.update(cfg_used)
            else:
                payload["metrics"] = cfg_used
            (out / "analytics_config_used.json").write_text(
                json.dumps(payload, indent=2, sort_keys=True, default=str),
                encoding="utf-8",
            )
    except Exception as e:
        logger.warning("Failed to copy optional run metadata into analytics output: %s", e)

    # NPZ (convenience)
    npz_payload = result.to_npz_payload()
    np.savez_compressed(out / "analytics_metrics.npz", **npz_payload)

    # Phase 5: methods-grade metric schema export (best-effort).
    try:
        from .science.metrics_schema import write_metrics_schema

        selected = None
        try:
            if isinstance(result.misc, dict):
                cfg_used = result.misc.get("analytics_config_used")
                if isinstance(cfg_used, dict) and isinstance(cfg_used.get("metrics"), list):
                    selected = [str(m) for m in cfg_used.get("metrics")]
        except Exception:
            selected = None
        write_metrics_schema(out, selected_registry_metrics=selected)
    except Exception as e:
        logger.warning("Failed to copy optional run metadata into analytics output: %s", e)
    return out


def load_analytics(path: str | Path) -> AnalyticsResult:
    """Load an :class:`~brain_sim.analytics_core.AnalyticsResult`.

    ``path`` can be either ``analytics.json`` or a directory containing it.
    """

    p = Path(path)
    if p.is_dir():
        p = p / "analytics.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    return AnalyticsResult.from_dict(data)


def load_npz_metrics(path: str | Path) -> dict:
    """Load raw numeric arrays from ``analytics_metrics.npz``.

    This is mainly useful for quick exploratory analysis.
    """

    p = Path(path)
    if p.is_dir():
        p = p / "analytics_metrics.npz"
    with safe_np_load(p) as z:
        return {k: z[k] for k in z.files}
