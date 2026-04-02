from __future__ import annotations

"""Cell-parameter sampling + serialization utilities (S1).

This module provides a deterministic, auditable sampling path for Izhikevich
parameters (a,b,c,d) using population-level presets.
"""

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np


def _load_yaml() -> Dict[str, Any]:
    text = resources.files("brain_sim.params").joinpath("cell_types.yaml").read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        d = yaml.safe_load(text)
        return dict(d or {})
    except Exception:
        raise RuntimeError(
            "Failed to load cell_types.yaml. Install pyyaml (recommended) or ensure valid YAML."
        )


def get_preset(name: str) -> Dict[str, Any]:
    d = _load_yaml()
    presets = d.get("presets") or {}
    nm = str(name).strip().upper()
    if nm not in presets:
        raise KeyError(f"Missing cell-type preset '{name}' in brain_sim/params/cell_types.yaml")
    return dict(presets[nm])


def sample_izh_params(
    *,
    preset_name: str,
    n: int,
    rng: np.random.Generator,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Sample (a,b,c,d) arrays around a preset and produce metadata."""

    preset = get_preset(preset_name)
    params = dict(preset.get("params") or {})
    sigma = dict(preset.get("sigma") or {})
    bounds = dict(preset.get("bounds") or {})

    out: Dict[str, np.ndarray] = {}
    clip_stats: Dict[str, Any] = {}

    for k in ("a", "b", "c", "d"):
        if k not in params:
            raise KeyError(f"Preset '{preset_name}' missing param '{k}'")
        mu = float(params[k])
        s = float(sigma.get(k, 0.0))
        x = rng.normal(mu, s, int(n)).astype(float)
        lo, hi = None, None
        if k in bounds and isinstance(bounds[k], (list, tuple)) and len(bounds[k]) == 2:
            lo, hi = float(bounds[k][0]), float(bounds[k][1])
        x0 = x.copy()
        if lo is not None:
            x = np.maximum(x, lo)
        if hi is not None:
            x = np.minimum(x, hi)
        clipped = (x != x0)
        clip_stats[k] = {
            "mu": mu,
            "sigma": s,
            "bounds": [lo, hi],
            "clip_frac": float(np.mean(clipped)) if clipped.size else 0.0,
        }
        out[k] = x

    meta = {
        "preset": str(preset_name).upper(),
        "class": preset.get("class"),
        "rationale": preset.get("rationale", ""),
        "sampling": clip_stats,
        "summary": {
            k: {"mean": float(np.mean(out[k])), "std": float(np.std(out[k]))} for k in ("a", "b", "c", "d")
        },
    }
    return out, meta


def write_cell_params(out_dir: Path, *, payload: Mapping[str, Any]) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "cell_params.json"
    p.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return p


def write_cell_params_summary(out_dir: Path, *, payload: Mapping[str, Any]) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "cell_params_summary.json"
    p.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return p
