from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .connectome_schema import (
    ConnectomeEdge,
    EXCITATORY_SYNAPSE_TYPES,
    INHIBITORY_SYNAPSE_TYPES,
)


@dataclass(frozen=True)
class VelocityClip:
    """Conduction velocity clipping bounds (m/s)."""

    min_mps: float = 0.2
    max_mps: float = 10.0


@dataclass(frozen=True)
class DelayClip:
    """Physiological delay clipping bounds (ms)."""

    min_ms: float = 0.5
    max_ms: float = 50.0


@dataclass(frozen=True)
class ConductionVelocityParams:
    """Parameters for tract-length-based delay derivation."""

    mean_mps: float = 3.0
    std_mps: float = 1.0
    v_clip: VelocityClip = VelocityClip()
    delay_clip: DelayClip = DelayClip()


REQUIRED_FIELDS: Tuple[str, ...] = (
    "pre_region",
    "post_region",
    "pre_cell_type",
    "synapse_type",
    "w_mean",
    "w_std",
    "p_conn",
)


def derive_delay_from_tract_length_mm(
    tract_length_mm: float,
    params: ConductionVelocityParams,
) -> Tuple[float, float, List[str]]:
    """Derive (delay_ms_mean, delay_ms_std) from tract length (mm).

    We use a deterministic approximation based on velocity distribution moments:

        delay = L / v

    where L is tract length and v is conduction velocity.

    Mean delay is computed using v_mean (after clipping).
    Std is approximated by first-order propagation:

        std(delay) ≈ |d(L/v)/dv| * std(v) = (L / v_mean^2) * std(v)

    Delays are then clipped to [delay_clip.min_ms, delay_clip.max_ms].

    Notes:
      - This is deterministic (no RNG). It is intentionally lightweight and stable.
      - If explicit delay_ms_mean/std are provided in the file, they take precedence.
    """

    warnings: List[str] = []

    L_mm = float(tract_length_mm)
    if L_mm <= 0:
        raise ValueError(f"tract_length_mm must be > 0, got {tract_length_mm!r}")

    v_mean = float(params.mean_mps)
    v_std = float(params.std_mps)
    v_mean = max(float(params.v_clip.min_mps), min(float(params.v_clip.max_mps), v_mean))
    if v_std < 0:
        v_std = 0.0
        warnings.append("conduction_velocity_mps_std < 0; clamped to 0")

    # meters
    L_m = L_mm / 1000.0

    delay_s = L_m / v_mean
    delay_ms_mean = delay_s * 1000.0

    # First-order propagation of uncertainty
    delay_ms_std = (L_m / (v_mean * v_mean)) * v_std * 1000.0

    # Clip to physiological bounds
    dmin = float(params.delay_clip.min_ms)
    dmax = float(params.delay_clip.max_ms)
    if delay_ms_mean < dmin:
        warnings.append(f"derived delay_ms_mean={delay_ms_mean:.3f} < {dmin}; clipped")
        delay_ms_mean = dmin
    if delay_ms_mean > dmax:
        warnings.append(f"derived delay_ms_mean={delay_ms_mean:.3f} > {dmax}; clipped")
        delay_ms_mean = dmax

    if delay_ms_std < 0:
        delay_ms_std = 0.0
    # Avoid absurd std when mean clipped tightly
    if delay_ms_std > (dmax - dmin):
        warnings.append("derived delay_ms_std is very large; clipped to delay range")
        delay_ms_std = max(0.0, dmax - dmin)

    return float(delay_ms_mean), float(delay_ms_std), warnings


def _require_fields(row: Dict[str, Any], required: Sequence[str]) -> None:
    missing = [k for k in required if k not in row or row[k] in (None, "")]
    if missing:
        raise ValueError(f"Missing required field(s): {missing}")


_ALLOWED_SYNAPSE_TYPES: set[str] = {*(EXCITATORY_SYNAPSE_TYPES), *(INHIBITORY_SYNAPSE_TYPES)}


def _parse_edge_row(
    row: Dict[str, Any],
    *,
    velocity_params: ConductionVelocityParams,
) -> ConnectomeEdge:
    _require_fields(row, REQUIRED_FIELDS)

    pre = str(row["pre_region"])
    post = str(row["post_region"])
    pre_cell_type = str(row["pre_cell_type"]).upper()
    if pre_cell_type not in {"E", "I"}:
        raise ValueError(f"pre_cell_type must be 'E' or 'I', got {row['pre_cell_type']!r}")

    synapse_type_raw = str(row["synapse_type"]).strip()
    synapse_type_up = synapse_type_raw.upper()
    # Accept case-insensitive matches but store canonical tokens.
    if synapse_type_up == "AMPA_NMDA":
        synapse_type = "AMPA_NMDA"
    elif synapse_type_up == "GABA_A":
        synapse_type = "GABA_A"
    else:
        raise ValueError(
            f"synapse_type must be one of {sorted(_ALLOWED_SYNAPSE_TYPES)}, got {synapse_type_raw!r}"
        )

    w_mean = float(row["w_mean"])
    w_std = float(row["w_std"])
    p_conn = float(row["p_conn"])

    # Prefer explicit delay if present
    delay_mean = row.get("delay_ms_mean", None)
    delay_std = row.get("delay_ms_std", None)

    if delay_mean not in (None, ""):
        delay_ms_mean = float(delay_mean)
        delay_ms_std = float(delay_std) if delay_std not in (None, "") else 0.0
    else:
        tract = row.get("tract_length_mm", None)
        if tract in (None, ""):
            raise ValueError(
                f"Edge {pre}->{post} must provide either tract_length_mm or delay_ms_mean/delay_ms_std"
            )
        delay_ms_mean, delay_ms_std, _ = derive_delay_from_tract_length_mm(float(tract), velocity_params)

    plasticity_scale = 1.0
    if row.get("plasticity_scale") not in (None, ""):
        plasticity_scale = float(row.get("plasticity_scale"))

    return ConnectomeEdge(
        pre_region=pre,
        post_region=post,
        pre_cell_type=pre_cell_type,  # type: ignore[arg-type]
        synapse_type=synapse_type,
        w_mean=w_mean,
        w_std=w_std,
        p_conn=p_conn,
        delay_ms_mean=delay_ms_mean,
        delay_ms_std=delay_ms_std,
        plasticity_scale=plasticity_scale,
    )


def load_connectome(
    path: str | Path,
    *,
    velocity_params: Optional[ConductionVelocityParams] = None,
    delay_params: Optional[ConductionVelocityParams] = None,
) -> List[ConnectomeEdge]:
    """Load a connectome from CSV or JSON.

    The loader returns typed ConnectomeEdge objects compatible with Set 1.
    """

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(str(p))
    # Back-compat: older callers may pass delay_params.
    vp = delay_params or velocity_params or ConductionVelocityParams()
    suf = p.suffix.lower()
    if suf == ".csv":
        return load_connectome_csv(p, velocity_params=vp)
    if suf == ".json":
        return load_connectome_json(p, velocity_params=vp)
    raise ValueError(f"Unsupported connectome file type {p.suffix!r}; expected .csv or .json")


def load_connectome_csv(
    path: str | Path,
    *,
    velocity_params: Optional[ConductionVelocityParams] = None,
    delay_params: Optional[ConductionVelocityParams] = None,
) -> List[ConnectomeEdge]:
    p = Path(path)
    vp = delay_params or velocity_params or ConductionVelocityParams()

    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("CSV connectome has no header")

        missing_cols = [c for c in REQUIRED_FIELDS if c not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        edges: List[ConnectomeEdge] = []
        for i, row in enumerate(reader):
            try:
                edges.append(_parse_edge_row(row, velocity_params=vp))
            except Exception as e:
                raise ValueError(f"CSV row {i+1} invalid: {e}") from e
    return edges


def load_connectome_json(
    path: str | Path,
    *,
    velocity_params: Optional[ConductionVelocityParams] = None,
    delay_params: Optional[ConductionVelocityParams] = None,
) -> List[ConnectomeEdge]:
    p = Path(path)
    vp = delay_params or velocity_params or ConductionVelocityParams()
    data = json.loads(p.read_text(encoding="utf-8"))

    items: Any
    if isinstance(data, dict) and "edges" in data:
        items = data["edges"]
    else:
        items = data

    if not isinstance(items, list):
        raise ValueError("JSON connectome must be a list of edges or an object with an 'edges' list")

    edges: List[ConnectomeEdge] = []
    for i, row in enumerate(items):
        if not isinstance(row, dict):
            raise ValueError(f"JSON edge {i} must be an object, got {type(row)}")
        try:
            edges.append(_parse_edge_row(row, velocity_params=vp))
        except Exception as e:
            raise ValueError(f"JSON edge {i} invalid: {e}") from e
    return edges
