from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Literal, Mapping, Sequence

# Minimal typed schema (Set 1): enforce Dale's law by construction.
# We keep synapse_type stringly-typed for forward compatibility (additional receptor models can be added later),
# but we validate it strictly in validate_connectome.py.

EXCITATORY_SYNAPSE_TYPES: set[str] = {"AMPA_NMDA"}
INHIBITORY_SYNAPSE_TYPES: set[str] = {"GABA_A"}


def is_excitatory_synapse(synapse_type: str) -> bool:
    return str(synapse_type).upper() in {s.upper() for s in EXCITATORY_SYNAPSE_TYPES}


def is_inhibitory_synapse(synapse_type: str) -> bool:
    return str(synapse_type).upper() in {s.upper() for s in INHIBITORY_SYNAPSE_TYPES}


@dataclass(frozen=True, slots=True)
class ConnectomeEdge:
    """Typed connectome edge.

    Fields are intentionally minimal for Set 1.

    Dale enforcement is handled by validate_typed_connectome(): synapse sign/type must follow pre_cell_type.
    """

    pre_region: str
    post_region: str
    pre_cell_type: Literal["E", "I"]

    # Named synapse receptor model.
    # For Set 1 we support: "AMPA_NMDA" (excitatory) and "GABA_A" (inhibitory).
    synapse_type: str

    # Connection weight distribution (sampled per-edge in builder using the simulation RNG)
    w_mean: float
    w_std: float

    # Connection probability multiplier (applied to the existing distance/neuromodulated base probability)
    p_conn: float

    # Conduction delay distribution (ms), sampled per-edge in builder using the simulation RNG
    delay_ms_mean: float
    delay_ms_std: float

    # Optional: per-block STDP scaling factor (kept to preserve existing behavior)
    plasticity_scale: float = 1.0


def parse_edge(d: Mapping[str, Any]) -> ConnectomeEdge:
    """Parse a mapping into a ConnectomeEdge.

    This helper exists to support future file-based ingestion via connectome_path.
    """

    return ConnectomeEdge(
        pre_region=str(d["pre_region"]),
        post_region=str(d["post_region"]),
        pre_cell_type=str(d["pre_cell_type"]).upper(),
        synapse_type=str(d["synapse_type"]),
        w_mean=float(d["w_mean"]),
        w_std=float(d["w_std"]),
        p_conn=float(d["p_conn"]),
        delay_ms_mean=float(d["delay_ms_mean"]),
        delay_ms_std=float(d["delay_ms_std"]),
        plasticity_scale=float(d.get("plasticity_scale", 1.0)),
    )


def parse_edges(items: Iterable[Mapping[str, Any]]) -> list[ConnectomeEdge]:
    return [parse_edge(x) for x in items]


def infer_cell_type_from_region_key(node_key: str) -> Literal["E", "I"]:
    """Infer E/I from a population key suffix (e.g., 'LA_E' -> 'E')."""

    try:
        _, suf = str(node_key).rsplit("_", 1)
    except ValueError:
        return "E"
    suf = suf.upper()
    return "I" if suf == "I" else "E"


def as_dict(edge: ConnectomeEdge) -> dict[str, Any]:
    return {
        "pre_region": edge.pre_region,
        "post_region": edge.post_region,
        "pre_cell_type": edge.pre_cell_type,
        "synapse_type": edge.synapse_type,
        "w_mean": edge.w_mean,
        "w_std": edge.w_std,
        "p_conn": edge.p_conn,
        "delay_ms_mean": edge.delay_ms_mean,
        "delay_ms_std": edge.delay_ms_std,
        "plasticity_scale": edge.plasticity_scale,
    }
