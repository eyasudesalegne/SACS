from __future__ import annotations

"""brain_sim.cell_types

Set 13 scope: cell-type taxonomy definitions.

This module *extends* the earlier minimal subtype system (Set 4), keeping
backwards compatibility for existing code that expects RS/FS refractory presets.

The Set 13 taxonomy adds biologically named subtypes:

- Excitatory: RS (regular spiking), IB (intrinsically bursting)
- Inhibitory: PV, SOM, VIP

Constraints:
- No new neuron model equations are introduced here.
- Subtypes are implemented as parameter presets for the existing Izhikevich
  parameters (a,b,c,d) plus optional refractory presets.
- Routing preferences are expressed as metadata and (optionally) a block-level
  soma/dendrite fraction used for GABA routing when the postsynaptic population
  supports compartments.
"""

from dataclasses import dataclass
from typing import Literal


# -------------------------
# Backwards compatible Set 4 interface (RS/FS)
# -------------------------
SubtypeName = Literal["RS", "FS"]
CellClass = Literal["E", "I"]


@dataclass(frozen=True)
class SubtypeParams:
    """Subtype-specific refractory parameters (legacy / Set 4).

    All times are in milliseconds.
    """

    min_isi_ms: float
    abs_refractory_ms: float
    na_inact_tau_ms: float
    na_spike_drop: float = 0.5
    na_min: float = 0.1


DEFAULT_PARAMS: dict[SubtypeName, SubtypeParams] = {
    "RS": SubtypeParams(min_isi_ms=15.0, abs_refractory_ms=10.0, na_inact_tau_ms=30.0, na_spike_drop=0.6, na_min=0.1),
    "FS": SubtypeParams(min_isi_ms=5.0, abs_refractory_ms=2.0, na_inact_tau_ms=10.0, na_spike_drop=0.4, na_min=0.2),
}


def default_subtype_for_cell_type(cell_type: CellClass) -> SubtypeName:
    return "RS" if cell_type == "E" else "FS"


# -------------------------
# Set 13 taxonomy
# -------------------------
CellSubtype = Literal["RS", "IB", "PV", "SOM", "VIP"]
TargetCompartment = Literal["soma", "dendrite"]


@dataclass(frozen=True)
class IzhikevichPreset:
    """Parameter preset for Izhikevich soma parameters."""

    a: float
    b: float
    c: float
    d: float


@dataclass(frozen=True)
class CellTypeSpec:
    """Set 13 cell-type specification."""

    name: CellSubtype
    cell_class: CellClass
    izh: IzhikevichPreset
    refractory: SubtypeParams
    target_compartment: TargetCompartment
    preferred_targets: tuple[str, ...] = ()


# NOTE: These presets are canonical “Izhikevich textbook” motifs.
# They are *not* claimed to be quantitatively fit to any dataset.
DEFAULT_SPECS: dict[CellSubtype, CellTypeSpec] = {
    # Excitatory pyramidal
    "RS": CellTypeSpec(
        name="RS",
        cell_class="E",
        izh=IzhikevichPreset(a=0.02, b=0.2, c=-65.0, d=8.0),
        refractory=DEFAULT_PARAMS["RS"],
        target_compartment="dendrite",
        preferred_targets=("E", "I"),
    ),
    "IB": CellTypeSpec(
        name="IB",
        cell_class="E",
        izh=IzhikevichPreset(a=0.02, b=0.2, c=-55.0, d=4.0),
        refractory=DEFAULT_PARAMS["RS"],
        target_compartment="dendrite",
        preferred_targets=("E", "I"),
    ),
    # Inhibitory interneurons
    "PV": CellTypeSpec(
        name="PV",
        cell_class="I",
        izh=IzhikevichPreset(a=0.1, b=0.2, c=-65.0, d=2.0),
        refractory=DEFAULT_PARAMS["FS"],
        target_compartment="soma",
        preferred_targets=("E", "I"),
    ),
    "SOM": CellTypeSpec(
        name="SOM",
        cell_class="I",
        izh=IzhikevichPreset(a=0.05, b=0.2, c=-65.0, d=2.0),
        refractory=DEFAULT_PARAMS["FS"],
        target_compartment="dendrite",
        preferred_targets=("E",),
    ),
    "VIP": CellTypeSpec(
        name="VIP",
        cell_class="I",
        izh=IzhikevichPreset(a=0.03, b=0.2, c=-65.0, d=2.0),
        refractory=DEFAULT_PARAMS["FS"],
        target_compartment="soma",
        preferred_targets=("I",),
    ),
}


def get_cell_type_spec(name: str) -> CellTypeSpec:
    """Fetch a cell type spec by name.

    Accepts "FS" as an alias for PV to preserve older callers.
    """

    nm = str(name).strip().upper()
    if nm == "FS":
        nm = "PV"
    if nm not in DEFAULT_SPECS:
        raise KeyError(f"Unknown cell subtype '{name}'")
    return DEFAULT_SPECS[nm]  # type: ignore[index]
