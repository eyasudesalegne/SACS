"""Authoritative simulation→visualization bridge.

This module is the single source of truth for mapping run artifacts and
SimulationData into visualization snapshots.

Truthfulness rules:
- no placeholder/dummy mesh
- no invented neurons or edges
- if required artifacts are missing, raise an explicit error
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from brain_sim.analytics_core import SimulationData
from brain_sim.network_viz import NetworkVizData, NetworkVizDataError, NetworkVizUnavailable


class VizBridgeError(RuntimeError):
    """Raised when the viz bridge cannot produce a truthful snapshot."""


@dataclass(frozen=True)
class VizSnapshot:
    network: NetworkVizData


def load_network_snapshot(
    *,
    run_dir: Optional[Path] = None,
    data: Optional[SimulationData] = None,
    result: object | None = None,
) -> NetworkVizData:
    """Load network visualization data.

    Provide either ``run_dir`` (preferred) or ``data`` with ``data.run_dir`` set.
    """
    if run_dir is None and data is not None and getattr(data, "run_dir", None):
        try:
            run_dir = Path(getattr(data, "run_dir"))
        except Exception:
            run_dir = None

    if run_dir is None:
        raise VizBridgeError(
            "No run directory is associated with this simulation data. "
            "Truthful 3D visualization requires exported run artifacts. "
            "Run a simulation (which exports artifacts) or load a completed run folder."
        )

    try:
        return NetworkVizData.from_run_dir(Path(run_dir), result=result)
    except (NetworkVizDataError, NetworkVizUnavailable) as e:
        raise VizBridgeError(str(e)) from e


def load_snapshot(
    *,
    run_dir: Optional[Path] = None,
    data: Optional[SimulationData] = None,
    result: object | None = None,
) -> VizSnapshot:
    return VizSnapshot(network=load_network_snapshot(run_dir=run_dir, data=data, result=result))
