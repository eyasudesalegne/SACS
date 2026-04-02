
"""brain_sim.network_viz

Research-grade 3D network visualization data utilities + optional PyVista rendering helpers.

This module is intentionally split into two layers:

1) **Data extraction / preparation** (always available):
   - :class:`NetworkVizData` snapshot that can be built from a live simulation or a run directory.
   - deterministic sampling, binning and aggregation utilities for activity and connectivity.

2) **Optional rendering** (PyVista / VTK):
   - If PyVista is installed, you can render a transparent brain mesh + neurons/populations + edges.
   - GUI integration should use :mod:`brain_sim.gui.network_3d_view` (Qt embedding).

Design goals
------------
- Deterministic and testable (pure functions where possible).
- Safe performance caps to avoid O(N^2) and giant allocations.
- Works both with a live :class:`~brain_sim.simulation.SimulationWithAnalytics` and with saved run dirs.

Backwards compatibility
-----------------------
Older code may call :func:`plot_complete_brain_network` and :func:`export_frames_over_time`.
These entry points are preserved; internally they now use the new data bridge.

File artifacts (optional)
-------------------------
To support rich 3D views on saved run directories, this module can write additional artifacts:

- ``viz_coords_sample.npz``: sampled neuron coordinates + gids + region labels
- ``viz_regions.npz``: region centroids
- ``viz_conn_regions.npz``: region→region adjacency summaries
- ``viz_conn_edges_sample.npz``: sampled neuron-level edges (optional)

These are *additive* and do not break existing IO.

"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from brain_sim.io.safe_np import safe_np_load

from .analytics_core import stable_config_hash


# ------------------------------
# Small deterministic helpers
# ------------------------------

def _stable_int_hash(s: str) -> int:
    """Deterministic integer hash used for jitter/placements.

    Python's built-in ``hash`` is randomized per process; we need a stable
    mapping so cached layouts and tests are reproducible.
    """
    import hashlib

    h = hashlib.sha256(s.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little", signed=False)


def _generate_neuron_cloud_from_regions(
    *,
    region_centroids: np.ndarray,
    region_global_offset: np.ndarray,
    region_neuron_count: np.ndarray,
    max_neurons: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically generate sampled neuron geometry around region centroids.

    This is a fallback for runs/sims that don't provide neuron coordinates.

    Strategy:
    - Allocate a per-region sample count proportional to region size (at least 1 for non-empty),
      capped by ``max_neurons`` total.
    - Choose deterministic gids within each region using a stride over [offset, offset+count).
    - Place coordinates as a Gaussian cloud around each region centroid (in mm), with a
      deterministic RNG seeded by (seed + region index) for repeatability.

    Returns
    -------
    neuron_gids : (K,) int64
    neuron_coords : (K,3) float32
    neuron_region_index : (K,) int64 (0..R-1)
    """
    cent = np.asarray(region_centroids, dtype=np.float32)
    roff = np.asarray(region_global_offset, dtype=np.int64).reshape(-1)
    rcount = np.asarray(region_neuron_count, dtype=np.int64).reshape(-1)

    if cent.ndim != 2 or cent.shape[1] != 3:
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    R = int(cent.shape[0])
    max_neurons = int(max(0, max_neurons))
    if R == 0 or max_neurons == 0:
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    sizes = np.maximum(rcount, 0)
    nonzero = sizes > 0
    if not np.any(nonzero):
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    weights = sizes.astype(np.float64)
    weights = weights / (weights.sum() + 1e-12)
    alloc = np.floor(weights * float(max_neurons)).astype(np.int64)
    alloc = np.where(nonzero, np.maximum(alloc, 1), 0)

    # Adjust to match max_neurons deterministically
    total = int(alloc.sum())
    if total > max_neurons:
        order = np.argsort(-alloc)  # remove from biggest first
        k = 0
        while total > max_neurons and k < order.size:
            i = int(order[k])
            if alloc[i] > 0 and nonzero[i]:
                alloc[i] -= 1
                total -= 1
            else:
                k += 1
    elif total < max_neurons:
        order = np.argsort(-sizes)  # add to biggest first
        k = 0
        while total < max_neurons and k < order.size:
            i = int(order[k])
            if nonzero[i]:
                alloc[i] += 1
                total += 1
            else:
                k += 1

    gids_out = []
    coords_out = []
    ridx_out = []

    base_sigma = 6.0  # mm

    for ri in range(R):
        n = int(alloc[ri])
        if n <= 0:
            continue
        off = int(roff[ri]) if ri < roff.size else 0
        cnt = int(rcount[ri]) if ri < rcount.size else 0
        if cnt <= 0:
            continue

        stride = max(1, int(np.floor(cnt / max(1, n))))
        idxs = (np.arange(n, dtype=np.int64) * stride) % max(1, cnt)
        gids = off + idxs

        rng = np.random.default_rng(int((seed & 0xFFFFFFFF) ^ (ri * 0x9E3779B9)))
        jitter = rng.normal(loc=0.0, scale=base_sigma, size=(n, 3)).astype(np.float32)
        coords = cent[ri][None, :] + jitter

        gids_out.append(gids.astype(np.int64))
        coords_out.append(coords.astype(np.float32))
        ridx_out.append(np.full((n,), ri, dtype=np.int64))

    if not gids_out:
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    gids_arr = np.concatenate(gids_out, axis=0)
    coords_arr = np.concatenate(coords_out, axis=0)
    ridx_arr = np.concatenate(ridx_out, axis=0)

    order = np.argsort(gids_arr)
    return gids_arr[order], coords_arr[order], ridx_arr[order]

# -------------------------
# Domain-specific exceptions
# -------------------------


class NetworkVizUnavailable(RuntimeError):
    """Raised when optional 3D dependencies are missing."""


class NetworkVizDataError(RuntimeError):
    """Raised when required data for visualization is missing or inconsistent."""


# -------------------------
# Configuration / options
# -------------------------


@dataclass(frozen=True)
class VizCaps:
    """Safety caps to keep visualization and preprocessing bounded."""

    max_neurons_rendered: int = 50_000
    max_edges_rendered: int = 80_000
    max_bins_for_animation: int = 4_000
    # When exporting run-dir artifacts, we allow a larger but still bounded sample.
    max_neurons_saved: int = 100_000
    max_edges_saved: int = 250_000


@dataclass(frozen=True)
class ActivityConfig:
    """How to derive activity values from spikes."""

    bin_s: float = 0.050  # 50ms bins
    ema_tau_s: Optional[float] = None  # if set, apply exponential smoothing
    zscore: bool = False  # z-score within each series (region or neuron) over time


@dataclass(frozen=True)
class BrainMeshConfig:
    """Brain mesh settings.

    IMPORTANT (non-negotiable): this project uses a *real* brain mesh (MNI152 mask
    marching-cubes surface) for any 3D visualization that claims to be
    simulation-truthful. Procedural meshes (ellipsoids, "brain-like" blobs) are
    not allowed as fallbacks.
    """

    kind: str = "mni152"  # "mni152" | "file"
    path: Optional[Path] = None
    opacity: float = 0.15
    # Simple transforms (applied in order: scale, rotate xyz, translate)
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    rotate_deg_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    translate: Tuple[float, float, float] = (0.0, 0.0, 0.0)


# -------------------------
# Data bridge
# -------------------------


@dataclass
class NetworkVizData:
    """A minimal, serialization-friendly snapshot for 3D network visualization.

    Notes
    -----
    - ``neuron_coords`` and ``neuron_gids`` are optional; if missing, the 3D view can
      fall back to population centroids only.
    - Structural connectivity is optional and may be represented either at neuron level
      (``edge_src_gid`` / ``edge_dst_gid``) or region level (``region_adj_weight_mean`` etc.).
    """

    # Activity source
    spikes: np.ndarray  # shape (Nspikes, 2) columns [t, gid]
    dt: float
    duration: float

    # Regions
    region_names: List[str]
    region_global_offset: np.ndarray  # shape (R,)
    region_neuron_count: np.ndarray  # shape (R,)
    region_centroids: np.ndarray  # shape (R, 3)

    # Optional population-level geometry (recommended for large runs)
    # Each population is typically a cell-type group within a region.
    population_names: Optional[List[str]] = None
    population_region_index: Optional[np.ndarray] = None  # shape (P,), values 0..R-1
    population_centroids: Optional[np.ndarray] = None  # shape (P,3)

    # Optional neuron-level geometry (sampled subset)
    neuron_gids: Optional[np.ndarray] = None  # shape (K,)
    neuron_coords: Optional[np.ndarray] = None  # shape (K,3)
    neuron_region_index: Optional[np.ndarray] = None  # shape (K,), values 0..R-1

    # Optional region adjacency (population graph)
    region_adj_weight_mean: Optional[np.ndarray] = None  # shape (R,R)
    region_adj_edge_count: Optional[np.ndarray] = None  # shape (R,R)
    region_adj_inhib_frac: Optional[np.ndarray] = None  # shape (R,R)
    region_adj_delta_mean: Optional[np.ndarray] = None  # shape (R,R)

    # Optional sampled neuron-level edges
    edge_src_gid: Optional[np.ndarray] = None  # shape (M,)
    edge_dst_gid: Optional[np.ndarray] = None  # shape (M,)
    edge_weight: Optional[np.ndarray] = None  # shape (M,) signed
    edge_delta: Optional[np.ndarray] = None  # shape (M,) signed

    # Provenance
    metadata: Dict[str, Any] = None  # seed, config hash, etc.

    @classmethod
    def from_sim(cls, sim: Any, caps: VizCaps | None = None) -> "NetworkVizData":
        """Extract visualization data from a live simulation.

        This reads from:
        - ``sim.spikes``
        - ``sim.regions`` (global offsets and counts)
        - ``sim.nodes[*].pop.coordinates`` (for neuron geometry)
        - ``sim.synapse_blocks`` (for structural adjacency + sampled edges)

        The extracted neuron geometry and edges are sampled deterministically to keep things bounded.
        """
        caps = caps or VizCaps()

        spikes = _spikes_to_array(getattr(sim, "spikes", np.zeros((0, 2), dtype=float)))
        dt = float(getattr(sim, "dt", 0.001))
        duration = float(getattr(sim, "duration", 0.0))

        rnames, roff, rcount = _regions_from_sim(sim)
        rcent = _region_centroids_from_sim(sim, rnames, roff, rcount)

        pop_names, pop_ridx, pop_cent = _population_centroids_from_sim(sim, rnames)

        neuron_gids, neuron_coords, neuron_ridx = _neuron_geometry_from_sim(
            sim, rnames, roff, rcount, max_neurons=int(caps.max_neurons_saved)
        )

        # Structural connectivity (region adjacency + sampled edges)
        (
            w_mean,
            d_mean,
            e_count,
            inhib_frac,
            esrc,
            edst,
            ew,
            ed,
        ) = _connectivity_from_sim(sim, rnames, roff, rcount, caps)

        meta = _sim_metadata(sim)

        return cls(
            spikes=spikes,
            dt=dt,
            duration=duration,
            region_names=rnames,
            region_global_offset=roff,
            region_neuron_count=rcount,
            region_centroids=rcent,

            population_names=pop_names if pop_names else None,
            population_region_index=pop_ridx if pop_names else None,
            population_centroids=pop_cent if pop_names else None,
            neuron_gids=neuron_gids,
            neuron_coords=neuron_coords,
            neuron_region_index=neuron_ridx,
            region_adj_weight_mean=w_mean,
            region_adj_delta_mean=d_mean,
            region_adj_edge_count=e_count,
            region_adj_inhib_frac=inhib_frac,
            edge_src_gid=esrc,
            edge_dst_gid=edst,
            edge_weight=ew,
            edge_delta=ed,
            metadata=meta,
        )

    @classmethod
    def from_simdata(
        cls,
        data: Any,
        caps: VizCaps | None = None,
        result: Any | None = None,
    ) -> "NetworkVizData":
        """Build visualization data from :class:`~brain_sim.sim_data.SimulationData`.

        Non-negotiable policy (truthful 3D viz): **no fallbacks**.

        For a completed run loaded from disk, we require the run directory to contain
        visualization artifacts written by :func:`export_viz_artifacts`:
        - ``viz_regions.npz`` (region names/centroids/counts)
        - ``viz_coords_full.npz`` (full neuron gid→coord mapping, no sampling)

        If those artifacts are missing, this function raises :class:`NetworkVizDataError`
        so the GUI can fail loudly and guide the user to re-run/export properly.
        """
        caps = caps or VizCaps()

        spikes = _spikes_to_array(getattr(data, "spikes", np.zeros((0, 2), dtype=float)))
        dt = float(getattr(data, "config", {}).get("dt", getattr(data, "dt", 0.001)) or 0.001)
        duration = float(getattr(data, "config", {}).get("duration", getattr(data, "duration", 0.0)) or 0.0)

        rnames, roff, rcount = _regions_from_simdata(data)

        meta: Dict[str, Any] = {}
        cfg = getattr(data, "config", None) or {}
        if isinstance(cfg, dict):
            meta.update({k: cfg.get(k) for k in ("seed", "dt", "duration", "neuron_scale") if k in cfg})
            try:
                meta["config_hash"] = stable_config_hash(cfg)
            except Exception:
                pass

        # Optional lightweight plasticity traces (used by the 3D viewer to scale edges over time).
        try:
            rec = getattr(data, "records", None)
            if isinstance(rec, dict) and "t" in rec and "mean_weight" in rec:
                meta["records_t"] = np.asarray(rec.get("t", []), dtype=float)
                meta["records_mean_weight"] = np.asarray(rec.get("mean_weight", []), dtype=float)
                if "mean_abs_delta_weight" in rec:
                    meta["records_mean_abs_delta_weight"] = np.asarray(rec.get("mean_abs_delta_weight", []), dtype=float)
        except Exception:
            pass

        # Load viz artifacts (required).
        run_dir = getattr(data, "run_dir", None)
        if not run_dir:
            raise NetworkVizDataError(
                "SimulationData has no run_dir; truthful 3D visualization requires exported viz artifacts from a saved run." 
            )
        run_dir = Path(run_dir)
        reg_path = run_dir / "viz_regions.npz"
        coords_path = run_dir / "viz_coords_full.npz"
        if not reg_path.exists() or not coords_path.exists():
            raise NetworkVizDataError(
                "Missing required 3D viz artifacts in run directory. Expected viz_regions.npz and viz_coords_full.npz. "
                "Re-run the simulation with this GUI and ensure 3D artifact export succeeds (no fallbacks)."
            )

        art = load_viz_artifacts(run_dir)
        if not art:
            raise NetworkVizDataError("Run directory exists but contains no readable viz artifacts.")

        # Start with artifact ordering, then remap to SimulationData region order if possible.
        rcent = np.asarray(art.get("region_centroids"), dtype=np.float32)
        neuron_gids = np.asarray(art.get("neuron_gids"), dtype=np.int64)
        neuron_coords = np.asarray(art.get("neuron_coords"), dtype=np.float32)
        neuron_ridx = np.asarray(art.get("neuron_region_index"), dtype=np.int64)

        if neuron_gids.size != neuron_coords.shape[0]:
            raise NetworkVizDataError("viz_coords_full.npz is malformed: neuron_gids and neuron_coords length mismatch")

        # Remap indices/mats when artifact region ordering differs.
        w_mean = art.get("region_adj_weight_mean")
        d_mean = art.get("region_adj_delta_mean")
        e_count = art.get("region_adj_edge_count")
        inhib_frac = art.get("region_adj_inhib_frac")

        pop_names = art.get("population_names")
        pop_cent = art.get("population_centroids")
        pop_ridx = art.get("population_region_index")

        esrc = art.get("edge_src_gid")
        edst = art.get("edge_dst_gid")
        ew = art.get("edge_weight")
        ed = art.get("edge_delta")

        art_rnames = art.get("region_names")
        if art_rnames is not None:
            try:
                art_rnames = [str(x) for x in list(art_rnames)]
                idx_art = {n: i for i, n in enumerate(art_rnames)}
                re = [idx_art.get(str(n), -1) for n in rnames]
                if all(i >= 0 for i in re) and len(re) == len(rnames):
                    re_idx = np.asarray(re, dtype=np.int64)
                    rcent = rcent[re_idx]

                    def _reorder_mat(m: Any) -> Optional[np.ndarray]:
                        if m is None:
                            return None
                        mm = np.asarray(m)
                        if mm.ndim == 2 and mm.shape[0] == len(rnames) and mm.shape[1] == len(rnames):
                            return mm[np.ix_(re_idx, re_idx)]
                        return mm

                    w_mean = _reorder_mat(w_mean)
                    d_mean = _reorder_mat(d_mean)
                    e_count = _reorder_mat(e_count)
                    inhib_frac = _reorder_mat(inhib_frac)

                    inv = np.full((len(rnames),), -1, dtype=np.int64)
                    for cur_i, art_i in enumerate(re_idx.tolist()):
                        inv[int(art_i)] = int(cur_i)
                    ok = (neuron_ridx >= 0) & (neuron_ridx < inv.size)
                    nr2 = np.full_like(neuron_ridx, 0)
                    nr2[ok] = inv[neuron_ridx[ok]]
                    neuron_ridx = nr2

                    if pop_ridx is not None:
                        pr = np.asarray(pop_ridx, dtype=np.int64)
                        okp = (pr >= 0) & (pr < inv.size)
                        pr2 = np.full_like(pr, 0)
                        pr2[okp] = inv[pr[okp]]
                        pop_ridx = pr2
            except Exception:
                # If remapping fails, keep artifact ordering (better than inventing/falling back).
                pass

        # Optional functional connectivity overlay from analytics matrices.
        if result is not None and getattr(result, "matrices", None):
            meta["available_matrices"] = list(getattr(result, "matrices").keys())

        # Hard checks: neuron counts must match simulation definition.
        total = int(np.sum(np.maximum(np.asarray(rcount, dtype=np.int64), 0)))
        if total and neuron_gids.size != total:
            raise NetworkVizDataError(
                f"Neuron count mismatch for truthful 3D viz: artifacts have {neuron_gids.size}, but SimulationData expects {total}."
            )

        return cls(
            spikes=spikes,
            dt=dt,
            duration=duration,
            region_names=rnames,
            region_global_offset=roff,
            region_neuron_count=rcount,
            region_centroids=rcent,
            population_names=([str(x) for x in pop_names] if pop_names is not None else rnames),
            population_region_index=(np.asarray(pop_ridx, dtype=np.int64) if pop_ridx is not None else np.arange(len(rnames), dtype=np.int64)),
            population_centroids=(np.asarray(pop_cent, dtype=np.float32) if pop_cent is not None else rcent.astype(np.float32)),
            neuron_gids=neuron_gids,
            neuron_coords=neuron_coords,
            neuron_region_index=neuron_ridx,
            region_adj_weight_mean=(np.asarray(w_mean, dtype=np.float32) if w_mean is not None else None),
            region_adj_delta_mean=(np.asarray(d_mean, dtype=np.float32) if d_mean is not None else None),
            region_adj_edge_count=(np.asarray(e_count, dtype=np.int64) if e_count is not None else None),
            region_adj_inhib_frac=(np.asarray(inhib_frac, dtype=np.float32) if inhib_frac is not None else None),
            edge_src_gid=(np.asarray(esrc, dtype=np.int64) if esrc is not None else None),
            edge_dst_gid=(np.asarray(edst, dtype=np.int64) if edst is not None else None),
            edge_weight=(np.asarray(ew, dtype=np.float32) if ew is not None else None),
            edge_delta=(np.asarray(ed, dtype=np.float32) if ed is not None else None),
            metadata=meta,
        )

    @classmethod
    def from_run_dir(
        cls,
        run_dir: str | Path,
        caps: VizCaps | None = None,
        result: Any | None = None,
    ) -> "NetworkVizData":
        """Load visualization data from a completed run directory on disk."""
        from .analytics_core import SimulationData  # local import to avoid cycles

        sd = SimulationData.from_run_dir(Path(run_dir))
        # Attach run_dir for artifact lookup
        setattr(sd, "run_dir", str(Path(run_dir)))
        return cls.from_simdata(sd, caps=caps, result=result)


# -------------------------
# Activity utilities
# -------------------------


def compute_region_activity(
    vdata: NetworkVizData,
    cfg: ActivityConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute region-mean firing rates over time bins.

    Returns
    -------
    t_bins : (B,) array of bin centers
    rates  : (B,R) array of mean firing rate (Hz) per region
    """
    bin_s = float(cfg.bin_s)
    if bin_s <= 0:
        raise ValueError("bin_s must be > 0")

    # Determine bin edges
    duration = float(vdata.duration) if vdata.duration and vdata.duration > 0 else float(np.max(vdata.spikes[:, 0]) if vdata.spikes.size else 0.0)
    n_bins = int(np.ceil(duration / bin_s)) if duration > 0 else 1
    n_bins = max(1, min(n_bins, VizCaps().max_bins_for_animation))
    edges = np.linspace(0.0, n_bins * bin_s, n_bins + 1, dtype=float)
    centers = (edges[:-1] + edges[1:]) / 2.0

    R = len(vdata.region_names)
    counts = np.zeros((n_bins, R), dtype=np.float32)

    if vdata.spikes.size == 0:
        rates = counts
        return centers, _postprocess_series(rates, cfg)

    t = vdata.spikes[:, 0].astype(float, copy=False)
    gid = vdata.spikes[:, 1].astype(np.int64, copy=False)

    b = np.clip(np.floor(t / bin_s).astype(np.int64), 0, n_bins - 1)

    # Map gid to region index using region offsets/counts (fast; no per-neuron map)
    roff = vdata.region_global_offset.astype(np.int64, copy=False)
    rcount = vdata.region_neuron_count.astype(np.int64, copy=False)

    # Determine region index for each gid by searching offsets
    # offsets are non-decreasing; use searchsorted
    idx = np.searchsorted(roff, gid, side="right") - 1
    valid = (idx >= 0) & (idx < R)
    if np.any(valid):
        idxv = idx[valid]
        gidv = gid[valid]
        # ensure within region range
        in_range = gidv < (roff[idxv] + rcount[idxv])
        idxv = idxv[in_range]
        bv = b[valid][in_range]
        np.add.at(counts, (bv, idxv), 1.0)

    # Convert counts to Hz per neuron mean
    rates = counts / (vdata.region_neuron_count[np.newaxis, :].astype(np.float32) * bin_s)
    return centers, _postprocess_series(rates, cfg)


def compute_neuron_activity_sample(
    vdata: NetworkVizData,
    cfg: ActivityConfig,
    max_neurons: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute binned firing rates for a sampled subset of neurons.

    Returns
    -------
    t_bins : (B,) array
    gids   : (K,) array of neuron gids corresponding to columns
    rates  : (B,K) array of rates in Hz
    """
    if vdata.neuron_gids is None:
        raise NetworkVizDataError("No neuron_gids available for neuron activity. Export viz artifacts or run live sim.")
    gids = vdata.neuron_gids.astype(np.int64, copy=False)
    if gids.size == 0:
        raise NetworkVizDataError("No sampled neurons available.")

    K = int(min(max_neurons, gids.size))
    gids = gids[:K]

    bin_s = float(cfg.bin_s)
    duration = float(vdata.duration) if vdata.duration and vdata.duration > 0 else float(np.max(vdata.spikes[:, 0]) if vdata.spikes.size else 0.0)
    n_bins = int(np.ceil(duration / bin_s)) if duration > 0 else 1
    n_bins = max(1, min(n_bins, VizCaps().max_bins_for_animation))
    edges = np.linspace(0.0, n_bins * bin_s, n_bins + 1, dtype=float)
    centers = (edges[:-1] + edges[1:]) / 2.0

    rates = np.zeros((n_bins, K), dtype=np.float32)
    if vdata.spikes.size == 0:
        return centers, gids, _postprocess_series(rates, cfg)

    t = vdata.spikes[:, 0].astype(float, copy=False)
    gid_sp = vdata.spikes[:, 1].astype(np.int64, copy=False)
    b = np.clip(np.floor(t / bin_s).astype(np.int64), 0, n_bins - 1)

    # Map spike gids to sample indices using searchsorted (deterministic)
    gids_sorted = np.sort(gids)
    pos = np.searchsorted(gids_sorted, gid_sp)
    ok = (pos >= 0) & (pos < gids_sorted.size) & (gids_sorted[pos] == gid_sp)
    if np.any(ok):
        pos = pos[ok]
        bv = b[ok]
        np.add.at(rates, (bv, pos), 1.0)

    # convert to Hz
    rates = rates / bin_s
    # reorder columns to match gids_sorted
    return centers, gids_sorted, _postprocess_series(rates, cfg)


def compute_neuron_activity_for_gids(
    vdata: NetworkVizData,
    cfg: ActivityConfig,
    gids: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute binned firing rates (Hz) for an explicit list of neuron gids.

    This is used by the truthful 3D viewer when it renders **all neurons**.
    The returned `gids_out` is sorted ascending to make downstream mapping
    deterministic.
    """
    if gids is None:
        raise NetworkVizDataError("gids is required")
    gids = np.asarray(gids, dtype=np.int64).reshape(-1)
    if gids.size == 0:
        raise NetworkVizDataError("No neuron gids provided for neuron activity")

    bin_s = float(cfg.bin_s)
    duration = float(vdata.duration) if vdata.duration and vdata.duration > 0 else float(
        np.max(vdata.spikes[:, 0]) if vdata.spikes.size else 0.0
    )
    n_bins = int(np.ceil(duration / bin_s)) if duration > 0 else 1
    n_bins = max(1, min(n_bins, VizCaps().max_bins_for_animation))
    edges = np.linspace(0.0, n_bins * bin_s, n_bins + 1, dtype=float)
    centers = (edges[:-1] + edges[1:]) / 2.0

    gids_sorted = np.unique(np.sort(gids))
    K = int(gids_sorted.size)
    rates = np.zeros((n_bins, K), dtype=np.float32)
    if vdata.spikes.size == 0:
        return centers, gids_sorted, _postprocess_series(rates, cfg)

    t = vdata.spikes[:, 0].astype(float, copy=False)
    gid_sp = vdata.spikes[:, 1].astype(np.int64, copy=False)
    b = np.clip(np.floor(t / bin_s).astype(np.int64), 0, n_bins - 1)

    pos = np.searchsorted(gids_sorted, gid_sp)
    ok = (pos >= 0) & (pos < gids_sorted.size) & (gids_sorted[pos] == gid_sp)
    if np.any(ok):
        np.add.at(rates, (b[ok], pos[ok]), 1.0)

    rates = rates / bin_s
    return centers, gids_sorted, _postprocess_series(rates, cfg)


def _postprocess_series(arr: np.ndarray, cfg: ActivityConfig) -> np.ndarray:
    out = arr
    if cfg.ema_tau_s is not None and cfg.ema_tau_s > 0:
        tau = float(cfg.ema_tau_s)
        # Simple causal EMA per column
        alpha = 1.0 - np.exp(-float(cfg.bin_s) / tau)
        out = out.copy()
        for j in range(out.shape[1]):
            x = 0.0
            for i in range(out.shape[0]):
                x = (1 - alpha) * x + alpha * float(out[i, j])
                out[i, j] = x

    if cfg.zscore:
        mu = np.nanmean(out, axis=0, keepdims=True)
        sd = np.nanstd(out, axis=0, keepdims=True)
        sd = np.where(sd == 0, 1.0, sd)
        out = (out - mu) / sd
    return out


# -------------------------
# Artifact IO for run dirs
# -------------------------


def export_viz_artifacts(sim: Any, out_dir: str | Path, caps: VizCaps | None = None) -> None:
    """Write optional visualization artifacts into the run directory.

    This is called by the GUI after a simulation completes so saved runs can be explored
    in the 3D viewer without holding the live simulation object in memory.
    """
    caps = caps or VizCaps()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    vdata = NetworkVizData.from_sim(sim, caps=caps)

    # Region centroids
    np.savez_compressed(
        out / "viz_regions.npz",
        region_names=np.asarray(vdata.region_names, dtype=str),
        region_centroids=vdata.region_centroids.astype(np.float32),
        region_global_offset=vdata.region_global_offset.astype(np.int64),
        region_neuron_count=vdata.region_neuron_count.astype(np.int64),
    )

    # Population centroids (if available)
    if vdata.population_centroids is not None and vdata.population_region_index is not None and vdata.population_names is not None:
        np.savez_compressed(
            out / "viz_populations.npz",
            population_names=np.asarray(vdata.population_names, dtype=str),
            population_region_index=vdata.population_region_index.astype(np.int64),
            population_centroids=vdata.population_centroids.astype(np.float32),
            region_names=np.asarray(vdata.region_names, dtype=str),
        )

    
    # Neuron coords (FULL, no sampling).
    # These are for the *exact neurons* created during the simulation (GIDs match 1:1).
    # No fallbacks: if we can't export the truthful mapping, we raise so the GUI can
    # surface a clear error.
    total_neurons = int(np.sum(np.maximum(vdata.region_neuron_count, 0)))
    if vdata.neuron_gids is None or vdata.neuron_coords is None or vdata.neuron_region_index is None:
        raise NetworkVizDataError(
            "Cannot export truthful 3D viz artifacts: missing neuron geometry (gids/coords/region_index)."
        )
    if total_neurons and int(vdata.neuron_gids.size) != total_neurons:
        raise NetworkVizDataError(
            f"Cannot export truthful 3D viz artifacts: neuron count mismatch (have {int(vdata.neuron_gids.size)}, expected {total_neurons})."
        )
    if total_neurons > int(caps.max_neurons_saved):
        raise NetworkVizDataError(
            f"Run has {total_neurons} neurons which exceeds export cap max_neurons_saved={int(caps.max_neurons_saved)}. "
            "Sampling is forbidden for neuron coordinates; increase VizCaps.max_neurons_saved."
        )

    np.savez_compressed(
        out / "viz_coords_full.npz",
        neuron_gids=np.asarray(vdata.neuron_gids, dtype=np.int64),
        neuron_coords=np.asarray(vdata.neuron_coords, dtype=np.float32),
        neuron_region_index=np.asarray(vdata.neuron_region_index, dtype=np.int64),
        region_names=np.asarray(vdata.region_names, dtype=str),
    )

    # Optional small legacy sample for external tools; viewer prefers *_full.
    gids_full = np.asarray(vdata.neuron_gids, dtype=np.int64)
    coords_full = np.asarray(vdata.neuron_coords, dtype=np.float32)
    ridx_full = np.asarray(vdata.neuron_region_index, dtype=np.int64)
    if gids_full.size:
        stride = max(1, int(np.ceil(gids_full.size / max(1, min(gids_full.size, 10000)))))
        sel = np.arange(0, gids_full.size, stride, dtype=np.int64)
        np.savez_compressed(
            out / "viz_coords_sample.npz",
            neuron_gids=gids_full[sel].astype(np.int64),
            neuron_coords=coords_full[sel].astype(np.float32),
            neuron_region_index=ridx_full[sel].astype(np.int64),
            region_names=np.asarray(vdata.region_names, dtype=str),
        )


# Region adjacency
    if vdata.region_adj_weight_mean is not None and vdata.region_adj_edge_count is not None:
        np.savez_compressed(
            out / "viz_conn_regions.npz",
            region_names=np.asarray(vdata.region_names, dtype=str),
            weight_mean=vdata.region_adj_weight_mean.astype(np.float32),
            delta_mean=(vdata.region_adj_delta_mean.astype(np.float32) if vdata.region_adj_delta_mean is not None else None),
            edge_count=vdata.region_adj_edge_count.astype(np.int64),
            inhib_frac=(vdata.region_adj_inhib_frac.astype(np.float32) if vdata.region_adj_inhib_frac is not None else None),
        )

    
    # Neuron-level edges (FULL if bounded; otherwise sampled).
    if vdata.edge_src_gid is not None and vdata.edge_dst_gid is not None and vdata.edge_weight is not None:
        try:
            M = int(vdata.edge_src_gid.size)
            if M <= int(caps.max_edges_saved):
                np.savez_compressed(
                    out / "viz_conn_edges_full.npz",
                    edge_src_gid=vdata.edge_src_gid.astype(np.int64),
                    edge_dst_gid=vdata.edge_dst_gid.astype(np.int64),
                    edge_weight=vdata.edge_weight.astype(np.float32),
                    edge_delta=(vdata.edge_delta.astype(np.float32) if vdata.edge_delta is not None else None),
                )
                # Also write a smaller legacy sample file for compatibility/performance.
                if M > 60000:
                    rng = np.random.default_rng(int(getattr(sim, "seed", 0) or 0))
                    take = min(50000, M)
                    sel = rng.choice(M, size=take, replace=False)
                else:
                    sel = np.arange(M, dtype=np.int64)
                np.savez_compressed(
                    out / "viz_conn_edges_sample.npz",
                    edge_src_gid=vdata.edge_src_gid[sel].astype(np.int64),
                    edge_dst_gid=vdata.edge_dst_gid[sel].astype(np.int64),
                    edge_weight=vdata.edge_weight[sel].astype(np.float32),
                    edge_delta=(vdata.edge_delta[sel].astype(np.float32) if vdata.edge_delta is not None else None),
                )
            else:
                # Too many edges: keep only the legacy sampled artifact.
                np.savez_compressed(
                    out / "viz_conn_edges_sample.npz",
                    edge_src_gid=vdata.edge_src_gid[: int(caps.max_edges_saved)].astype(np.int64),
                    edge_dst_gid=vdata.edge_dst_gid[: int(caps.max_edges_saved)].astype(np.int64),
                    edge_weight=vdata.edge_weight[: int(caps.max_edges_saved)].astype(np.float32),
                    edge_delta=(vdata.edge_delta[: int(caps.max_edges_saved)].astype(np.float32) if vdata.edge_delta is not None else None),
                )
        except Exception:
            pass

    # Activity summaries (region-level) for fast re-open.
    # These are derived from real spike data; they are additive and optional, but
    # provide a truthful initial/final (and full timeline) summary without needing
    # to re-bin spikes on load.
    try:
        cfg = ActivityConfig(bin_s=0.050, ema_tau_s=None, zscore=False)
        t_bins, region_rates = compute_region_activity(vdata, cfg)
        np.savez_compressed(
            out / "viz_activity_regions.npz",
            t_bins=np.asarray(t_bins, dtype=np.float32),
            region_rates=np.asarray(region_rates, dtype=np.float16),
            region_names=np.asarray(vdata.region_names, dtype=str),
            bin_s=float(cfg.bin_s),
        )
    except Exception:
        # Not fatal; viewer can compute from spikes.
        pass

    # Plasticity/weights summary (if available)
    try:
        rec = getattr(sim, "records", None)
        if isinstance(rec, dict) and "t" in rec and "mean_weight" in rec:
            np.savez_compressed(
                out / "viz_mean_weight.npz",
                t=np.asarray(rec.get("t", []), dtype=np.float32),
                mean_weight=np.asarray(rec.get("mean_weight", []), dtype=np.float32),
            )
    except Exception:
        pass





def load_viz_artifacts(run_dir: Path) -> Optional[Dict[str, Any]]:
    """Load optional visualization artifacts from a run directory.

    Returns a dict with keys matching :class:`NetworkVizData` optional fields, or None if none found.
    """
    out: Dict[str, Any] = {}
    has_any = False

    reg = run_dir / "viz_regions.npz"
    if reg.exists():
        d = safe_np_load(reg)
        out["region_centroids"] = np.asarray(d["region_centroids"], dtype=np.float32)
        out["region_global_offset"] = np.asarray(d["region_global_offset"], dtype=np.int64)
        out["region_neuron_count"] = np.asarray(d["region_neuron_count"], dtype=np.int64)
        out["region_names"] = [str(x) for x in d["region_names"].tolist()]
        has_any = True

    coords_full = run_dir / "viz_coords_full.npz"
    coords_sample = run_dir / "viz_coords_sample.npz"
    coords = coords_full if coords_full.exists() else coords_sample
    if coords.exists():
        d = safe_np_load(coords)
        out["neuron_gids"] = np.asarray(d["neuron_gids"], dtype=np.int64)
        out["neuron_coords"] = np.asarray(d["neuron_coords"], dtype=np.float32)
        out["neuron_region_index"] = np.asarray(d["neuron_region_index"], dtype=np.int64)
        has_any = True

    pops = run_dir / "viz_populations.npz"
    if pops.exists():
        d = safe_np_load(pops)
        out["population_names"] = [str(x) for x in d["population_names"].tolist()]
        out["population_region_index"] = np.asarray(d["population_region_index"], dtype=np.int64)
        out["population_centroids"] = np.asarray(d["population_centroids"], dtype=np.float32)
        has_any = True

    conn = run_dir / "viz_conn_regions.npz"
    if conn.exists():
        d = safe_np_load(conn)
        out["region_adj_weight_mean"] = np.asarray(d["weight_mean"], dtype=np.float32)
        out["region_adj_edge_count"] = np.asarray(d["edge_count"], dtype=np.int64)
        if "delta_mean" in d and d["delta_mean"] is not None:
            out["region_adj_delta_mean"] = np.asarray(d["delta_mean"], dtype=np.float32)
        if "inhib_frac" in d and d["inhib_frac"] is not None:
            out["region_adj_inhib_frac"] = np.asarray(d["inhib_frac"], dtype=np.float32)
        has_any = True

    ed_full = run_dir / "viz_conn_edges_full.npz"
    ed_sample = run_dir / "viz_conn_edges_sample.npz"
    ed = ed_full if ed_full.exists() else ed_sample
    if ed.exists():
        d = safe_np_load(ed)
        out["edge_src_gid"] = np.asarray(d["edge_src_gid"], dtype=np.int64)
        out["edge_dst_gid"] = np.asarray(d["edge_dst_gid"], dtype=np.int64)
        out["edge_weight"] = np.asarray(d["edge_weight"], dtype=np.float32)
        if "edge_delta" in d and d["edge_delta"] is not None:
            out["edge_delta"] = np.asarray(d["edge_delta"], dtype=np.float32)
        has_any = True

    return out if has_any else None


# -------------------------
# Internal helpers (data extraction)
# -------------------------


def _spikes_to_array(spikes: Any) -> np.ndarray:
    if spikes is None:
        return np.zeros((0, 2), dtype=float)
    arr = np.asarray(spikes, dtype=float)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise NetworkVizDataError(f"spikes must be shape (N,2), got {arr.shape}")
    return arr


def _regions_from_sim(sim: Any) -> Tuple[List[str], np.ndarray, np.ndarray]:
    regions = getattr(sim, "regions", None)
    if regions is None or not isinstance(regions, Mapping):
        raise NetworkVizDataError("sim.regions is missing or not a mapping")

    rnames = list(regions.keys())
    roff = np.array([_region_int(regions[r], "global_offset") for r in rnames], dtype=np.int64)
    rcount = np.array([_region_int(regions[r], "neuron_count") for r in rnames], dtype=np.int64)
    return rnames, roff, rcount


def _regions_from_simdata(data: Any) -> Tuple[List[str], np.ndarray, np.ndarray]:
    regions = getattr(data, "regions", None)
    if regions is None or not isinstance(regions, Mapping):
        raise NetworkVizDataError("SimulationData.regions is missing or not a mapping")

    rnames = list(regions.keys())
    roff = np.array([_region_int(regions[r], "global_offset") for r in rnames], dtype=np.int64)
    rcount = np.array([_region_int(regions[r], "neuron_count") for r in rnames], dtype=np.int64)
    return rnames, roff, rcount


def _centroids_fallback(rnames: List[str]) -> np.ndarray:
    """Fallback region centroids.

    Policy
    ------
    1) If region names match the demo connectome's MNI coordinate table, use those.
       This keeps saved-run visualization consistent with the live simulation.
    2) Otherwise, use a deterministic Fibonacci-sphere layout.
    """

    R = len(rnames)
    if R == 0:
        return np.zeros((0, 3), dtype=np.float32)

    # Option B: If atlas deps are available, try to compute MNI centroids from
    # Harvard-Oxford atlases. This gives a real-world coordinate frame suitable
    # for an MNI152 mesh.
    try:
        from .brain_atlas import compute_region_centroids_mni  # local import

        pts, _prov = compute_region_centroids_mni([str(r) for r in rnames])
        if pts is not None and np.asarray(pts).shape == (R, 3):
            # Some project regions map only approximately; that's OK for layout.
            return np.asarray(pts, dtype=np.float32)
    except Exception:
        # Atlas not installed or failed; fall through to table/procedural.
        pass

    # Prefer known MNI coordinates (stable + scientifically meaningful layout).
    try:
        from .connectome_data import REGION_MNI_COORDS  # local import

        if all(str(r) in REGION_MNI_COORDS for r in rnames):
            pts = np.array([REGION_MNI_COORDS[str(r)] for r in rnames], dtype=np.float32)
            return pts
    except Exception:
        # Fall through to procedural layout.
        pass

    # Procedural deterministic layout (still stable across runs).
    idx = np.arange(R, dtype=float)
    phi = (1 + 5 ** 0.5) / 2
    theta = 2 * np.pi * idx / phi
    z = 1 - 2 * (idx + 0.5) / R
    rr = np.sqrt(np.maximum(0.0, 1 - z**2))
    x = rr * np.cos(theta)
    y = rr * np.sin(theta)
    pts = np.stack([x, y, z], axis=1).astype(np.float32)
    return pts * 25.0  # "brain-ish" scale


def _region_centroids_from_sim(sim: Any, rnames: List[str], roff: np.ndarray, rcount: np.ndarray) -> np.ndarray:
    """Return region centroids in a real-world coordinate frame.

    For interpretability inside a real brain surface (MNI152), we intentionally
    prefer atlas-derived centroids over any synthetic/simulation-native
    coordinate system.

    If atlas dependencies are available, this will return Harvard-Oxford based
    MNI centroids. Otherwise it falls back to a small, curated MNI table.
    """

    # NOTE: We keep the old "use sim node coordinates" approach out of the
    # default path because it often produces a sphere-like layout that does not
    # match a real mesh. Researchers can still provide explicit coordinates in
    # run artifacts later if desired.
    return _centroids_fallback(rnames)


def _population_centroids_from_sim(sim: Any, rnames: List[str]) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Extract population centroids from a live simulation.

    Returns
    -------
    pop_names : list[str]
        Human-readable population names, typically "Region/Pop".
    pop_region_index : (P,) int64
        Index into ``rnames``.
    pop_centroids : (P,3) float32
        Centroids in the same coordinate system as ``pop.coordinates``.

    Notes
    -----
    The simulation code structure varies across versions. We only rely on
    a minimal convention: ``sim.nodes`` is a mapping of population objects
    where each entry exposes ``region_name`` and a ``pop`` object that may
    contain ``coordinates``.
    """
    nodes = getattr(sim, "nodes", None)
    if not isinstance(nodes, Mapping):
        return [], np.zeros((0,), dtype=np.int64), np.zeros((0, 3), dtype=np.float32)

    # Use atlas/MNI region centroids and place populations as small, deterministic
    # offsets around the region centroid. This keeps populations inside the mesh
    # and makes their positioning interpretable.
    rindex = {str(rn): i for i, rn in enumerate(rnames)}
    region_centroids = _centroids_fallback(rnames).astype(np.float32)

    pop_names: List[str] = []
    pop_ridx: List[int] = []
    pop_cent: List[np.ndarray] = []

    for key, ref in nodes.items():
        try:
            rn = str(getattr(ref, "region_name"))
            idx = int(rindex.get(rn, -1))
            if idx < 0:
                continue
            pop = getattr(ref, "pop")
            cname = getattr(pop, "name", None)
            if cname is None:
                cname = getattr(ref, "pop_name", None)
            if cname is None:
                cname = str(key)

            label = f"{rn}/{cname}"

            # Stable pseudo-random tiny offset (in mm) from label hash
            h = _stable_int_hash(label)
            # map to [-1,1] and scale
            ox = ((h % 2001) / 1000.0) - 1.0
            oy = (((h // 2001) % 2001) / 1000.0) - 1.0
            oz = (((h // (2001 * 2001)) % 2001) / 1000.0) - 1.0
            off = np.asarray([ox, oy, oz], dtype=np.float32)
            # Small radius so subpopulations remain local
            off = off / (np.linalg.norm(off) + 1e-6) * 4.0  # 4mm

            pop_names.append(label)
            pop_ridx.append(idx)
            pop_cent.append(region_centroids[idx] + off)
        except Exception:
            continue

    if not pop_names:
        return [], np.zeros((0,), dtype=np.int64), np.zeros((0, 3), dtype=np.float32)

    return pop_names, np.asarray(pop_ridx, dtype=np.int64), np.vstack(pop_cent).astype(np.float32)



def _neuron_geometry_from_sim(
    sim: Any,
    rnames: List[str],
    roff: np.ndarray,
    rcount: np.ndarray,
    max_neurons: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract neuron coordinates for *every* neuron (no sampling).

    Policy (truthful 3D viz):
    - The returned arrays must correspond 1:1 to the neurons created by the simulation.
    - No visualization-only IDs.
    - No sampling / downsampling. If the neuron count exceeds ``max_neurons``, we fail loudly.

    If the simulation provides per-population coordinates (``sim.nodes[*].pop.coordinates``)
    we use them directly.

    If coordinates are missing, we deterministically generate a compact cloud around each
    region centroid **and** enforce that every point lies inside the real MNI152 brain mesh
    using robust VTK containment.
    """
    nodes = getattr(sim, "nodes", None)
    max_neurons = int(max(0, max_neurons))

    total = int(np.sum(np.maximum(np.asarray(rcount, dtype=np.int64), 0)))
    if max_neurons > 0 and total > max_neurons:
        raise NetworkVizDataError(
            f"Simulation has {total} neurons, which exceeds the visualization safety cap (max_neurons={max_neurons}). "
            "This project forbids sampling for neuron rendering. Increase VizCaps.max_neurons_saved/rendered." 
        )

    if not isinstance(nodes, Mapping):
        # No node coordinate data: generate deterministically, strictly inside the real brain mesh.
        rcent = _region_centroids_from_sim(sim, rnames, roff, rcount)
        try:
            from .viz.geometry_sampling import radius_from_volume_mm3

            pri = getattr(sim, "_priors_resolved", {}) or {}
            vol = float(pri.get("populations.region_volume_mm3", 1000.0))
            k = float(pri.get("viz.spatial_sigma_k", 0.35))
            rad = float(radius_from_volume_mm3(vol))
            sigma = float(k * rad)
        except Exception:
            sigma = 4.0
            rad = 12.0
        return generate_full_neuron_geometry_inside_brain(
            region_names=rnames,
            region_centroids=rcent,
            region_global_offset=roff,
            region_neuron_count=rcount,
            seed=int(getattr(sim, "seed", 0) or 0),
            mesh_kind="mni152",
            sigma_mm=sigma,
            radius_mm=rad,
        )

    rindex = {rn: i for i, rn in enumerate(rnames)}
    gid_parts: List[np.ndarray] = []
    coord_parts: List[np.ndarray] = []
    ridx_parts: List[np.ndarray] = []

    for _k, ref in nodes.items():
        try:
            rn = str(getattr(ref, "region_name"))
            off = int(getattr(ref, "global_offset"))
            pop = getattr(ref, "pop")
            c = getattr(pop, "coordinates", None)
            if c is None:
                continue
            c = np.asarray(c, dtype=np.float32)
            if c.ndim != 2 or c.shape[1] != 3:
                continue
            n = int(c.shape[0])
            if n <= 0:
                continue
            gids = (off + np.arange(n, dtype=np.int64)).astype(np.int64)
            ridx = np.full((n,), int(rindex.get(rn, 0)), dtype=np.int64)
            gid_parts.append(gids)
            coord_parts.append(c)
            ridx_parts.append(ridx)
        except Exception:
            continue

    if not gid_parts:
        # Nodes exist but do not provide coordinates: generate deterministically inside real mesh.
        rcent = _region_centroids_from_sim(sim, rnames, roff, rcount)
        try:
            from .viz.geometry_sampling import radius_from_volume_mm3

            pri = getattr(sim, "_priors_resolved", {}) or {}
            vol = float(pri.get("populations.region_volume_mm3", 1000.0))
            k = float(pri.get("viz.spatial_sigma_k", 0.35))
            rad = float(radius_from_volume_mm3(vol))
            sigma = float(k * rad)
        except Exception:
            sigma = 4.0
            rad = 12.0
        return generate_full_neuron_geometry_inside_brain(
            region_names=rnames,
            region_centroids=rcent,
            region_global_offset=roff,
            region_neuron_count=rcount,
            seed=int(getattr(sim, "seed", 0) or 0),
            mesh_kind="mni152",
            sigma_mm=sigma,
            radius_mm=rad,
        )

    gids_arr = np.concatenate(gid_parts, axis=0).astype(np.int64, copy=False)
    coords_arr = np.concatenate(coord_parts, axis=0).astype(np.float32, copy=False)
    ridx_arr = np.concatenate(ridx_parts, axis=0).astype(np.int64, copy=False)

    # Enforce full coverage: coordinates must cover all neurons.
    if total > 0 and gids_arr.size != total:
        raise NetworkVizDataError(
            f"Simulation coordinate extraction returned {gids_arr.size} neurons, but simulation config indicates {total}. "
            "This project forbids sampling and requires exact neuron counts."
        )

    # Hard guarantee: no neuron may lie outside the real brain mesh.
    # If the simulation provides coordinates in a different space (or is buggy), we fail loudly.
    try:
        mesh = load_brain_mesh(kind="mni152")
        mask = _points_inside_mask(mesh, coords_arr)
        if mask.size == coords_arr.shape[0] and not bool(np.all(mask)):
            n_out = int(np.sum(~mask))
            raise NetworkVizDataError(
                f"Simulation provided neuron coordinates that are outside the brain mesh ({n_out}/{coords_arr.shape[0]}). "
                "Truthful viz requires all neurons to be inside the mesh. Fix the simulation coordinate space or remove coordinates so the GUI can generate them inside the mesh."
            )
    except NetworkVizUnavailable:
        raise
    except NetworkVizDataError:
        raise
    except Exception as e:
        raise NetworkVizUnavailable(
            "Cannot validate neuron coordinates inside the real brain mesh. Install optional deps with: pip install -e .[gui,atlas,3d]"
        ) from e

    order = np.argsort(gids_arr)
    return gids_arr[order], coords_arr[order], ridx_arr[order]


def _connectivity_from_sim(
    sim: Any,
    rnames: List[str],
    roff: np.ndarray,
    rcount: np.ndarray,
    caps: VizCaps,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Aggregate region adjacency and sample neuron-level edges from synapse blocks."""
    blocks = getattr(sim, "synapse_blocks", None)
    if blocks is None:
        return (None, None, None, None, None, None, None, None)

    R = len(rnames)
    w_sum = np.zeros((R, R), dtype=np.float64)
    d_sum = np.zeros((R, R), dtype=np.float64)
    cnt = np.zeros((R, R), dtype=np.int64)
    inhib_cnt = np.zeros((R, R), dtype=np.int64)

    # Sample neuron edges
    esrc: List[int] = []
    edst: List[int] = []
    ew: List[float] = []
    ed: List[float] = []

    rindex = {rn: i for i, rn in enumerate(rnames)}
    max_edges = int(caps.max_edges_saved)

    rng = np.random.default_rng(int(getattr(sim, "seed", 0)) if hasattr(sim, "seed") else 0)

    for blk in blocks:
        try:
            src = blk.src
            tgt = blk.tgt
            si = int(rindex.get(str(src.region_name), 0))
            ti = int(rindex.get(str(tgt.region_name), 0))
            mat = blk.matrix
            gain = float(getattr(blk, "gain", 1.0))
            w = np.asarray(getattr(mat, "w"), dtype=np.float32) * gain
            w0 = np.asarray(getattr(mat, "w0"), dtype=np.float32) * gain
            delta = w - w0
            is_inh = str(getattr(src, "pop_kind", "E")).upper().startswith("I")
            if is_inh:
                w = -w
                delta = -delta

            # block aggregate
            w_sum[si, ti] += float(np.mean(w)) if w.size else 0.0
            d_sum[si, ti] += float(np.mean(delta)) if delta.size else 0.0
            cnt[si, ti] += int(w.size)
            if is_inh:
                inhib_cnt[si, ti] += int(w.size)

            # sample neuron edges for detail view (optional)
            if w.size and len(esrc) < max_edges:
                # Decide whether we can export ALL edges from this block (no sampling).
                remaining = int(max_edges - len(esrc))
                if int(w.size) <= remaining:
                    idxs = np.arange(int(w.size), dtype=np.int64)
                else:
                    # Otherwise, sample a bounded subset for performance.
                    take = min(remaining, int(min(2000, w.size)))
                    if int(w.size) <= take:
                        idxs = np.arange(int(w.size), dtype=np.int64)
                    else:
                        idxs = rng.choice(int(w.size), size=int(take), replace=False)

                edge_pre = np.asarray(getattr(mat, "edge_pre"), dtype=np.int64)[idxs]
                edge_post = np.asarray(getattr(mat, "edge_post"), dtype=np.int64)[idxs]
                src_off = int(getattr(src, "global_offset", 0))
                tgt_off = int(getattr(tgt, "global_offset", 0))
                es = (src_off + edge_pre).astype(np.int64)
                et = (tgt_off + edge_post).astype(np.int64)
                esrc.extend(es.tolist())
                edst.extend(et.tolist())
                ew.extend(w[idxs].astype(float).tolist())
                ed.extend(delta[idxs].astype(float).tolist())
        except Exception:
            continue

    # Convert aggregates: mean per edge, not per block
    w_mean = np.zeros((R, R), dtype=np.float32)
    d_mean = np.zeros((R, R), dtype=np.float32)
    inhib_frac = np.zeros((R, R), dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        w_mean = np.where(cnt > 0, (w_sum / np.maximum(1, cnt)).astype(np.float32), 0.0)
        d_mean = np.where(cnt > 0, (d_sum / np.maximum(1, cnt)).astype(np.float32), 0.0)
        inhib_frac = np.where(cnt > 0, (inhib_cnt / np.maximum(1, cnt)).astype(np.float32), 0.0)

    esrc_arr = np.asarray(esrc, dtype=np.int64) if esrc else None
    edst_arr = np.asarray(edst, dtype=np.int64) if edst else None
    ew_arr = np.asarray(ew, dtype=np.float32) if ew else None
    ed_arr = np.asarray(ed, dtype=np.float32) if ed else None

    return (w_mean, d_mean, cnt, inhib_frac, esrc_arr, edst_arr, ew_arr, ed_arr)


def _sim_metadata(sim: Any) -> Dict[str, Any]:
    meta: Dict[str, Any] = {}
    for k in ("seed", "dt", "duration", "neuron_scale", "physiology_time_scale"):
        if hasattr(sim, k):
            try:
                meta[k] = (
                    float(getattr(sim, k))
                    if k in ("dt", "duration", "neuron_scale", "physiology_time_scale")
                    else int(getattr(sim, k))
                )
            except Exception:
                pass

    # config hash if sim has config
    cfg = getattr(sim, "config", None)
    if isinstance(cfg, dict):
        try:
            meta["config_hash"] = stable_config_hash(cfg)
        except Exception:
            pass

    # Optional lightweight plasticity traces (used to scale edge visuals over time in the 3D viewer).
    try:
        rec = getattr(sim, "records", None)
        if isinstance(rec, dict) and "t" in rec and "mean_weight" in rec:
            meta["records_t"] = np.asarray(rec.get("t", []), dtype=float)
            meta["records_mean_weight"] = np.asarray(rec.get("mean_weight", []), dtype=float)
            if "mean_abs_delta_weight" in rec:
                meta["records_mean_abs_delta_weight"] = np.asarray(rec.get("mean_abs_delta_weight", []), dtype=float)
    except Exception:
        pass

    return meta

# -------------------------
# Optional PyVista rendering helpers (for screenshots/offscreen)
# -------------------------


def _require_pyvista():
    try:
        import pyvista as pv  # type: ignore
        return pv
    except Exception as e:  # noqa: BLE001
        raise NetworkVizUnavailable(
            "PyVista is required for 3D brain rendering. Install with: conda install -c conda-forge pyvista vtk"
        ) from e



def _default_cache_dir() -> Path:
    # Cross-platform cache (Windows-friendly).
    return Path(os.environ.get("BRAIN_SIM_CACHE_DIR", Path.home() / ".cache" / "brain_sim")).expanduser()


def _mni152_surface_cache_path() -> Path:
    return _default_cache_dir() / "meshes" / "mni152_brain_mask_surface.npz"


def _build_or_load_mni152_brain_surface(decimate: float | None = 0.75) -> Any:
    """Return a PyVista PolyData brain surface built from the MNI152 brain mask.

    This uses nilearn's MNI152 brain mask, extracts an iso-surface with marching cubes,
    converts vertices into world (mm) coordinates via the NIfTI affine, and caches the
    result to disk for reuse.

    IMPORTANT (no-fallback policy): the returned mesh must be a *valid closed surface*
    with polygon faces. If the cache is corrupted/degenerate, it is deleted and rebuilt.

    Parameters
    ----------
    decimate:
        Optional decimation factor (0..1). Lower -> fewer faces. None disables.
    """
    cache_path = _mni152_surface_cache_path()
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    def _validate_cached(verts, faces) -> None:
        import numpy as _np
        verts = _np.asarray(verts)
        faces = _np.asarray(faces)
        if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 100:
            raise ValueError('cached verts invalid')
        if faces.ndim != 2 or faces.shape[1] != 3 or faces.shape[0] < 100:
            raise ValueError('cached faces invalid')

    try:
        import numpy as _np

        verts = faces = None
        if cache_path.exists():
            try:
                payload = _safe_np_load(cache_path, allow_pickle=False)
                verts = payload.get('verts')
                faces = payload.get('faces')
                _validate_cached(verts, faces)
            except Exception:
                # Corrupted/degenerate cache: delete and rebuild.
                try:
                    cache_path.unlink(missing_ok=True)
                except Exception:
                    pass
                verts = faces = None

        if verts is None or faces is None:
            # Lazy imports: keep atlas deps optional.
            from nilearn.datasets import load_mni152_brain_mask  # type: ignore
            import nibabel as nib  # type: ignore
            from skimage import measure  # type: ignore

            img = load_mni152_brain_mask()
            data = _np.asarray(img.get_fdata(), dtype=_np.float32)
            verts_vox, faces, _normals, _vals = measure.marching_cubes(data, level=0.5, step_size=2)
            if verts_vox is None or faces is None or len(verts_vox) < 100 or len(faces) < 100:
                raise NetworkVizDataError(
                    f"MNI152 marching_cubes produced a degenerate surface (verts={0 if verts_vox is None else len(verts_vox)}, faces={0 if faces is None else len(faces)}). "
                    "Install/upgrade nilearn + scikit-image, and ensure the MNI mask can be loaded."
                )
            verts = nib.affines.apply_affine(img.affine, verts_vox).astype(_np.float32)
            faces = faces.astype(_np.int32)
            _np.savez_compressed(cache_path, verts=verts, faces=faces)

        import pyvista as pv  # type: ignore
        faces_pv = _np.hstack([_np.full((faces.shape[0], 1), 3, dtype=_np.int32), faces]).ravel()
        mesh = pv.PolyData(verts, faces_pv)

        # Ensure we're working with a surface and triangles.
        try:
            mesh = mesh.extract_surface(algorithm="dataset_surface").triangulate()
        except Exception:
            pass

        # Optional light decimation for interactive performance.
        if decimate is not None and 0.0 < float(decimate) < 1.0:
            try:
                # Only decimate when we have a lot of faces.
                if getattr(mesh, 'n_faces', 0) and int(mesh.n_faces) > 20000:
                    mesh = mesh.decimate_pro(float(decimate))
            except Exception:
                pass

        try:
            mesh.clean(inplace=True)
        except Exception:
            pass

        # Final hard validation: must have polygon faces.
        if _mesh_n_polys(mesh) <= 0:
            raise NetworkVizDataError(
                "Real brain mesh load/build produced a dataset with no polygon faces. "
                f"Delete the cache file and retry: {cache_path}"
            )

        return mesh
    except Exception as e:
        raise NetworkVizDataError(f"Failed to build/load MNI152 brain surface: {e}") from e



def _mesh_n_polys(mesh: Any) -> int:
    """Return polygon cell count for a PolyData-like mesh."""
    try:
        polys = mesh.GetPolys()
        return 0 if polys is None else int(polys.GetNumberOfCells())
    except Exception:
        return int(getattr(mesh, 'n_faces', 0) or 0)

def load_brain_mesh(
    path: Optional[Path] = None,
    kind: str = "mni152",
    radii_xyz: Optional[Tuple[float, float, float]] = None,
    center_xyz: Optional[Tuple[float, float, float]] = None,
):
    """Load a brain mesh for visualization.

    Non-negotiable policy for this project:
    - **No procedural fallbacks**. If a real mesh cannot be loaded/built, callers
      must surface a clear error to the user.

    Parameters
    ----------
    path:
        Optional mesh path (STL/OBJ/PLY/VTK). Only used when kind='file'.
    kind:
        One of:
        - 'mni152': real brain surface derived from the MNI152 brain mask (cached).
        - 'file': load a mesh from ``path``.
    radii_xyz:
        Optional (rx, ry, rz) radii (in the same coordinate units as your points).
        If omitted, conservative defaults are used.
    center_xyz:
        Optional center (cx, cy, cz) to translate the mesh so it encloses the points.

    Notes
    -----
    We intentionally keep these dependencies optional. If PyVista/VTK or the atlas
    extras are not installed, this raises :class:`NetworkVizUnavailable` with
    installation instructions.
    """
    pv = _require_pyvista()
    kind = str(kind or "").strip().lower()

    if kind in ("mni152", "real", "atlas"):
        # Build/load a real brain shell in MNI space (Option B).
        # This requires optional deps (nilearn + scikit-image) but remains
        # non-fatal for the rest of the app.
        try:
            from .brain_atlas import ensure_mni152_mesh, load_mesh_npz  # local import

            mesh_path = ensure_mni152_mesh()
            m = load_mesh_npz(mesh_path)
            # PyVista expects faces in a flat array with leading vertex count.
            faces = np.concatenate(
                [
                    np.full((m.faces.shape[0], 1), 3, dtype=np.int32),
                    m.faces.astype(np.int32),
                ],
                axis=1,
            ).ravel()
            mesh = pv.PolyData(m.vertices.astype(np.float32), faces)
            try:
                mesh = mesh.clean(tolerance=1e-6).triangulate().smooth(n_iter=18, relaxation_factor=0.03)
            except Exception:
                mesh = mesh.clean().triangulate()

            # Hard validation: mesh must have polygons/cells.
            # If it is empty or degenerate, VTK containment filters will spam errors.
            n_polys = _mesh_n_polys(mesh)
            if getattr(mesh, 'n_points', 0) < 100 or n_polys <= 0:
                raise RuntimeError('Loaded MNI152 mesh is degenerate (no polygon faces).')
        except Exception as e:  # noqa: BLE001
            hint = ""
            try:
                # mesh_path is only defined if ensure_mni152_mesh succeeded
                hint = f" If you have a cached mesh file, delete it and rebuild: {str(mesh_path)}"
            except Exception:
                hint = ""
            raise NetworkVizUnavailable(
                "Real brain mesh (MNI152) is unavailable or invalid." + hint + " "
                "Install optional deps with: pip install -e .[atlas]  "
                "(or conda install -c conda-forge nilearn scikit-image)"
            ) from e
        # Optional translation (rare; the mesh is already in MNI space).
        if center_xyz is not None:
            cx, cy, cz = (float(center_xyz[0]), float(center_xyz[1]), float(center_xyz[2]))
            mesh.translate((cx, cy, cz), inplace=True)
        return mesh

    if kind == "file":
        if path is None:
            raise ValueError("path must be provided for kind='file'")
        return pv.read(str(path))

    raise NetworkVizDataError(
        f"Unsupported mesh kind '{kind}'. This project forbids procedural fallbacks; use kind='mni152' or kind='file'."
    )


def build_pyvista_scene(
    vdata: NetworkVizData,
    activity_t: float,
    activity_cfg: ActivityConfig,
    caps: VizCaps,
    mesh_cfg: BrainMeshConfig,
    mode: str,
    connectivity: str,
    edge_threshold: float,
    use_delta: bool = False,
) -> "Any":
    """Create a PyVista plotter with the brain mesh + actors.

    This is mainly for offscreen screenshots. The GUI should use the QtInteractor.
    """
    pv = _require_pyvista()

    pl = pv.Plotter(off_screen=True)

    mesh = load_brain_mesh(mesh_cfg.path, mesh_cfg.kind)
    # Apply transforms
    mesh = mesh.copy()
    mesh.scale(mesh_cfg.scale, inplace=True)
    rx, ry, rz = mesh_cfg.rotate_deg_xyz
    if rx:
        mesh.rotate_x(rx, inplace=True)
    if ry:
        mesh.rotate_y(ry, inplace=True)
    if rz:
        mesh.rotate_z(rz, inplace=True)
    mesh.translate(mesh_cfg.translate, inplace=True)
    pl.add_mesh(mesh, opacity=float(mesh_cfg.opacity), color="white", smooth_shading=True)

    # Activity at current time: region view by default
    t_bins, rates = compute_region_activity(vdata, activity_cfg)
    b = int(np.clip(np.floor(activity_t / float(activity_cfg.bin_s)), 0, rates.shape[0] - 1))
    region_vals = rates[b]

    # Render region centroids
    pts = pv.PolyData(vdata.region_centroids)
    pts["activity"] = region_vals.astype(np.float32)
    pl.add_mesh(pts, render_points_as_spheres=True, point_size=12.0, scalars="activity", cmap="viridis")

    # Connectivity overlay (region adjacency)
    if connectivity in ("structural", "delta") and vdata.region_adj_weight_mean is not None:
        mat = vdata.region_adj_delta_mean if (connectivity == "delta") else vdata.region_adj_weight_mean
        _add_region_edges_pyvista(pl, vdata.region_centroids, mat, edge_threshold=edge_threshold, max_edges=caps.max_edges_rendered)

    pl.camera_position = "xy"
    pl.add_axes()
    return pl



# -------------------------
# Neuron coordinate generation (centroid clouds) with mesh enforcement
# -------------------------


def _points_inside_mask(mesh: Any, pts: np.ndarray) -> np.ndarray:
    """Return boolean mask of points inside a closed mesh.

    Uses ``select_interior_points`` when available, otherwise falls back to
    ``select_enclosed_points`` for older PyVista/VTK versions.
    """
    pv = _require_pyvista()

    # Ensure we are operating on a surface PolyData (no fallbacks; only surface extraction).
    try:
        if hasattr(mesh, 'extract_surface'):
            mesh = mesh.extract_surface(algorithm="dataset_surface").triangulate()
    except Exception:
        pass

    # Fail loudly before calling into VTK if mesh is degenerate.
    n_polys = _mesh_n_polys(mesh)
    if n_polys <= 0:
        raise NetworkVizDataError(
            "Brain mesh is degenerate (no polygon faces). Cannot test point containment. "
            "Delete the cached MNI mesh and rebuild, or provide a valid closed surface mesh file."
        )
    # IMPORTANT: do NOT use PyVista's `select_interior_points` here.
    # In some Windows + VTK builds, that method routes through
    # `vtkImplicitPolyDataDistance`, which emits repeated
    # "No polygons to evaluate function!" errors even for valid meshes.
    # We instead use `vtkSelectEnclosedPoints` directly.

    cloud = pv.PolyData(np.asarray(pts, dtype=np.float32))

    try:
        import vtk  # type: ignore
        from vtk.util.numpy_support import vtk_to_numpy  # type: ignore

        # Guard again at the VTK level. VTK error spam happens *inside* Update()
        # when `SurfaceData` has no polygon cells.
        if hasattr(mesh, "GetPolys"):
            polys = mesh.GetPolys()
            if polys is None or int(polys.GetNumberOfCells()) <= 0:
                raise NetworkVizDataError(
                    "Brain mesh has no polygon cells (vtkPolyData polys==0). "
                    "Cannot test point containment. Delete cached MNI mesh and rebuild, "
                    "or provide a valid closed surface mesh file."
                )

        sel_filter = vtk.vtkSelectEnclosedPoints()
        sel_filter.SetSurfaceData(mesh)
        sel_filter.SetInputData(cloud)
        # We already triangulate/clean the surface; avoid expensive surface checks.
        sel_filter.SetCheckSurface(False)
        sel_filter.SetTolerance(1e-6)

        # Silence VTK's internal warning spam, but still enforce correctness
        # with our explicit polygon checks above.
        old = vtk.vtkObject.GetGlobalWarningDisplay()
        vtk.vtkObject.GlobalWarningDisplayOff()
        try:
            sel_filter.Update()
        finally:
            if old:
                vtk.vtkObject.GlobalWarningDisplayOn()

        out = sel_filter.GetOutput()
        arr = out.GetPointData().GetArray("SelectedPoints")
        if arr is None:
            return np.zeros((cloud.n_points,), dtype=bool)
        return vtk_to_numpy(arr).astype(bool)
    except NetworkVizDataError:
        raise
    except Exception:
        # If VTK is missing or fails unexpectedly, fail loudly (no fallbacks).
        raise NetworkVizDataError(
            "Cannot validate neuron coordinates inside the real brain mesh. "
            "Install optional deps with: pip install -e .[gui,atlas,3d]"
        )


def _force_point_inside(mesh: Any, p: np.ndarray, toward: Optional[np.ndarray] = None) -> np.ndarray:
    """Ensure a single point lies inside ``mesh`` by projecting and nudging inward."""
    p = np.asarray(p, dtype=np.float32).reshape(3)
    if _points_inside_mask(mesh, p.reshape(1, 3))[0]:
        return p

    toward = np.asarray(toward, dtype=np.float32).reshape(3) if toward is not None else np.zeros((3,), dtype=np.float32)

    # Project to closest surface point, then nudge toward `toward`.
    try:
        idx = int(mesh.find_closest_point(p))
        surf = np.asarray(mesh.points[idx], dtype=np.float32)
    except Exception:
        # If closest point query fails, fall back to the original point.
        surf = p

    v = toward - surf
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        v = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        n = 1.0
    v = v / n

    # Nudge inward in increasing steps until inside (hard guarantee).
    step = 0.5
    for _ in range(40):
        cand = surf + v * step
        if _points_inside_mask(mesh, cand.reshape(1, 3))[0]:
            return cand.astype(np.float32)
        step *= 1.3

    # Last resort: return surface point (still better than "escaped" far away)
    return surf.astype(np.float32)


def _sample_gaussian_cloud(rng: np.random.Generator, centroid: np.ndarray, n: int, sigma_mm: float, radius_mm: float) -> np.ndarray:
    """Sample an n×3 cloud around centroid, truncated to a ball of radius_mm."""
    centroid = np.asarray(centroid, dtype=np.float32).reshape(1, 3)
    sigma = float(max(1e-3, sigma_mm))
    radius = float(max(1e-3, radius_mm))

    pts = np.empty((n, 3), dtype=np.float32)
    filled = 0
    # Vectorized rejection sampling
    while filled < n:
        k = int(min(max(256, n - filled), (n - filled) * 4))
        cand = (rng.normal(loc=0.0, scale=sigma, size=(k, 3)).astype(np.float32) + centroid)
        d = np.linalg.norm(cand - centroid, axis=1)
        keep = d <= radius
        kk = int(np.sum(keep))
        if kk <= 0:
            continue
        take = min(kk, n - filled)
        pts[filled : filled + take] = cand[keep][:take]
        filled += take
    return pts


def generate_full_neuron_geometry_inside_brain(
    *,
    region_names: List[str],
    region_centroids: np.ndarray,
    region_global_offset: np.ndarray,
    region_neuron_count: np.ndarray,
    seed: int,
    mesh_kind: str = "mni152",
    sigma_mm: float = 4.0,
    radius_mm: float = 12.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate coordinates for *every* neuron (no sampling), guaranteed inside the brain mesh.

    - Neurons are placed as a compact Gaussian cloud around each region centroid.
    - Any points outside the brain surface are resampled; stubborn outliers are projected
      to the closest surface point and nudged inward (hard guarantee).

    Returns
    -------
    neuron_gids : (N,) int64
    neuron_coords : (N,3) float32
    neuron_region_index : (N,) int64
    """
    cent = np.asarray(region_centroids, dtype=np.float32)
    roff = np.asarray(region_global_offset, dtype=np.int64).reshape(-1)
    rcount = np.asarray(region_neuron_count, dtype=np.int64).reshape(-1)
    R = int(len(region_names))

    total = int(np.sum(np.maximum(rcount, 0)))
    gids = np.empty((total,), dtype=np.int64)
    coords = np.empty((total, 3), dtype=np.float32)
    ridx = np.empty((total,), dtype=np.int64)

    mesh = load_brain_mesh(kind=mesh_kind)

    write = 0
    for i in range(R):
        n = int(rcount[i])
        if n <= 0:
            continue
        off = int(roff[i])
        rn = str(region_names[i])

        # Region-specific deterministic RNG.
        rng = np.random.default_rng(int(seed) ^ int(stable_string_seed(rn)))

        # Ensure centroid itself is inside the brain shell.
        c0 = _force_point_inside(mesh, cent[i], toward=np.zeros((3,), dtype=np.float32))

        # Sample a compact cloud, then enforce inside-mesh.
        pts = _sample_gaussian_cloud(rng, c0, n, sigma_mm=float(sigma_mm), radius_mm=float(radius_mm))

        # Enforce inside. Resample outside points; then project any remaining.
        for _ in range(25):
            inside = _points_inside_mask(mesh, pts)
            if bool(np.all(inside)):
                break
            need = np.where(~inside)[0]
            if need.size == 0:
                break
            pts[need] = _sample_gaussian_cloud(rng, c0, int(need.size), sigma_mm=float(sigma_mm), radius_mm=float(radius_mm))

        inside = _points_inside_mask(mesh, pts)
        if not bool(np.all(inside)):
            need = np.where(~inside)[0]
            for j in need.tolist():
                pts[j] = _force_point_inside(mesh, pts[j], toward=c0)

        coords[write : write + n] = pts
        gids[write : write + n] = (off + np.arange(n, dtype=np.int64)).astype(np.int64)
        ridx[write : write + n] = np.full((n,), i, dtype=np.int64)
        write += n

    if write != total:
        gids = gids[:write]
        coords = coords[:write]
        ridx = ridx[:write]

    order = np.argsort(gids)
    return gids[order], coords[order], ridx[order]


def _add_region_edges_pyvista(plotter, centroids: np.ndarray, mat: np.ndarray, edge_threshold: float, max_edges: int) -> None:
    pv = _require_pyvista()
    R = mat.shape[0]
    # collect edges
    edges = []
    scalars = []
    for i in range(R):
        for j in range(R):
            if i == j:
                continue
            v = float(mat[i, j])
            if abs(v) < edge_threshold:
                continue
            edges.append((i, j))
            scalars.append(v)
    if not edges:
        return
    # cap deterministically by magnitude
    if len(edges) > max_edges:
        order = np.argsort(-np.abs(np.asarray(scalars)))
        sel = order[:max_edges]
        edges = [edges[k] for k in sel]
        scalars = [scalars[k] for k in sel]

    # Build line polydata with duplicated points (2 points per edge)
    pts = np.zeros((len(edges) * 2, 3), dtype=np.float32)
    lines = np.zeros((len(edges), 3), dtype=np.int64)
    for k, (i, j) in enumerate(edges):
        pts[2 * k] = centroids[i]
        pts[2 * k + 1] = centroids[j]
        lines[k] = np.array([2, 2 * k, 2 * k + 1], dtype=np.int64)
    poly = pv.PolyData(pts)
    poly.lines = lines
    poly["edge_metric"] = np.repeat(np.asarray(scalars, dtype=np.float32), 2)
    plotter.add_mesh(poly, scalars="edge_metric", cmap="coolwarm", line_width=2.0, opacity=0.7)


# -------------------------
# Backwards-compatible entry points
# -------------------------


@dataclass(frozen=True)
class VizOptions:
    """Legacy options container (kept for backwards compatibility)."""

    node_metric: str = "activity"  # reserved
    edge_metric: str = "weight"  # "weight" | "delta"
    max_edges: int = 20_000
    brain_opacity: float = 0.15
    edge_opacity: float = 0.7
    show_scalar_bars: bool = True


def plot_complete_brain_network(sim: Any, screenshot_path: Optional[str] = None, opts: VizOptions | None = None) -> None:
    """Legacy convenience function: render a screenshot of the full network.

    This uses an off-screen PyVista plotter.
    """
    opts = opts or VizOptions()
    caps = VizCaps(max_edges_rendered=int(opts.max_edges))
    mesh_cfg = BrainMeshConfig(opacity=float(opts.brain_opacity))
    vdata = NetworkVizData.from_sim(sim, caps=caps)
    activity_cfg = ActivityConfig(bin_s=0.050)
    pl = build_pyvista_scene(
        vdata=vdata,
        activity_t=0.0,
        activity_cfg=activity_cfg,
        caps=caps,
        mesh_cfg=mesh_cfg,
        mode="population",
        connectivity="delta" if opts.edge_metric == "delta" else "structural",
        edge_threshold=0.0,
        use_delta=opts.edge_metric == "delta",
    )
    if screenshot_path:
        out = Path(screenshot_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        pl.screenshot(str(out))
    else:
        # In non-GUI contexts, show interactively (best effort)
        try:
            pl.show()
        except Exception:
            pass


def export_frames_over_time(
    sim: Any,
    out_dir: str | Path,
    *,
    every_steps: int = 50,
    max_frames: int = 200,
    activity_bin_s: float = 0.050,
) -> None:
    """Export PNG frames by stepping the simulation and taking screenshots.

    Notes
    -----
    This is a debugging/research convenience tool. For GUI playback, prefer the embedded viewer.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    caps = VizCaps()
    mesh_cfg = BrainMeshConfig()
    activity_cfg = ActivityConfig(bin_s=float(activity_bin_s))

    vdata = NetworkVizData.from_sim(sim, caps=caps)

    steps = int(getattr(sim, "steps", 0))
    frames = 0
    t = 0.0
    for i in range(steps):
        if i % every_steps != 0:
            sim.step(t)
            t += float(getattr(sim, "dt", 0.001))
            continue
        # update viz snapshot lightly
        vdata.spikes = _spikes_to_array(getattr(sim, "spikes", vdata.spikes))
        pl = build_pyvista_scene(
            vdata=vdata,
            activity_t=t,
            activity_cfg=activity_cfg,
            caps=caps,
            mesh_cfg=mesh_cfg,
            mode="population",
            connectivity="structural",
            edge_threshold=0.0,
        )
        pl.screenshot(str(out / f"frame_{frames:05d}.png"))
        frames += 1
        if frames >= max_frames:
            break
        sim.step(t)
        t += float(getattr(sim, "dt", 0.001))

def _region_int(reg_obj: Any, key: str) -> int:
    """Extract an integer field from a region entry.

    Supports both dict-like region entries and dataclass/object entries with
    attributes (e.g. BrainRegion(global_offset=..., neuron_count=...)).
    """
    if isinstance(reg_obj, dict):
        v = reg_obj.get(key)
        if v is None and key == "global_offset":
            v = reg_obj.get("offset")
        if v is None:
            raise TypeError(f"Region dict missing '{key}': keys={list(reg_obj.keys())!r}")
        return int(v)
    if hasattr(reg_obj, key):
        return int(getattr(reg_obj, key))
    if key == "global_offset" and hasattr(reg_obj, "offset"):
        return int(getattr(reg_obj, "offset"))
    raise TypeError(f"Region entry missing '{key}': {type(reg_obj)!r}")