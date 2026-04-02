"""Geometry-aware sampling utilities for synthetic neuron coordinates.

S2: Spatial coordinates (replace fixed 2mm scatter + improve honesty)
----------------------------------------------------------------------

This module intentionally stays lightweight (NumPy-only) so it can be used by the
simulation core without pulling optional visualization dependencies.

Supported sampling modes (contracted by run artifact ``spatial_sampling.json``):

* ``centroid_gaussian``: truncated Gaussian around region centroid.
* ``mask_uniform``: uniform sampling from a provided region mask point cloud.
* ``mesh_rejection``: placeholder here (implemented in 3D viz where PyVista/VTK
  are available). In the simulation core we fail loudly if selected.

Notes
-----
This project does *not* claim these coordinates are anatomical truth. They are
synthetic within-region scatter used for visualization and sanity checks.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


def radius_from_volume_mm3(volume_mm3: float) -> float:
    """Convert a volume (mm^3) to the radius of an equal-volume sphere (mm)."""
    v = float(max(1e-9, volume_mm3))
    return float((3.0 * v / (4.0 * math.pi)) ** (1.0 / 3.0))


def sha256_file(path: str | Path) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_finite(points: np.ndarray) -> None:
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must be (N,3), got {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("Sampled coordinates contain NaN/inf")


def sample_centroid_gaussian(
    *,
    rng: np.random.Generator,
    centroid_mm: np.ndarray,
    n: int,
    sigma_mm: float,
    radius_mm: Optional[float] = None,
) -> np.ndarray:
    """Truncated Gaussian point cloud around ``centroid_mm``.

    If ``radius_mm`` is provided, points are rejection-sampled to fall within a
    ball of that radius.
    """

    arr = np.asarray(centroid_mm, dtype=float).reshape(-1)
    # Backwards compatibility: some unit tests / legacy constructors pass a scalar.
    if arr.size == 1:
        arr = np.array([float(arr[0]), 0.0, 0.0], dtype=float)
    if arr.size != 3:
        raise ValueError(f"centroid_mm must be a 3-vector; got shape {np.asarray(centroid_mm).shape}")
    c = arr.reshape(1, 3)
    n = int(max(0, n))
    sigma = float(max(1e-6, sigma_mm))

    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)

    if radius_mm is None:
        pts = rng.normal(loc=0.0, scale=sigma, size=(n, 3)) + c
        pts = pts.astype(np.float32)
        ensure_finite(pts)
        return pts

    r = float(max(1e-6, radius_mm))
    pts = np.empty((n, 3), dtype=np.float32)
    filled = 0
    while filled < n:
        k = int(min(max(256, n - filled), (n - filled) * 4))
        cand = (rng.normal(loc=0.0, scale=sigma, size=(k, 3)) + c).astype(np.float32)
        d = np.linalg.norm(cand - c, axis=1)
        keep = d <= r
        kk = int(np.sum(keep))
        if kk <= 0:
            continue
        take = min(kk, n - filled)
        pts[filled : filled + take] = cand[keep][:take]
        filled += take

    ensure_finite(pts)
    return pts


def sample_mask_uniform(
    *,
    rng: np.random.Generator,
    mask_points_mm: np.ndarray,
    n: int,
) -> np.ndarray:
    """Uniform sampling from an explicit point cloud representing a region mask.

    ``mask_points_mm`` must be an (M,3) array of points (typically voxel centers)
    in the same coordinate space as other region centroids.
    """
    pts = np.asarray(mask_points_mm, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"mask_points_mm must be (M,3), got {pts.shape}")
    if pts.shape[0] <= 0:
        raise ValueError("mask_points_mm is empty")
    n = int(max(0, n))
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32)
    idx = rng.integers(0, pts.shape[0], size=n, endpoint=False)
    out = pts[idx].astype(np.float32)
    ensure_finite(out)
    return out


@dataclass(frozen=True)
class SpatialSamplingMeta:
    method: str
    sigma_mm: Optional[float]
    radius_mm: Optional[float]
    volume_mm3: Optional[float]
    k: Optional[float]
    geometry_source: Dict[str, Any]

    def to_json(self) -> Dict[str, Any]:
        return {
            "method": str(self.method),
            "sigma_mm": None if self.sigma_mm is None else float(self.sigma_mm),
            "radius_mm": None if self.radius_mm is None else float(self.radius_mm),
            "volume_mm3": None if self.volume_mm3 is None else float(self.volume_mm3),
            "k": None if self.k is None else float(self.k),
            "geometry_source": dict(self.geometry_source or {}),
        }
