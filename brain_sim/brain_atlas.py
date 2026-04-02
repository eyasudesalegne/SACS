"""Optional atlas-backed brain geometry utilities.

This module implements **Option B**: use a real brain template to build a mesh
and use atlas-derived region centroids whenever possible.

Design goals
------------
* Keep dependencies OPTIONAL. If they are missing, callers must degrade
  gracefully.
* Cache all downloaded/built artifacts on disk so first-use cost is paid once.
* Provide deterministic outputs (given the same atlas/template versions).

Dependencies (optional)
-----------------------
* ``nilearn`` for fetching templates/atlases.
* ``scikit-image`` for ``marching_cubes`` to build a surface from a NIfTI volume.
* ``nibabel`` is pulled in by nilearn.

The rest of the GUI and analytics must remain usable if these packages are not
installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np


class AtlasUnavailable(ImportError):
    """Raised when atlas/template functionality is requested but dependencies are missing."""


def _default_cache_dir() -> Path:
    # Keep all heavy artifacts in a user cache folder.
    # Windows: C:\Users\<user>\AppData\Local\brain_sim\cache
    # Linux/macOS: ~/.cache/brain_sim
    root = Path.home() / ".cache" / "brain_sim"
    try:
        root.mkdir(parents=True, exist_ok=True)
    except Exception:
        # If home isn't writable (rare), fall back to current directory.
        root = Path(".") / ".brain_sim_cache"
        root.mkdir(parents=True, exist_ok=True)
    return root


def _require_atlas_deps():
    try:
        import nilearn  # noqa: F401
        import nibabel  # noqa: F401
        from skimage import measure  # noqa: F401
    except Exception as e:  # noqa: BLE001
        raise AtlasUnavailable(
            "Atlas/real-mesh features require extra dependencies. Install with: "
            "pip install -e .[atlas]  (or conda install -c conda-forge nilearn scikit-image)"
        ) from e


@dataclass(frozen=True)
class MeshNPZ:
    """A lightweight mesh container stored in an NPZ file."""

    vertices: np.ndarray  # (V,3) float
    faces: np.ndarray  # (F,3) int triangles
    space: str  # e.g., "mni152"


def ensure_mni152_mesh(cache_dir: Optional[Path] = None, threshold: float = 0.5) -> Path:
    """Build (once) and cache a surface mesh from the MNI152 template.

    Returns the path to a cached ``.npz`` containing ``vertices`` and ``faces``.

    Notes
    -----
    We build the mesh from the *brain mask/intensity* volume using marching cubes.
    This gives a *real* brain-shaped shell in MNI space, suitable for placing
    atlas-derived centroids.
    """
    _require_atlas_deps()
    from nilearn import datasets
    import nibabel as nib
    from skimage import measure

    cache_dir = cache_dir or _default_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / "mni152_brain_mesh.npz"
    if out.exists():
        # Validate cache integrity. If the cached mesh has no faces (can happen
        # if an earlier run was interrupted or a corrupted file was written),
        # delete and rebuild so downstream VTK filters don't crash/spam.
        try:
            z = np.load(str(out), allow_pickle=False)
            verts = np.asarray(z.get("vertices"), dtype=np.float32)
            faces = np.asarray(z.get("faces"), dtype=np.int32)
            if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 100:
                raise ValueError("cached mesh has invalid vertices")
            if faces.ndim != 2 or faces.shape[1] != 3 or faces.shape[0] < 100:
                raise ValueError("cached mesh has no faces")
            return out
        except Exception:
            try:
                out.unlink(missing_ok=True)
            except Exception:
                pass

    # IMPORTANT: build from the *brain mask*, not the raw template intensity.
    # Using the mask yields a true outer surface (whole-brain shell) instead of
    # a blobby/ellipsoidal shape that can happen with intensity thresholding.
    img = datasets.load_mni152_brain_mask()
    if isinstance(img, str):
        img = nib.load(img)

    # Binary volume (0/1). marching_cubes expects floats.
    vol = np.asarray(img.get_fdata(), dtype=np.float32)
    if vol.ndim != 3:
        raise RuntimeError(f"Unexpected MNI brain mask shape: {vol.shape}")

    level = float(threshold)

    # Build the surface mesh. Step size trades accuracy for speed.
    # (2 is a good balance for a cached mesh used in interactive rendering.)
    verts, faces, _normals, _values = measure.marching_cubes(vol, level=level, step_size=2)
    # Defensive: avoid writing an empty/degenerate mesh which later causes VTK
    # containment filters to emit "No polygons to evaluate function!".
    if verts is None or faces is None or len(verts) < 100 or len(faces) < 100:
        raise RuntimeError(
            f"MNI152 marching_cubes produced an invalid mesh (verts={0 if verts is None else len(verts)}, faces={0 if faces is None else len(faces)}). "
            "This usually indicates a corrupted input volume or an incompatible scikit-image/VTK stack."
        )

    # Convert voxel indices to world coordinates (mm) using affine.
    aff = np.asarray(img.affine, dtype=np.float64)
    # verts are in voxel coordinates (i,j,k). Add 1 for homogeneous coordinate.
    v_h = np.concatenate([verts, np.ones((verts.shape[0], 1), dtype=np.float64)], axis=1)
    v_w = (aff @ v_h.T).T[:, :3]

    np.savez_compressed(out, vertices=v_w.astype(np.float32), faces=faces.astype(np.int32), space="mni152")
    return out


def load_mesh_npz(path: Path) -> MeshNPZ:
    z = np.load(str(path), allow_pickle=False)
    verts = np.asarray(z["vertices"], dtype=np.float32)
    faces = np.asarray(z["faces"], dtype=np.int32)
    space = str(z.get("space", "unknown"))
    return MeshNPZ(vertices=verts, faces=faces, space=space)


def _centroid_of_label(mask: np.ndarray, affine: np.ndarray) -> Optional[np.ndarray]:
    idx = np.argwhere(mask)
    if idx.size == 0:
        return None
    mean_vox = idx.mean(axis=0)
    v_h = np.array([mean_vox[0], mean_vox[1], mean_vox[2], 1.0], dtype=np.float64)
    w = (affine @ v_h)[:3]
    return w.astype(np.float32)


def fetch_harvard_oxford_atlases(cache_dir: Optional[Path] = None):
    """Fetch Harvard-Oxford cortical + subcortical atlases (maxprob).

    Returns a tuple (cortical, subcortical) where each is a dict with keys:
    ``maps`` (nibabel image path) and ``labels`` (list[str]).
    """
    _require_atlas_deps()
    from nilearn import datasets

    cache_dir = cache_dir or _default_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)

    cort = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm", data_dir=str(cache_dir))
    sub = datasets.fetch_atlas_harvard_oxford("sub-maxprob-thr25-2mm", data_dir=str(cache_dir))
    return cort, sub


def _best_label_index(labels: List[str], candidates: Iterable[str]) -> Optional[int]:
    # Labels include a background entry at index 0.
    labels_l = [str(l).lower() for l in labels]
    for cand in candidates:
        c = str(cand).lower()
        for i, lab in enumerate(labels_l):
            if c in lab:
                return i
    return None


def compute_region_centroids_mni(
    region_names: List[str],
    cache_dir: Optional[Path] = None,
) -> Tuple[np.ndarray, Dict[str, str]]:
    """Compute MNI centroids for project regions.

    Strategy
    --------
    1) Try to match each region name to Harvard-Oxford atlas labels.
    2) If not found, fall back to a curated approximate MNI table.

    Returns
    -------
    centroids : (R,3) float32 in MNI mm coordinates
    provenance : dict mapping region_name -> "atlas" | "table" | "missing"
    """
    _require_atlas_deps()
    import nibabel as nib

    cache_dir = cache_dir or _default_cache_dir()
    cort, sub = fetch_harvard_oxford_atlases(cache_dir)

    cort_img = nib.load(str(cort["maps"]))
    sub_img = nib.load(str(sub["maps"]))
    cort_data = np.asarray(cort_img.get_fdata(), dtype=np.int16)
    sub_data = np.asarray(sub_img.get_fdata(), dtype=np.int16)

    # Candidates per project region. Keep this explicit and easy to update.
    # Where project regions are more specific than atlas labels, we pick the
    # closest available structure (marked in provenance as "atlas(approx)").
    candidates: Dict[str, List[str]] = {
        # Amygdala complex
        "BLA": ["amygdala"],
        "LA": ["amygdala"],
        "CeA": ["amygdala"],
        # Prefrontal
        "mPFC": ["frontal"],
        "vmPFC": ["frontal"],
        "DLPFC": ["middle frontal"],
        "OFC": ["orbitofrontal"],
        "dACC": ["cingulate"],
        "rACC": ["cingulate"],
        # Hippocampus
        "CA1": ["hippocampus"],
        "CA3": ["hippocampus"],
        "DG": ["hippocampus"],
        "Subiculum": ["hippocampus"],
        # BNST does not exist as label; use caudate/putamen as nearest limbic basal ganglia
        "aBNST": ["caudate"],
        "pBNST": ["caudate"],
        # Insula
        "AI": ["insula"],
        # PAG labels are not in HO; will fall back to table
        "dPAG": [],
        "lPAG": [],
        "vlPAG": [],
        # Parietal/PI ambiguous; try parietal operculum/insula
        "PI": ["pariet"],
    }

    # Curated fallback table (MNI mm). Keep it small and only for missing regions.
    try:
        from .connectome_data import REGION_MNI_COORDS as _TABLE
    except Exception:
        _TABLE = {}

    cents = np.zeros((len(region_names), 3), dtype=np.float32)
    prov: Dict[str, str] = {}
    for i, rn in enumerate(region_names):
        name = str(rn)
        # Try exact label match first (case-insensitive substring).
        cand = candidates.get(name, [name])

        idx = _best_label_index(list(sub["labels"]), cand)
        src = "sub"
        img_data = sub_data
        aff = sub_img.affine
        labels = list(sub["labels"])
        if idx is None:
            idx = _best_label_index(list(cort["labels"]), cand)
            src = "cort"
            img_data = cort_data
            aff = cort_img.affine
            labels = list(cort["labels"])

        c = None
        if idx is not None and idx > 0:
            c = _centroid_of_label(img_data == int(idx), np.asarray(aff, dtype=np.float64))
            if c is not None:
                prov[name] = f"atlas:{src}:{labels[idx]}"
        if c is None:
            if name in _TABLE:
                c = np.asarray(_TABLE[name], dtype=np.float32)
                prov[name] = "table"
            else:
                c = np.zeros((3,), dtype=np.float32)
                prov[name] = "missing"
        cents[i] = c

    return cents, prov
