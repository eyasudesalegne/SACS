from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np

from brain_sim.logger import logger


@dataclass
class SafeNpzLoadError(RuntimeError):
    """Raised when a run artifact cannot be safely loaded."""

    path: str
    message: str

    def __str__(self) -> str:
        return f"{self.message} (path={self.path})"


def _env_allow_legacy() -> bool:
    v = os.environ.get("BRAIN_SIM_ALLOW_LEGACY_UNSAFE_LOAD", "0").strip().lower()
    return v in {"1", "true", "yes", "y", "on"}


def _validate_no_object(z: "np.lib.npyio.NpzFile", p: Path) -> None:
    for k in getattr(z, "files", []):
        try:
            arr = z[k]
        except Exception as e:
            raise SafeNpzLoadError(str(p), f"Failed to read array '{k}' safely: {type(e).__name__}: {e}") from e
        if getattr(arr, "dtype", None) is not None and arr.dtype == object:
            raise SafeNpzLoadError(
                str(p),
                f"Unsafe artifact contains object array '{k}'. Re-export artifacts as numeric arrays.",
            )


def safe_np_load(
    path: str | Path,
    *,
    allow_legacy_unsafe_load: bool = False,
) -> "np.lib.npyio.NpzFile":
    """Load a numpy npz/npy artifact safely.

    Default behavior refuses pickle-based loads and rejects object arrays.

    Legacy escape hatch:
    - If allow_legacy_unsafe_load=True (or env var BRAIN_SIM_ALLOW_LEGACY_UNSAFE_LOAD=1)
      we will *attempt* allow_pickle=True, but still reject object dtype arrays.

    Notes:
    - `np.load(..., allow_pickle=False)` will raise ValueError for object arrays.
    - Even with allow_pickle=True, object arrays are risky; we reject them to keep
      artifact loading non-executable.
    """

    p = Path(path)
    allow_legacy = bool(allow_legacy_unsafe_load or _env_allow_legacy())

    try:
        z = np.load(p, allow_pickle=False)
        try:
            _validate_no_object(z, p)
        except Exception:
            try:
                z.close()
            except Exception:
                pass
            raise
        return z
    except ValueError as e:
        # Common case: legacy object arrays in .npz
        msg = str(e)
        if ("Object arrays" in msg or "allow_pickle" in msg) and allow_legacy:
            logger.warning(
                "Unsafe legacy numpy load enabled for %s. This is discouraged; migrate artifacts.",
                str(p),
            )
            try:
                z = np.load(p, allow_pickle=True)
            except Exception as e2:
                raise SafeNpzLoadError(str(p), f"Failed legacy load: {type(e2).__name__}: {e2}") from e2

            # Reject object arrays even in legacy mode.
            try:
                _validate_no_object(z, p)
            except Exception:
                try:
                    z.close()
                except Exception:
                    pass
                raise
            return z

        raise SafeNpzLoadError(str(p), f"Refused unsafe numpy artifact: {type(e).__name__}: {e}") from e
    except Exception as e:
        raise SafeNpzLoadError(str(p), f"Failed to load artifact: {type(e).__name__}: {e}") from e


def safe_npz_to_dict(
    path: str | Path,
    *,
    allow_legacy_unsafe_load: bool = False,
    keys: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Convenience: load .npz and return a dict of arrays."""

    with safe_np_load(path, allow_legacy_unsafe_load=allow_legacy_unsafe_load) as z:
        if keys is None:
            use = list(getattr(z, "files", []))
        else:
            use = list(keys)
        return {k: z[k] for k in use}


def safe_npz_save(path: str | Path, **arrays: np.ndarray) -> Path:
    """Save arrays to NPZ safely.

    - Rejects object dtype arrays (no pickle-like object containers)
    - Allows numeric arrays and numpy unicode/string arrays (dtype kind 'U'/'S')
    - Converts Python lists/tuples to numpy arrays before validation

    This function does **not** store arbitrary Python objects.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    clean: Dict[str, np.ndarray] = {}
    for k, v in arrays.items():
        arr = np.asarray(v)
        if arr.dtype == object:
            raise ValueError(f"Refusing to save object dtype array '{k}' to NPZ: {p}")
        # allow numeric and fixed strings
        if arr.dtype.kind not in {"b","i","u","f","c","S","U"}:
            raise ValueError(f"Refusing to save unsupported dtype {arr.dtype} for '{k}' to NPZ: {p}")
        clean[str(k)] = arr

    np.savez_compressed(p, **clean)
    return p
