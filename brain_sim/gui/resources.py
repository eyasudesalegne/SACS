"""Runtime resource helpers (dev + frozen builds).

Use resource_path() for any file accessed at runtime (icons, defaults, params).
"""

from __future__ import annotations

import sys
from pathlib import Path
from importlib import resources as importlib_resources


def _norm_relpath(relpath: str) -> str:
    """Normalize resource relpaths.

    Some call sites historically passed paths like "brain_sim/params/x.yaml".
    Our resource root already points at the *package* root, so we strip any
    leading "brain_sim/" prefix to avoid duplicate path segments.
    """
    rel = str(relpath).replace("\\", "/").lstrip("/")
    if rel.startswith("brain_sim/"):
        rel = rel[len("brain_sim/"):]
    return rel


def resource_root() -> Path:
    """Return the root folder for bundled resources."""
    # PyInstaller provides sys._MEIPASS for extracted bundle.
    base = getattr(sys, "_MEIPASS", None)
    if base:
        # In frozen builds, package resources commonly live under a top-level
        # "brain_sim" package directory inside the bundle.
        b = Path(base)
        pkg_root = b / "brain_sim"
        return pkg_root if pkg_root.exists() else b
    # Dev/installed mode: resources live inside the installed package.
    try:
        return Path(importlib_resources.files("brain_sim"))
    except Exception:
        # Fallback for unusual environments: repo root is two levels up.
        return Path(__file__).resolve().parents[2]


def resource_path(relpath: str) -> Path:
    """Resolve a resource path that works in dev and frozen builds."""
    rel = _norm_relpath(relpath)
    return resource_root() / rel


def resource_bytes(relpath: str) -> bytes:
    """Load a small resource as bytes in a packaging-safe way."""
    rel = _norm_relpath(relpath)
    # Frozen builds: read from extracted folder.
    base = getattr(sys, "_MEIPASS", None)
    if base:
        return resource_path(rel).read_bytes()

    # Installed/dev mode: importlib.resources (package data).
    try:
        return (importlib_resources.files("brain_sim") / rel).read_bytes()
    except Exception:
        # Final fallback: filesystem path.
        return resource_path(rel).read_bytes()


def load_qpixmap(relpath: str):
    """Return a QPixmap from package resources (safe for wheels + frozen builds)."""
    from PyQt5.QtGui import QPixmap

    pm = QPixmap()
    try:
        data = resource_bytes(relpath)
        pm.loadFromData(data)
        return pm
    except Exception:
        try:
            pm.load(str(resource_path(relpath)))
        except Exception:
            pass
        return pm


def ensure_resource_exists(relpath: str) -> Path:
    p = resource_path(relpath)
    if not p.exists():
        raise FileNotFoundError(f"Missing resource: {relpath}")
    return p
