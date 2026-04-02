from __future__ import annotations

import os
import sys
from pathlib import Path


def _is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False)) and hasattr(sys, "_MEIPASS")


def get_project_root() -> Path:
    """Best-effort locator for both source checkouts and frozen builds."""
    if _is_frozen():
        return Path(getattr(sys, "_MEIPASS"))
    return Path(__file__).resolve().parent.parent


def get_data_path(rel_path: str) -> Path:
    """Return an absolute path to a packaged data file.

    Callers may pass either:
    - "example_data/foo"
    - "brain_sim/example_data/foo"
    """

    rel = rel_path.replace("\\", "/")
    if not rel.startswith("brain_sim/"):
        rel = f"brain_sim/{rel}"

    # 1) Frozen builds (PyInstaller)
    if _is_frozen():
        p = Path(getattr(sys, "_MEIPASS")) / rel
        if p.exists():
            return p

    # 2) Optional override for reviewers
    override = os.environ.get("BRAINSIM_DATA_ROOT", "").strip()
    if override:
        p = Path(override) / rel
        if p.exists():
            return p

    # 3) Source checkout / installed package data
    root = get_project_root()
    p = root / rel
    if p.exists():
        return p

    # 4) Relative to package directory
    p2 = Path(__file__).resolve().parent / rel.replace("brain_sim/", "")
    if p2.exists():
        return p2

    raise FileNotFoundError(f"Could not locate data file: {rel_path}")
