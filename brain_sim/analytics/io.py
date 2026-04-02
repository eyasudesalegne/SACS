from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

from brain_sim.io.safe_np import safe_npz_save

Json = Dict[str, Any]


def safe_json_save(path: str | Path, obj: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    return p


def safe_npz_save_wrapper(path: str | Path, **arrays: np.ndarray) -> Path:
    """Compatibility wrapper: save numeric/string arrays only (no object dtype)."""
    return safe_npz_save(path, **arrays)
