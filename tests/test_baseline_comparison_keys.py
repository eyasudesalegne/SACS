from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from brain_sim.science.compare import compare_baseline


def test_baseline_comparison_writes_expected_keys(tmp_path: Path) -> None:
    # Minimal synthetic records
    t = np.linspace(0.0, 1.0, 50)
    anxiety = np.clip(0.3 + 0.1 * t, 0.0, 1.0)
    amy = 20.0 + 2.0 * t
    pfc = 18.0 + 1.5 * t
    np.savez(tmp_path / "records.npz", t=t, anxiety_index=anxiety, amy_rate_hz=amy, pfc_rate_hz=pfc)

    out_path = compare_baseline(tmp_path, seed=0)
    obj = json.loads(out_path.read_text(encoding="utf-8"))

    assert obj["schema_version"] == 1
    assert "created_utc" in obj
    assert obj["baseline"]["name"] == "ar1_fit"
    assert "signals" in obj
    assert "anxiety_index" in obj["signals"]
    assert "main" in obj["signals"]["anxiety_index"]
