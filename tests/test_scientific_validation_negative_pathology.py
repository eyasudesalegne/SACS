
from __future__ import annotations

import os
from pathlib import Path
import numpy as np

from brain_sim.science.scientific_validation import validate_scientific


def test_negative_pathology_triggers_fail(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    # Create pathological records: exploding rates + saturated anxiety
    t = np.linspace(0, 10, 100)
    anxiety = np.ones_like(t) * 0.99
    amy = np.ones_like(t) * 500.0
    pfc = np.ones_like(t) * 450.0
    records = {"t": t, "anxiety_index": anxiety, "amy_rate_hz": amy, "pfc_rate_hz": pfc}

    os.environ["BRAIN_SIM_DISABLE_NEGATIVE_PROBES"] = "1"
    try:
        rep = validate_scientific(run_dir, records=records)
        assert rep["overall_status"] == "fail"
        # Ensure pathology_current_run is FAIL
        pc = [c for c in rep["checks"] if c["id"] == "pathology_current_run"][0]
        assert pc["status"] == "fail"
    finally:
        os.environ.pop("BRAIN_SIM_DISABLE_NEGATIVE_PROBES", None)
