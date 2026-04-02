import json
from pathlib import Path

import numpy as np
import pytest

from brain_sim.io.safe_np import safe_npz_save
from brain_sim.analytics import run_analytics


def test_safe_npz_rejects_object_arrays(tmp_path: Path):
    p = tmp_path / "bad.npz"
    with pytest.raises(ValueError):
        safe_npz_save(p, region_names=np.array(["A", "B"], dtype=object))


def test_validation_written_even_if_metric_skipped(tmp_path: Path):
    run_dir = tmp_path / "run_x"
    records = {"t": np.linspace(0, 1, 5)}
    summary = run_analytics(run_dir, records=records, spikes=None, config={}, analyses=["basic_summary"])

    vpath = run_dir / "analytics_validation.json"
    assert vpath.exists()
    data = json.loads(vpath.read_text(encoding="utf-8"))
    assert "analyses" in data and "basic_summary" in data["analyses"]
    assert summary.validation_path is not None


def test_smoke_analytics_writes_report(tmp_path: Path):
    run_dir = tmp_path / "run_smoke"
    t = np.linspace(0, 1, 11)
    records = {"t": t, "anxiety_index": np.sin(2 * np.pi * t)}
    summary = run_analytics(run_dir, records=records, spikes=None, config={})
    assert (run_dir / "analysis_basic_summary.json").exists()
    assert (run_dir / "analytics_validation.json").exists()
    assert summary.ok is True
