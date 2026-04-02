import json
from pathlib import Path

import numpy as np

from brain_sim.analytics import run_analytics


def _synthetic_records(T: int = 512):
    t = np.linspace(0, 10, T)
    x1 = np.sin(2 * np.pi * 1.5 * t) + 0.05 * np.random.default_rng(0).standard_normal(T)
    x2 = np.cos(2 * np.pi * 1.5 * t + 0.3) + 0.05 * np.random.default_rng(1).standard_normal(T)
    return {"t": t, "node_a": x1, "node_b": x2}


def test_family_dynamics_schema(tmp_path: Path):
    run_dir = tmp_path / "run_dyn"
    records = _synthetic_records(400)
    summary = run_analytics(run_dir, records=records, spikes=None, config={}, analyses=["dynamics"])
    assert summary.ok is True
    report = json.loads((run_dir / "dynamics_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "ok"
    assert "autocorr" in report and "psd" in report and "changepoints" in report


def test_family_network_writes_safe_npz(tmp_path: Path):
    run_dir = tmp_path / "run_net"
    records = _synthetic_records(200)
    summary = run_analytics(run_dir, records=records, spikes=None, config={}, analyses=["network"])
    assert summary.ok is True
    assert (run_dir / "functional_connectivity_static.npz").exists()
    # ensure node_names stored as string array, not object
    import numpy as _np

    with _np.load(run_dir / "functional_connectivity_static.npz", allow_pickle=False) as z:
        assert z["node_names"].dtype.kind in ("U", "S")


def test_family_comparison_skips_without_context(tmp_path: Path):
    run_dir = tmp_path / "run_cmp_skip"
    records = _synthetic_records(128)
    summary = run_analytics(run_dir, records=records, spikes=None, config={}, analyses=["comparison_effects"])
    assert summary.ok is True
    # should not crash; validation should include comparison_effects
    v = json.loads((run_dir / "analytics_validation.json").read_text(encoding="utf-8"))
    assert "comparison_effects" in v.get("analyses", {})


def test_family_comparison_with_context_writes_reports(tmp_path: Path):
    run_dir = tmp_path / "run_cmp"
    base = _synthetic_records(256)
    cond = _synthetic_records(256)
    # introduce a condition offset
    cond["node_a"] = cond["node_a"] + 0.25
    summary = run_analytics(
        run_dir,
        records=_synthetic_records(256),
        spikes=None,
        config={},
        analyses=["comparison_effects"],
        context={"baseline_records": [base, base], "condition_records": [cond, cond]},
    )
    assert summary.ok is True
    assert (run_dir / "comparison_report.json").exists()
    assert (run_dir / "comparison_summary.md").exists()
