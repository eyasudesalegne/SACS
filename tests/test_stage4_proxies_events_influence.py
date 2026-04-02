import json
from pathlib import Path

import numpy as np

from brain_sim.analytics import run_analytics


def test_proxy_indices_writes_artifacts(tmp_path: Path):
    run_dir = tmp_path / "run_proxy"
    t = np.linspace(0, 2, 21)
    records = {
        "t": t,
        "amy_rate_hz": 5 + 0.1 * np.sin(t),
        "bnst_rate_hz": 4 + 0.1 * np.cos(t),
        "pfc_rate_hz": 6 + 0.2 * np.sin(2 * t),
        "control_efficacy": np.linspace(0.2, 0.8, t.size),
        "anxiety_index": np.linspace(0.8, 0.2, t.size),
        "arousal": np.sin(t) + 1.0,
        "threat_sensitivity": np.cos(t) + 1.0,
    }
    summary = run_analytics(run_dir, records=records, spikes=None, config={}, analyses=["proxy_indices"])
    assert (run_dir / "proxy_scores.json").exists()
    assert (run_dir / "proxy_timeseries.npz").exists()
    data = json.loads((run_dir / "proxy_scores.json").read_text(encoding="utf-8"))
    assert data["status"] in ("ok", "skipped")
    assert summary.ok is True


def test_event_analysis_skips_without_spikes(tmp_path: Path):
    run_dir = tmp_path / "run_events_skip"
    t = np.linspace(0, 1, 11)
    records = {"t": t, "anxiety_index": np.sin(2 * np.pi * t)}
    summary = run_analytics(run_dir, records=records, spikes=None, config={}, analyses=["event_analysis"])
    assert (run_dir / "event_analysis.json").exists()
    rep = json.loads((run_dir / "event_analysis.json").read_text(encoding="utf-8"))
    assert rep["status"] == "skipped"
    assert summary.ok is True


def test_event_analysis_runs_with_spikes(tmp_path: Path):
    run_dir = tmp_path / "run_events_ok"
    t = np.linspace(0, 1, 11)
    records = {"t": t}
    # Make synthetic spikes: cluster in bursts
    spike_t = np.concatenate([0.2 + 0.001 * np.arange(10), 0.7 + 0.001 * np.arange(8)])
    spikes = np.column_stack([spike_t, np.zeros_like(spike_t)])
    summary = run_analytics(run_dir, records=records, spikes=spikes, config={}, analyses=["event_analysis"])
    rep = json.loads((run_dir / "event_analysis.json").read_text(encoding="utf-8"))
    assert rep["status"] in ("ok", "skipped")
    assert summary.ok is True


def test_directed_influence_constant_signals_no_crash(tmp_path: Path):
    run_dir = tmp_path / "run_infl"
    t = np.linspace(0, 2, 101)
    records = {
        "t": t,
        "x": np.ones_like(t),
        "y": np.ones_like(t) * 2.0,
        "z": np.sin(t),
    }
    summary = run_analytics(run_dir, records=records, spikes=None, config={}, analyses=["directed_influence"])
    assert (run_dir / "directed_influence.json").exists()
    assert (run_dir / "directed_influence_matrices.npz").exists()
    rep = json.loads((run_dir / "directed_influence.json").read_text(encoding="utf-8"))
    assert rep["status"] in ("ok", "skipped")
    assert summary.ok is True
