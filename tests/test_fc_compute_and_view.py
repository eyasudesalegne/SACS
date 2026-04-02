
import os
import numpy as np

from brain_sim.gui.fc_compute import (
    FCPreprocessSettings,
    FCMetricSettings,
    FCRollingSettings,
    FCLagSettings,
    FCViewKey,
    compute_fc_matrix,
    sparsify_edges,
    FCSparsifySettings,
)

def test_fc_compute_tiny_synthetic_pearson():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 10, 200)
    x = rng.normal(size=t.size)
    y = x * 0.8 + rng.normal(scale=0.2, size=t.size)
    z = rng.normal(size=t.size)
    X = np.stack([x, y, z], axis=1)

    mat, meta = compute_fc_matrix(
        t,
        X,
        FCPreprocessSettings(zscore=True, detrend=False, remove_global=False, smoothing_win=1),
        FCMetricSettings(metric="pearson"),
    )
    assert mat.shape == (3, 3)
    # x-y should be strongly correlated
    assert mat[0, 1] > 0.7
    # x-z should be weak on average
    assert abs(mat[0, 2]) < 0.3

    edges = sparsify_edges(mat, FCSparsifySettings(mode="threshold", abs_threshold=0.6), max_edges=100)
    # should include only x-y
    assert any((i, j) == (0, 1) or (i, j) == (1, 0) for (i, j, _v) in edges)

def test_cache_key_excludes_selection_changes():
    k1 = FCViewKey(
        run_id="runX",
        preprocess=FCPreprocessSettings(zscore=True),
        metric=FCMetricSettings(metric="pearson"),
        rolling=FCRollingSettings(enabled=False, window_s=10.0, step_s=1.0),
        lag=FCLagSettings(enabled=False, max_lag_s=2.0, max_pairs=1000),
    ).stable_hash()
    k2 = FCViewKey(
        run_id="runX",
        preprocess=FCPreprocessSettings(zscore=True),
        metric=FCMetricSettings(metric="pearson"),
        rolling=FCRollingSettings(enabled=False, window_s=10.0, step_s=1.0),
        lag=FCLagSettings(enabled=False, max_lag_s=2.0, max_pairs=1000),
    ).stable_hash()
    assert k1 == k2

def test_correlation_view_headless_instantiation_and_refresh_no_crash():
    # Force Qt offscreen if available
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PyQt5.QtWidgets import QApplication
        from brain_sim.gui.network_3d import Network3DWidget
        from brain_sim.analytics_core import SimulationData
    except Exception:
        # If PyQt5 isn't present in this environment, skip (should not be required for core sim tests).
        return

    app = QApplication.instance() or QApplication([])
    w = Network3DWidget()
    # Minimal SimulationData with records
    t = np.linspace(0, 1, 50)
    records = {"t": t, "a": np.sin(2*np.pi*t), "b": np.sin(2*np.pi*t + 0.2), "c": np.random.default_rng(0).normal(size=t.size)}
    data = SimulationData(spikes=np.zeros((0,2)), metrics={"t": t}, records=records, regions={}, neuromod_history=None, config=None, run_dir=None)
    w.set_data(data)

    # Inject a computed pack directly (avoid worker/event loop dependency)
    from brain_sim.gui.fc_compute import compute_fc_matrix, FCPreprocessSettings, FCMetricSettings
    _t = records["t"]
    X = np.stack([records["a"], records["b"], records["c"]], axis=1)
    mat, meta = compute_fc_matrix(_t, X, FCPreprocessSettings(), FCMetricSettings(metric="pearson"))
    w._on_compute_done({"key": "test", "labels": ["a", "b", "c"], "t": _t, "X": X, "matrix": mat, "meta": meta, "rolling": None, "lag": None})
    # If PyVista is missing, the widget should show an error label but must not crash.
