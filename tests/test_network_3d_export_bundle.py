import os
from pathlib import Path

import numpy as np
import pytest


QtWidgets = None
for mod in ("PyQt5.QtWidgets", "PySide6.QtWidgets"):
    try:
        QtWidgets = __import__(mod, fromlist=["QApplication"])
        break
    except Exception:
        QtWidgets = None

pytestmark = pytest.mark.skipif(QtWidgets is None, reason="Qt bindings (PyQt5/PySide6) not installed")


def _get_qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QApplication = getattr(QtWidgets, "QApplication")
    app = QApplication.instance()
    if app is None:
        app = QApplication(["brain_sim-tests"])
    return app


class _StubPlotter:
    """Minimal stub to satisfy screenshot export without VTK."""

    _PNG_1x1 = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\x0cIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01"
        b"\x0d\n\x2d\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
    )

    def screenshot(self, path: str):
        Path(path).write_bytes(self._PNG_1x1)


def test_export_figure_bundle_writes_expected_files(tmp_path: Path):
    _get_qapp()
    from brain_sim.gui.network_3d_view import BrainNetwork3DView
    from brain_sim.network_viz import NetworkVizData

    # Minimal synthetic region-level vdata
    v = NetworkVizData(
        spikes=np.zeros((0, 2), dtype=float),
        dt=0.001,
        duration=1.0,
        region_names=["A", "B"],
        region_global_offset=np.array([0, 10], dtype=np.int64),
        region_neuron_count=np.array([10, 10], dtype=np.int64),
        region_centroids=np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=float),
        region_adj_weight_mean=np.array([[0.0, 0.5], [-0.2, 0.0]], dtype=float),
        region_adj_delta_mean=np.zeros((2, 2), dtype=float),
        region_adj_edge_count=np.ones((2, 2), dtype=np.int64),
        region_adj_inhib_frac=np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float),
        metadata={"seed": 1},
    )

    view = BrainNetwork3DView(build_ui=False)
    view._vdata = v
    view._region_rates = np.zeros((1, 2), dtype=float)
    view._t_bins = np.array([0.0], dtype=float)
    view._plotter = _StubPlotter()

    out_dir = tmp_path / "bundle"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Internal helpers are stable enough for regression tests.
    view._capture_png(out_dir / "network_view.png")
    payload = view._build_export_payload("network_view.png")

    from brain_sim.gui.network_3d_view import _write_json

    _write_json(out_dir / "network_view.json", payload["network_view"])
    _write_json(out_dir / "legend.json", payload["legend"])
    _write_json(out_dir / "view_settings.json", payload["view_settings"])

    assert (out_dir / "network_view.png").exists()
    assert (out_dir / "network_view.json").exists()
    assert (out_dir / "legend.json").exists()
    assert (out_dir / "view_settings.json").exists()
