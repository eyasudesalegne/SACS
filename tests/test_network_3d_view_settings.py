import os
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


def test_brainnetwork3dview_can_refresh_without_ui():
    app = _get_qapp()
    from brain_sim.gui.network_3d_view import BrainNetwork3DView

    view = BrainNetwork3DView(build_ui=False)

    # Safe even with no plotter/vdata (early return path).
    view._refresh_scene()

    # Queued refresh should also be safe.
    view.request_refresh("test")
    app.processEvents()


def test_brainnetwork3dview_settings_setters_are_safe_headless():
    _get_qapp()
    from brain_sim.gui.network_3d_view import BrainNetwork3DView

    view = BrainNetwork3DView(build_ui=False)
    view.set_show_labels(False)
    assert view.settings().show_labels is False

    view.set_mode("hybrid")
    assert view.settings().mode == "hybrid"

    view.set_connectivity("structural_w")
    assert view.settings().connectivity == "structural_w"

    # Group A setters
    view.set_show_direction(True)
    assert view.settings().show_direction is True

    view.set_color_by_sign(False)
    assert view.settings().color_by_sign is False


    # Group C setters
    view.set_node_color_mode("zscore")
    assert view.settings().node_color_mode == "zscore"

    view.set_edge_color_mode("effective")
    assert view.settings().edge_color_mode == "effective"

    view.set_show_only_changed_edges(True)
    assert view.settings().show_only_changed_edges is True

    view.set_delta_eps(0.01)
    assert abs(view.settings().delta_eps - 0.01) < 1e-9

    # Reference can be cleared safely (headless)
    view.set_reference_run_dir(None)
    assert view.settings().reference_run_dir is None

    view.set_edge_type_filters(structural=False, delta=True)
    assert view.settings().show_edge_type_structural is False
    assert view.settings().show_edge_type_delta is True
