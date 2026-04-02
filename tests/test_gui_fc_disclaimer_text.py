import os

import pytest


def test_gui_fc_disclaimer_text_present():
    """Regression: UI must always show 'not causal' warning for FC views."""

    PyQt5 = pytest.importorskip("PyQt5")  # noqa: N806
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PyQt5.QtWidgets import QApplication  # type: ignore

    from brain_sim.gui.network_3d import Network3DWidget

    app = QApplication.instance() or QApplication([])
    w = Network3DWidget()
    app.processEvents()
    txt = (getattr(w, "lbl_warning", None).text() or "").lower()
    assert "not causal" in txt
    assert "functional connectivity" in txt
    w.close()
    app.processEvents()
