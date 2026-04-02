import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PyQt5 = pytest.importorskip("PyQt5")
from PyQt5.QtWidgets import QApplication, QWidget  # noqa: E402

from brain_sim.gui3 import MainWindow  # noqa: E402


def _get_app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_guided_tour_start_advance_stop():
    _get_app()
    w = MainWindow()
    w.show()

    from brain_sim.gui.onboarding.tour import start_tour, stop_tour, is_running

    start_tour(w)
    assert is_running()

    callout = w.findChild(QWidget, "tour_callout")
    assert callout is not None

    # Click next twice, back once; should not raise.
    callout.btn_next.click()
    callout.btn_next.click()
    callout.btn_back.click()

    stop_tour()
    assert not is_running()

    w.close()
