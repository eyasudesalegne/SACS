import os
import time

import pytest


def test_function_worker_runs_and_emits_result():
    """Worker should run off the main thread and emit result (headless)."""
    pytest.importorskip("PyQt5")

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtWidgets import QApplication  # type: ignore

    from brain_sim.gui.workers import FunctionWorker, TaskManager

    app = QApplication.instance() or QApplication([])

    tm = TaskManager(max_threads=2)
    got = {"value": None, "done": False}

    def fn(ctx):
        ctx.log("hello")
        time.sleep(0.05)
        ctx.progress(100, "done")
        return 42

    w = FunctionWorker(fn, name="t1")
    w.signals.result.connect(lambda r: got.__setitem__("value", r))
    w.signals.finished.connect(lambda: got.__setitem__("done", True))
    tm.start(w)

    t0 = time.time()
    while not got["done"] and (time.time() - t0) < 2.0:
        app.processEvents()
        time.sleep(0.01)

    assert got["done"] is True
    assert got["value"] == 42
