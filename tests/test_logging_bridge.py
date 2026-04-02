import logging


def test_install_gui_logging_idempotent():
    try:
        from PyQt5.QtWidgets import QApplication
    except Exception:
        return

    # Ensure a Qt app exists for signals.
    app = QApplication.instance() or QApplication([])
    from brain_sim.gui.logging_bridge import install_gui_logging, QtLogHandler

    def sink(_line: str):
        pass

    root = logging.getLogger()
    # Clean any old handlers from previous tests.
    for h in list(root.handlers):
        if isinstance(h, QtLogHandler):
            root.removeHandler(h)

    install_gui_logging(append_line=sink, capture_std_streams=False)
    install_gui_logging(append_line=sink, capture_std_streams=False)

    qt_handlers = [h for h in root.handlers if isinstance(h, QtLogHandler)]
    assert len(qt_handlers) == 1

    # Prevent unused variable warning; keep app alive through test.
    assert app is not None
