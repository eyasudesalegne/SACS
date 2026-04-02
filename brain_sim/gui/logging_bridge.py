"""Logging bridge for the GUI.

This module routes Python logging records (and optionally stdout/stderr) into a
Qt text widget. It keeps the rest of the codebase free of GUI dependencies.

We purposely rely on standard library :mod:`logging` so that simulation and
analytics modules can log normally (e.g., ``logging.getLogger(__name__)``).
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from typing import Optional

from PyQt5.QtCore import QObject, pyqtSignal


class _QtLogEmitter(QObject):
    """Qt signal emitter used by :class:`QtLogHandler`."""

    # Legacy/new signal names: some widgets connect to `.text`, others to `.message`.
    # Provide both to avoid silent log forwarding failures.
    message = pyqtSignal(str)
    text = pyqtSignal(str)


class QtLogHandler(logging.Handler):
    """A logging handler that forwards formatted log lines to a Qt callback."""

    def __init__(self, on_line) -> None:
        super().__init__()
        self._emitter = _QtLogEmitter()
        self._emitter.message.connect(on_line)
        self._emitter.text.connect(on_line)

    def emit(self, record: logging.LogRecord) -> None:  # noqa: D401
        try:
            msg = self.format(record)
        except Exception:
            msg = record.getMessage()
        # Thread-safe via Qt queued connection.
        self._emitter.message.emit(msg)
        self._emitter.text.emit(msg)


@dataclass
class StdStreamCapture:
    """A lightweight stdout/stderr capture that writes into the logging system."""

    logger_name: str = "brain_sim.stdout"
    level: int = logging.INFO
    _prev_out: Optional[object] = None
    _prev_err: Optional[object] = None

    def install(self) -> None:
        self._prev_out = sys.stdout
        self._prev_err = sys.stderr
        sys.stdout = _StreamToLogger(self.logger_name, self.level)
        sys.stderr = _StreamToLogger(self.logger_name, logging.ERROR)

    def uninstall(self) -> None:
        if self._prev_out is not None:
            sys.stdout = self._prev_out  # type: ignore[assignment]
        if self._prev_err is not None:
            sys.stderr = self._prev_err  # type: ignore[assignment]


class _StreamToLogger:
    """File-like object that redirects writes to a logger.

    Notes
    -----
    In PyInstaller ``--windowed`` builds, logging failures can trigger
    :meth:`logging.Handler.handleError`, which may write to ``sys.stderr``.
    If we redirect stderr back into logging without a guard, it can recurse.

    This adapter therefore:
      - coalesces partial lines
      - uses a thread-local reentrancy guard
      - never raises to callers
    """

    def __init__(self, logger_name: str, level: int) -> None:
        self._logger = logging.getLogger(logger_name)
        self._level = level
        self._buf = ""
        import threading as _threading
        self._local = _threading.local()

    def write(self, s: str) -> int:  # type: ignore[override]
        if not s:
            return 0
        # Prevent recursion: if logging ends up writing to stderr/stdout while we're already
        # processing a write, drop the nested write.
        if getattr(self._local, "busy", False):
            return len(s)

        self._local.busy = True
        try:
            # Coalesce partial lines.
            self._buf += s
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                line = line.rstrip()
                if not line:
                    continue
                lvl = self._level
                # Many libraries write deprecations to stderr; avoid surfacing them as hard errors.
                if "DeprecationWarning" in line or "PyVistaDeprecationWarning" in line:
                    lvl = logging.WARNING
                try:
                    self._logger.log(lvl, line)
                except Exception:
                    # Never let IO/handler issues crash the app.
                    pass
            return len(s)
        finally:
            self._local.busy = False

    def flush(self) -> None:  # noqa: D401
        if getattr(self._local, "busy", False):
            return
        self._local.busy = True
        try:
            tail = self._buf.strip()
            if tail:
                try:
                    self._logger.log(self._level, tail)
                except Exception:
                    pass
            self._buf = ""
        finally:
            self._local.busy = False



def install_gui_logging(
    *,
    append_line,
    level: int = logging.INFO,
    capture_std_streams: bool = True,
) -> StdStreamCapture:
    """Install logging → GUI bridge.

    - Adds a :class:`QtLogHandler` to the root logger
    - Optionally redirects stdout/stderr into the logging system

    Returns the stdout/stderr capture handle so callers can disable later.
    """

    logging.raiseExceptions = False

    root = logging.getLogger()
    # Ensure the root logger is permissive enough to forward INFO lines.
    root.setLevel(min(root.level or level, level))

    # Idempotency: avoid stacking multiple Qt handlers when the GUI is reloaded
    # (common during dev or when multiple windows are opened).
    for h in list(root.handlers):
        if isinstance(h, QtLogHandler):
            root.removeHandler(h)

    handler = QtLogHandler(append_line)
    handler.setLevel(level)
    handler.setFormatter(
        logging.Formatter("%(asctime)s  %(levelname)s  %(name)s: %(message)s", datefmt="%H:%M:%S")
    )
    root.addHandler(handler)

    capture = StdStreamCapture()
    if capture_std_streams:
        capture.install()

    # IMPORTANT: brain_sim uses a small CompatLogger (brain_sim.logger.logger)
    # that installs its own StreamHandler early during import.
    # On Windows/Qt, that handler often points at the *original* sys.stdout
    # (before we redirect it), so those log lines never reach the GUI.
    # We explicitly bridge that logger via its GUI callback hook.
    try:
        from brain_sim.logger import logger as compat_logger  # noqa: WPS433

        # Ensure thread-safe GUI updates: emit via a Qt signal.
        _compat_emitter = _QtLogEmitter()
        _compat_emitter.text.connect(append_line)

        def _to_gui(line: str) -> None:
            _compat_emitter.text.emit(line)

        compat_logger.set_gui_callback(_to_gui)
    except Exception:
        # If brain_sim.logger isn't available yet, root logging still works.
        pass
    return capture
