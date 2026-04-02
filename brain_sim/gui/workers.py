"""Worker utilities for non-blocking GUI tasks.

This module provides a small, production-friendly task abstraction built on
PyQt's QThreadPool/QRunnable. It supports:
- cooperative cancellation
- progress reporting
- structured logging
- capturing exceptions with tracebacks

The GUI uses these workers for analytics runs, run-directory loading, and
export tasks. Simulation stepping uses a dedicated QThread in sim_runner.py.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import traceback
from typing import Any, Callable, Optional

from PyQt5.QtCore import QObject, QRunnable, QThreadPool, pyqtSignal
import threading


class WorkerSignals(QObject):
    """Signals emitted by :class:`FunctionWorker`."""

    started = pyqtSignal()
    progress = pyqtSignal(int, str)  # percent, message
    log = pyqtSignal(str, str)  # message, level
    result = pyqtSignal(object)
    error = pyqtSignal(str, str)  # message, traceback
    finished = pyqtSignal()
    cancelled = pyqtSignal()


@dataclass
class WorkerContext:
    """Context passed into worker functions.

    Worker functions can accept this object to report progress/logs and check
    cancellation without importing any Qt objects.
    """

    cancel_event: threading.Event
    progress_cb: Callable[[int, str], None]
    log_cb: Callable[[str, str], None]

    def check_cancelled(self) -> None:
        """Raise CancelledError if cancellation was requested."""
        if self.cancel_event.is_set():
            raise CancelledError("Cancelled by user")

    def progress(self, percent: int, message: str = "") -> None:
        self.progress_cb(int(max(0, min(100, percent))), str(message))

    def log(self, message: str, level: str = "INFO") -> None:
        self.log_cb(message, level)


class CancelledError(RuntimeError):
    """Raised inside a worker when the user cancels the task."""


class FunctionWorker(QRunnable):
    """Run a function in the global QThreadPool with cooperative cancellation.

    The callable may optionally accept a single positional argument
    :class:`WorkerContext`. This keeps business logic decoupled from Qt types.
    """

    def __init__(self, fn: Callable[..., Any], *, name: str = "task", args: tuple = (), kwargs: Optional[dict] = None):
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs or {}
        self.name = name
        self.signals = WorkerSignals()
        self.cancel_event = threading.Event()
        self.setAutoDelete(True)

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:  # pragma: no cover (Qt thread)
        self.signals.started.emit()

        def _progress(p: int, msg: str = "") -> None:
            self.signals.progress.emit(int(p), str(msg))

        def _log(msg: str, level: str = "INFO") -> None:
            self.signals.log.emit(str(msg), str(level))

        ctx = WorkerContext(self.cancel_event, _progress, _log)

        # Determine whether the callable accepts a WorkerContext without calling it.
        # IMPORTANT: Do not "probe call" with ctx and catch TypeError, because that
        # would also catch TypeError raised *inside* the function body (masking the
        # original error and potentially retrying with the wrong signature).
        wants_ctx = False
        try:
            sig = inspect.signature(self.fn)
            try:
                sig.bind_partial(ctx, *self.args, **self.kwargs)
                wants_ctx = True
            except TypeError:
                wants_ctx = False
        except (TypeError, ValueError):
            # Some callables may not have an inspectable signature; fall back to
            # conservative behavior.
            wants_ctx = True

        try:
            if wants_ctx:
                res = self.fn(ctx, *self.args, **self.kwargs)  # type: ignore[misc]
            else:
                res = self.fn(*self.args, **self.kwargs)
            if self.cancel_event.is_set():
                self.signals.cancelled.emit()
            else:
                self.signals.result.emit(res)
        except CancelledError:
            self.signals.cancelled.emit()
        except Exception as e:  # noqa: BLE001
            self.signals.error.emit(f"{self.name} failed: {e}", traceback.format_exc())
        finally:
            self.signals.finished.emit()


class TaskManager:
    """Small helper around QThreadPool to keep a reference to running tasks."""

    def __init__(self, max_threads: int = 4):
        self.pool = QThreadPool.globalInstance()
        self.pool.setMaxThreadCount(max_threads)
        self._running: dict[str, FunctionWorker] = {}

    def start(self, worker: FunctionWorker) -> None:
        self._running[worker.name] = worker
        worker.signals.finished.connect(lambda: self._running.pop(worker.name, None))
        self.pool.start(worker)

    def cancel(self, name: str) -> None:
        w = self._running.get(name)
        if w:
            w.cancel()

    def is_running(self, name: str) -> bool:
        return name in self._running
