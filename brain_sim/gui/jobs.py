"""Background job manager.

The GUI must never freeze. This module provides a small wrapper around the
existing worker utilities to standardize:
- job naming
- progress and logging routing
- cancellation

It intentionally stays lightweight (no external dependencies).
"""

from __future__ import annotations

from dataclasses import dataclass

from PyQt5.QtCore import QObject, pyqtSignal

from .workers import FunctionWorker, TaskManager


class JobSignals(QObject):
    started = pyqtSignal(str)
    progress = pyqtSignal(str, int, str)  # job_id, percent, message
    log = pyqtSignal(str, str, str)  # job_id, message, level
    finished = pyqtSignal(str)
    result = pyqtSignal(str, object)
    error = pyqtSignal(str, str, str)  # job_id, message, traceback
    cancelled = pyqtSignal(str)


@dataclass
class Job:
    job_id: str
    worker: FunctionWorker


class JobManager:
    """A thin manager over :class:`~brain_sim.gui.workers.TaskManager`."""

    def __init__(self, *, max_threads: int = 4):
        self._tm = TaskManager(max_threads=max_threads)
        self.signals = JobSignals()

    def start(self, job_id: str, fn, *, name: str | None = None) -> Job:
        w = FunctionWorker(fn, name=name or job_id)
        w.signals.started.connect(lambda: self.signals.started.emit(job_id))
        w.signals.progress.connect(lambda p, m: self.signals.progress.emit(job_id, int(p), str(m)))
        w.signals.log.connect(lambda m, lvl: self.signals.log.emit(job_id, str(m), str(lvl)))
        w.signals.result.connect(lambda r: self.signals.result.emit(job_id, r))
        w.signals.error.connect(lambda m, tb: self.signals.error.emit(job_id, m, tb))
        w.signals.finished.connect(lambda: self.signals.finished.emit(job_id))
        w.signals.cancelled.connect(lambda: self.signals.cancelled.emit(job_id))
        self._tm.start(w)
        return Job(job_id=job_id, worker=w)

    def cancel(self, job_id: str) -> None:
        self._tm.cancel(job_id)

    def is_running(self, job_id: str) -> bool:
        return self._tm.is_running(job_id)
