"""Project logging utilities.

This module uses Python's standard `logging` package.

Goals:
  - library-friendly (users can plug their own handlers)
  - GUI-friendly (optional callback handler)
  - backward compatible with earlier code that used `logger.would_log()`
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from typing import Callable, Optional


def _level_from_env(default: str = "INFO") -> int:
    s = os.environ.get("BRAIN_SIM_LOGLEVEL", default).strip().upper()
    return getattr(logging, s, logging.INFO)


def get_std_logger() -> logging.Logger:
    """Return the underlying stdlib logger used by the project."""
    return logging.getLogger("brain_sim")


def configure_logging(level: Optional[int] = None) -> None:
    """Configure default handlers safely (works in GUI + PyInstaller windowed mode).

    - Avoid attaching StreamHandler to a None stdout/stderr (common in --windowed builds).
    - Stay library-friendly: only add default handlers if none exist.
    - Never let logging internals crash the app.
    """
    # In packaged apps, logging handler failures can spiral into recursion; disable that behavior.
    logging.raiseExceptions = False

    log = get_std_logger()
    if level is None:
        level = _level_from_env()

    if not log.handlers:
        stream = None
        # Prefer user-visible streams if available.
        for candidate in (getattr(sys, "stdout", None), getattr(sys, "stderr", None), getattr(sys, "__stdout__", None), getattr(sys, "__stderr__", None)):
            if candidate is not None and hasattr(candidate, "write"):
                stream = candidate
                break

        if stream is not None:
            h = logging.StreamHandler(stream=stream)
            h.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"))
            log.addHandler(h)
        else:
            # No safe stream (e.g., PyInstaller --windowed). Install a NullHandler so logging calls never crash.
            log.addHandler(logging.NullHandler())

        log.propagate = False

    log.setLevel(level)
class _GuiCallbackHandler(logging.Handler):
    def __init__(self, callback: Callable[[str], None]):
        super().__init__()
        self._callback = callback
        self._lock = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:  # pragma: no cover
        try:
            msg = self.format(record)
            with self._lock:
                self._callback(msg)
        except Exception:
            # Never let GUI logging crash the simulation.
            pass


class CompatLogger:
    """Compatibility wrapper used across the codebase.

    Provides `would_log()` and `set_gui_callback()` used by older code,
    while delegating all logging to stdlib logging.
    """

    def __init__(self):
        configure_logging()
        self._log = get_std_logger()
        self._gui_handler: Optional[_GuiCallbackHandler] = None

    def set_level(self, level: str) -> None:
        self._log.setLevel(getattr(logging, str(level).upper(), logging.INFO))

    def would_log(self, level: str) -> bool:
        return self._log.isEnabledFor(getattr(logging, str(level).upper(), logging.INFO))

    def set_gui_callback(self, callback: Optional[Callable[[str], None]]) -> None:
        # Remove prior handler
        if self._gui_handler is not None:
            try:
                self._log.removeHandler(self._gui_handler)
            except Exception:
                pass
            self._gui_handler = None

        if callback is None:
            return

        h = _GuiCallbackHandler(callback)
        h.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"))
        h.setLevel(self._log.level)
        self._log.addHandler(h)
        self._gui_handler = h

    # Delegates (mirror stdlib Logger signature)
    def debug(self, msg: str, *args, **kwargs) -> None:
        # Supports %-formatting and common kwargs (exc_info, stack_info, extra, etc.).
        self._log.debug(msg, *args, **kwargs)

    def info(self, msg: str, *args, **kwargs) -> None:
        self._log.info(msg, *args, **kwargs)

    def warning(self, msg: str, *args, **kwargs) -> None:
        self._log.warning(msg, *args, **kwargs)

    def error(self, msg: str, *args, **kwargs) -> None:
        self._log.error(msg, *args, **kwargs)

    def critical(self, msg: str, *args, **kwargs) -> None:
        self._log.critical(msg, *args, **kwargs)

    def exception(self, msg: str, *args, **kwargs) -> None:
        # Ensures exc_info=True by default, matching stdlib behavior.
        if "exc_info" not in kwargs:
            kwargs["exc_info"] = True
        self._log.error(msg, *args, **kwargs)


logger = CompatLogger()


# -------------------------
# Back-compat helpers used by the sim loop
# -------------------------

def log_simulation_step(step: int, total_steps: int) -> None:
    percent = (step / total_steps) * 100 if total_steps else 0
    logger.info(f"Simulation progress: Step {step}/{total_steps} ({percent:.1f}%)")


def log_region_added(region_name: str, neuron_count: int) -> None:
    logger.info(f"Region added: {region_name} with {neuron_count} neurons")


def log_synapse_created(src: str, tgt: str, weight: float, delay_ms: float) -> None:
    logger.debug(f"Synapse created: {src} → {tgt} | weight={weight:.3f}, delay={delay_ms:.2f} ms")


def log_neuromodulator_update(step: int, neuromod_state: dict) -> None:
    try:
        # avoid heavy imports; keep simple summary
        parts = []
        for k, v in neuromod_state.items():
            try:
                fv = float(v)  # type: ignore
            except Exception:
                continue
            parts.append(f"{k}={fv:.3f}")
        logger.info(f"Neuromodulator update at step {step}: " + ", ".join(parts))
    except Exception:
        logger.info(f"Neuromodulator update at step {step}")


def log_spike_count(step: int, spike_count: int) -> None:
    logger.info(f"Spikes at step {step}: {spike_count}")


def log_average_synaptic_weight(step: int, avg_weight: float) -> None:
    logger.info(f"[Step {step}] Average synaptic weight: {avg_weight:.4f}")
