from __future__ import annotations

import json
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .logger import logger


@dataclass
class RunWarning:
    time_utc: str
    subsystem: str
    message: str
    exception_type: str = ""
    traceback: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "time_utc": self.time_utc,
            "subsystem": self.subsystem,
            "message": self.message,
            "exception_type": self.exception_type,
            "traceback": self.traceback,
        }


class RunWarningRecorder:
    """Collect non-fatal warnings that should be persisted with a run."""

    def __init__(self):
        self._items: List[RunWarning] = []

    def add(self, subsystem: str, message: str) -> None:
        self._items.append(
            RunWarning(
                time_utc=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                subsystem=str(subsystem),
                message=str(message),
            )
        )

    def add_exception(self, subsystem: str, message: str, exc: BaseException) -> None:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        self._items.append(
            RunWarning(
                time_utc=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                subsystem=str(subsystem),
                message=str(message),
                exception_type=type(exc).__name__,
                traceback=tb,
            )
        )

    def items(self) -> List[RunWarning]:
        return list(self._items)

    def write(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        p = out / "run_warnings.json"
        payload = {
            "schema_version": 1,
            "warnings": [w.to_dict() for w in self._items],
        }
        p.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return p


def record_warning(
    recorder: Optional[RunWarningRecorder],
    subsystem: str,
    message: str,
    exc: Optional[BaseException] = None,
) -> None:
    """Record warning to logger and optional recorder."""

    if exc is None:
        logger.warning("%s: %s", subsystem, message)
        if recorder is not None:
            recorder.add(subsystem, message)
    else:
        logger.exception("%s: %s", subsystem, message, exc_info=exc)
        if recorder is not None:
            recorder.add_exception(subsystem, message, exc)
