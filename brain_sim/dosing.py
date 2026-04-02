"""Dose scheduling utilities (Set 12).

This module provides small, deterministic helpers to represent event-based dosing
in *physiology seconds* (not simulation seconds).

The intent is to keep dosing separate from PK/PD model details so pharmacology
treatments can share a common schedule representation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional


@dataclass(frozen=True)
class DoseEvent:
    """A single dose administration event.

    Attributes
    ----------
    time_phys_s:
        Administration time in physiology seconds.
    dose_amount:
        Dose amount in arbitrary mass units (treatment PK defines mapping).
    route:
        Optional metadata (e.g., "oral", "iv").
    """

    time_phys_s: float
    dose_amount: float
    route: Optional[str] = None


class DoseSchedule:
    """Ordered list of DoseEvent with a consumption cursor.

    Designed to be called each step with increasing time.
    """

    def __init__(self, events: Optional[Iterable[DoseEvent]] = None):
        ev: List[DoseEvent] = list(events or [])
        ev.sort(key=lambda e: float(e.time_phys_s))
        self._events: List[DoseEvent] = ev
        self._idx: int = 0

    @property
    def events(self) -> List[DoseEvent]:
        return list(self._events)

    def reset(self) -> None:
        self._idx = 0

    def get_dose_at_time(self, t_phys_s: float) -> float:
        """Return total dose amount administered at time t_phys_s.

        This consumes all events with time <= t_phys_s that have not been
        consumed yet. The schedule assumes monotonic time.
        """

        t_phys_s = float(t_phys_s)
        total = 0.0
        while self._idx < len(self._events) and float(self._events[self._idx].time_phys_s) <= t_phys_s:
            total += float(self._events[self._idx].dose_amount)
            self._idx += 1
        return total

    def peek_next_event_time(self) -> Optional[float]:
        if self._idx >= len(self._events):
            return None
        return float(self._events[self._idx].time_phys_s)
