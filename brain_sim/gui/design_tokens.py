"""Design tokens for consistent spacing and sizing.

Keep tokens minimal and platform-safe (Qt uses pixels for layouts).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Spacing:
    xs: int = 4
    sm: int = 8
    md: int = 12
    lg: int = 16


@dataclass(frozen=True)
class Sizing:
    control_h: int = 30
    radius: int = 10


SPACING = Spacing()
SIZING = Sizing()
