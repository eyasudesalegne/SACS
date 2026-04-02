"""Persistent application state.

This is intentionally small and JSON-serializable. The GUI writes it to a
user-writable location so that theme, last opened run, and last navigation
state can be restored on next launch.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class UiState:
    # Default to dark so the app looks consistent and professional on first launch.
    theme: str = "dark"  # light|dark|high_contrast
    # Keep defaults consistent across UiState and from_json().
    font_pt: int = 12  # 10..16 typical
    density: str = "spacious"  # compact|spacious
    nav_collapsed: bool = False
    last_page: int = 0
    last_analytics_tab: int = 0


@dataclass
class AppState:
    """Top-level persisted state."""

    ui: UiState = field(default_factory=UiState)
    runs_root: str = "runs"
    last_run_dir: Optional[str] = None
    last_export_dir: Optional[str] = None
    # Reserved for future versions
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(self, default=lambda o: o.__dict__, indent=2, ensure_ascii=False)

    @staticmethod
    def from_json(text: str) -> "AppState":
        d = json.loads(text or "{}")
        ui = d.get("ui") or {}
        return AppState(
            ui=UiState(
                theme=str(ui.get("theme", "dark")),
                font_pt=int(ui.get("font_pt", 12)),
                density=str(ui.get("density", "spacious")),
                nav_collapsed=bool(ui.get("nav_collapsed", False)),
                last_page=int(ui.get("last_page", 0)),
                last_analytics_tab=int(ui.get("last_analytics_tab", 0)),
            ),
            runs_root=str(d.get("runs_root", "runs")),
            last_run_dir=d.get("last_run_dir"),
            last_export_dir=d.get("last_export_dir"),
            extra=dict(d.get("extra") or {}),
        )
