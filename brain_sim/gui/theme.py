"""Theme system for the Research GUI.

Requirements supported here:
- Light / Dark / High Contrast themes
- Font size scaling (10–16pt typical)
- Optional density: compact vs spacious (padding/row height)
- Semantic button styles via dynamic properties:
    primary=true, success=true, danger=true, secondary=true

This module is GUI-only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import sys

from PyQt5.QtGui import QFont, QFontDatabase


@dataclass(frozen=True)
class ThemeTokens:
    accent: str
    accent_hover: str
    success: str
    success_hover: str
    danger: str
    danger_hover: str
    border: str
    bg: str
    panel: str
    text: str
    muted: str
    panel_hover: str
    disabled_bg: str
    disabled_text: str


_THEMES: Dict[str, ThemeTokens] = {
    "light": ThemeTokens(
        accent="#2563eb",
        accent_hover="#1d4ed8",
        success="#16a34a",
        success_hover="#15803d",
        danger="#dc2626",
        danger_hover="#b91c1c",
        border="#d0d7de",
        bg="#ffffff",
        panel="#f6f8fa",
        text="#111827",
        muted="#6b7280",
        panel_hover="#eef2ff",
        disabled_bg="#f3f4f6",
        disabled_text="#9ca3af",
    ),
    "dark": ThemeTokens(
        accent="#60a5fa",
        accent_hover="#3b82f6",
        success="#22c55e",
        success_hover="#16a34a",
        danger="#f87171",
        danger_hover="#ef4444",
        border="#374151",
        bg="#0b1220",
        panel="#111827",
        text="#e5e7eb",
        muted="#9ca3af",
        panel_hover="#1f2937",
        disabled_bg="#0f172a",
        disabled_text="#6b7280",
    ),
    "high_contrast": ThemeTokens(
        accent="#00a3ff",
        accent_hover="#0077cc",
        success="#00c853",
        success_hover="#009624",
        danger="#ff1744",
        danger_hover="#d50000",
        border="#ffffff",
        bg="#000000",
        panel="#0a0a0a",
        text="#ffffff",
        muted="#d1d5db",
        panel_hover="#111111",
        disabled_bg="#111111",
        disabled_text="#9ca3af",
    ),
}


def _qss(t: ThemeTokens, *, density: str) -> str:
    pad = "4px 6px" if density == "compact" else "10px 14px"
    item_pad = "6px 8px" if density == "compact" else "12px 12px"
    radius = "8px" if density == "compact" else "14px"
    group_pad = "6px" if density == "compact" else "12px"

    # NOTE: Keep QSS conservative for Windows/Anaconda Qt builds.
    # A few widget min-heights reduce text clipping during window resizes on Windows.
    ctrl_h = "26px" if density == "compact" else "36px"
    btn_h = "28px" if density == "compact" else "40px"

    return f"""
    QWidget {{
        color: {t.text};
        background: {t.bg};
    }}

    /* Menus (File / Tools / Help) */
    QMenuBar {{
        background: {t.bg};
        color: {t.text};
        border-bottom: 1px solid {t.border};
    }}
    QMenuBar::item {{
        background: transparent;
        padding: 6px 10px;
        margin: 0px 2px;
        border-radius: {radius};
        color: {t.text};
    }}
    QMenuBar::item:selected {{
        background: {t.panel_hover};
    }}
    QMenu {{
        background: {t.panel};
        color: {t.text};
        border: 1px solid {t.border};
        padding: 6px;
    }}
    QMenu::item {{
        padding: 6px 12px;
        border-radius: {radius};
        color: {t.text};
    }}
    QMenu::item:selected {{
        background: rgba(37, 99, 235, 46);
    }}
    QMenu::separator {{
        height: 1px;
        background: {t.border};
        margin: 6px 2px;
    }}

    QMainWindow::separator {{
        background: {t.border};
        width: 1px;
        height: 1px;
    }}

    QGroupBox {{
        border: 1px solid {t.border};
        border-radius: {radius};
        margin-top: 10px;
        padding: {group_pad};
        background: {t.bg};
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 10px;
        padding: 0 6px;
        color: {t.muted};
        font-weight: bold;
    }}

    QListWidget {{
        background: {t.panel};
        border: 1px solid {t.border};
        border-radius: {radius};
        padding: 6px;
    }}
    QListWidget::item {{
        padding: {item_pad};
        border-radius: {radius};
    }}
    QListWidget::item:selected {{
        background: {t.accent};
        color: #ffffff;
        font-weight: 600;
    }}
    QListWidget::item:selected:!active {{
        background: {t.accent_hover};
        color: #ffffff;
    }}
    QListWidget::item:disabled {{
        background: {t.disabled_bg};
        color: {t.disabled_text};
    }}
    QListWidget::item:hover {{
        background: {t.panel_hover};
    }}

    QTabWidget::pane {{
        border: 1px solid {t.border};
        border-radius: {radius};
        top: -1px;
    }}
    QTabBar::tab {{
        background: {t.panel};
        border: 1px solid {t.border};
        border-bottom: none;
        padding: {pad};
        min-width: 140px;
        border-top-left-radius: {radius};
        border-top-right-radius: {radius};
        margin-right: 4px;
    }}
    QTabBar::tab:hover {{
        background: {t.panel_hover};
    }}
    QTabBar::tab:selected {{
        background: rgba(37, 99, 235, 36);
        border-color: {t.accent};
        font-weight: bold;
    }}

    QPushButton {{
        border: 1px solid {t.border};
        border-radius: {radius};
        padding: {pad};
        background: {t.panel};
        min-height: {btn_h};
    }}
    QPushButton:hover {{
        background: {t.panel_hover};
    }}
    QPushButton:pressed {{
        background: rgba(37, 99, 235, 46);
    }}
    QPushButton:disabled {{
        color: {t.disabled_text};
        background: {t.disabled_bg};
    }}

    /* Tool buttons (hamburger / small icon buttons) */
    QToolButton {{
        border: 1px solid {t.border};
        border-radius: {radius};
        padding: 6px;
        background: {t.panel};
        color: {t.text};
        min-height: {btn_h};
    }}
    QToolButton:hover {{
        background: {t.panel_hover};
    }}
    QToolButton:pressed {{
        background: rgba(37, 99, 235, 46);
    }}
    QToolButton:disabled {{
        color: {t.disabled_text};
        background: {t.disabled_bg};
    }}

    QPushButton[primary="true"] {{
        background: {t.accent};
        border-color: {t.accent};
        color: white;
        font-weight: bold;
    }}
    QPushButton[primary="true"]:hover {{
        background: {t.accent_hover};
        border-color: {t.accent_hover};
    }}

    QPushButton[success="true"] {{
        background: {t.success};
        border-color: {t.success};
        color: white;
        font-weight: bold;
    }}
    QPushButton[success="true"]:hover {{
        background: {t.success_hover};
        border-color: {t.success_hover};
    }}

    QPushButton[danger="true"] {{
        background: {t.danger};
        border-color: {t.danger};
        color: #111827;
        font-weight: bold;
    }}
    QPushButton[danger="true"]:hover {{
        background: {t.danger_hover};
        border-color: {t.danger_hover};
        color: white;
    }}

    QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
        border: 1px solid {t.border};
        border-radius: {radius};
        padding: {pad};
        background: {t.bg};
        selection-background-color: rgba(37, 99, 235, 64);
    }}

    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
        min-height: {ctrl_h};
    }}

    /*
      Simulation page: keep form rows compact/stable.
      Some Windows Qt builds don't fully recompute QFormLayout row heights
      when global QSS increases min-height/padding, which can cause visual
      overlap of the editor widgets.
    */
    QWidget#simulation_panel QLineEdit,
    QWidget#simulation_panel QSpinBox,
    QWidget#simulation_panel QDoubleSpinBox,
    QWidget#simulation_panel QComboBox {{
        padding: 4px 6px;
        min-height: 26px;
    }}

    /* Tables (Runs, Validation) */
    QTableView, QTableWidget {{
        background: {t.bg};
        border: 1px solid {t.border};
        border-radius: {radius};
        gridline-color: {t.border};
        selection-background-color: rgba(37, 99, 235, 64);
        selection-color: {t.text};
        alternate-background-color: {t.panel};
    }}
    QTableView::item, QTableWidget::item {{
        padding: 6px;
        color: {t.text};
    }}
    QHeaderView::section {{
        background: {t.panel};
        color: {t.text};
        border: 1px solid {t.border};
        /* Extra vertical room prevents clipping when headers are bold on Windows/HiDPI */
        padding: 8px 10px;
        min-height: 32px;
        font-weight: bold;
    }}
    QTableCornerButton::section {{
        background: {t.panel};
        border: 1px solid {t.border};
    }}

    QProgressBar {{
        border: 1px solid {t.border};
        border-radius: {radius};
        text-align: center;
        height: 16px;
        background: {t.panel};
    }}
    QProgressBar::chunk {{
        border-radius: {radius};
        background: {t.accent};
    }}
    """


class ThemeManager:
    """Apply a global theme to a QApplication."""

    @staticmethod
    def _preferred_ui_font_family() -> str:
        """Return a professional, cross-platform UI font family if available.

        We prefer native UI fonts that ship with the OS and render well under
        Qt scaling, especially on Windows.
        """

        candidates: list[str]
        if sys.platform.startswith("win"):
            candidates = ["Segoe UI", "Arial"]
        elif sys.platform == "darwin":
            candidates = [".SF NS Text", "SF Pro Text", "Helvetica Neue", "Helvetica"]
        else:
            candidates = ["Noto Sans", "DejaVu Sans", "Liberation Sans", "Sans Serif"]

        available = set(QFontDatabase().families())
        for c in candidates:
            if c in available:
                return c
        return ""  # fall back to Qt/system default

    def apply(self, app, *, theme: str = "light", font_pt: int = 13, density: str = "spacious") -> None:
        tname = (theme or "light").strip().lower()
        tokens = _THEMES.get(tname, _THEMES["light"])
        density = (density or "spacious").strip().lower()
        if density not in {"compact", "spacious"}:
            density = "spacious"

        # Clamp font size to a safe range.
        try:
            font_pt = int(font_pt)
        except Exception:
            font_pt = 13
        font_pt = max(8, min(font_pt, 20))

        font = QFont(app.font())  # start from system default
        font.setPointSize(font_pt)
        fam = self._preferred_ui_font_family()
        if fam:
            font.setFamily(fam)
        app.setFont(font)

        # Apply the stylesheet.
        #
        # IMPORTANT (Windows/Qt): changing QSS can modify widget sizeHints
        # (e.g., min-heights/padding). Some layouts (notably QFormLayout)
        # may keep stale geometry until widgets are repolished and layouts
        # invalidated. Without this, controls can visually overlap after a
        # density/theme switch.
        app.setStyleSheet(_qss(tokens, density=density))

        # Force a relayout/repolish across existing widgets (best-effort).
        try:
            for w in app.allWidgets():
                try:
                    st = w.style()
                    st.unpolish(w)
                    st.polish(w)
                except Exception:
                    pass
                try:
                    w.updateGeometry()
                except Exception:
                    pass
                try:
                    lay = w.layout()
                    if lay is not None:
                        lay.invalidate()
                        lay.activate()
                except Exception:
                    pass
        except Exception:
            pass


# Backwards-compatible helper
def apply_app_theme(app, theme_name: str = "light") -> None:
    """Legacy API: apply the theme without density/font controls."""
    ThemeManager().apply(app, theme=theme_name, font_pt=13, density="spacious")
