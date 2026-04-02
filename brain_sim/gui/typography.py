"""Typography helpers for the Research GUI.

Goal: consistent, professional typography across panels while staying
compatible with system fonts and Qt scaling on Windows.

Usage:
- Set a widget's dynamic property: widget.setProperty("role", "h1"|"h2"|"caption"|"mono")
- Call apply_typography(widget) after construction (or when theme changes).
"""

from __future__ import annotations

from PyQt5.QtGui import QFont, QFontDatabase
from PyQt5.QtWidgets import QApplication, QLabel, QPlainTextEdit, QTextEdit, QWidget


ROLE_SCALE = {
    "h1": 1.25,      # panel titles
    "h2": 1.10,      # section headers
    "nav_title": 1.02,
    "caption": 0.92, # helper/caption text
}


def _base_font() -> QFont:
    app = QApplication.instance()
    if app is None:
        return QFont()
    return QFont(app.font())


def _apply_role_font(w: QWidget) -> None:
    role = (w.property("role") or "").strip().lower()
    if not role:
        return

    f = QFont(_base_font())
    if role == "mono":
        f = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        w.setFont(f)
        return

    scale = ROLE_SCALE.get(role)
    if scale is None:
        return

    # Use point sizes for predictable behavior across platforms/DPI.
    pt = f.pointSizeF()
    if pt <= 0:
        pt = float(f.pointSize() or 11)
    f.setPointSizeF(max(7.0, pt * float(scale)))

    if role in {"h1", "h2", "nav_title"}:
        f.setBold(True)

    w.setFont(f)


def apply_typography(root: QWidget) -> None:
    """Apply role-based fonts under root."""
    _apply_role_font(root)
    for child in root.findChildren(QWidget):
        _apply_role_font(child)


def infer_role(w: QWidget) -> str:
    """Infer a typography role from widget metadata.

    Panels can explicitly set w.setProperty("role", ...) or use objectName
    prefixes (e.g., title_*, hdr_*, help_*, mono_*).
    """
    role = (w.property("role") or "").strip().lower()
    if role:
        return role

    name = (w.objectName() or "").strip().lower()
    if name.startswith("title_") or name.endswith("_title"):
        return "h1"
    if name.startswith("hdr_") or name.startswith("header_") or name.endswith("_header"):
        return "h2"
    if name.startswith("help_") or name.startswith("caption_") or name.endswith("_caption"):
        return "caption"
    if name.startswith("mono_") or "json" in name or "log" in name or "path" in name:
        return "mono"

    if isinstance(w, (QPlainTextEdit, QTextEdit)):
        return "mono"
    if isinstance(w, QLabel):
        if (w.property("kind") or "").strip().lower() in {"hint", "helper"}:
            return "caption"
    return ""


def apply_typography_recursive(root: QWidget) -> None:
    """Apply typography roles under root.

    This variant also infers missing roles based on objectName and widget type.
    Call after panel creation and after theme/font changes.
    """
    for w in [root] + root.findChildren(QWidget):
        role = infer_role(w)
        if role and not (w.property("role") or "").strip():
            w.setProperty("role", role)
        _apply_role_font(w)
