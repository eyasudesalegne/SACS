"""Guided tour (onboarding) for the desktop GUI.

This module is intentionally conservative for Windows/Qt stability:

- No custom painting, QPainterPath spotlights, compositing modes, or translucent
  "hole cutouts" (these can trigger GPU/Qt driver crashes that appear as
  silent exits).
- The tour is implemented as a small, modeless QDialog plus a temporary
  highlight on the target widget using a simple border style.
- All step navigation is exception-safe. Missing widgets do not crash the app;
  the step is shown without a target and can be skipped.

Public entrypoint:
    start_tour(main_window)

The tour never raises uncaught exceptions; failures are logged and surfaced via
a QMessageBox (best-effort).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Dict, Any, Tuple

import logging

from PyQt5.QtCore import QObject, QPoint, QTimer, Qt, QRect
from PyQt5.QtWidgets import (
    QApplication,
    QDialog,
    QLabel,
    QPushButton,
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
    QMessageBox,
    QTabWidget,
    QStackedWidget,
    QScrollArea,
)

log = logging.getLogger(__name__)


# ---------- Step model ----------

TargetFn = Callable[[QObject], Optional[QWidget]]
NavigateFn = Callable[[QObject], None]


@dataclass(frozen=True)
class TourStep:
    id: str
    title: str
    body: str
    target: Optional[TargetFn] = None
    navigate: Optional[NavigateFn] = None
    # Optional short "hint" shown under the body.
    hint: str = ""


# ---------- Highlighter (safe) ----------

class _Highlighter:
    """Applies a temporary, reversible border highlight to a widget.

    Uses QWidget styleSheet only (no painting). Stores previous styleSheet and
    restores it on clear().
    """

    def __init__(self) -> None:
        self._prev: Dict[int, str] = {}
        self._current: Optional[QWidget] = None

    def clear(self) -> None:
        try:
            if self._current is not None:
                wid = int(self._current.winId())
                prev = self._prev.pop(wid, None)
                if prev is not None:
                    self._current.setStyleSheet(prev)
                self._current = None
        except Exception:
            log.exception("Highlighter.clear failed")

    def apply(self, w: QWidget) -> None:
        self.clear()
        try:
            wid = int(w.winId())
            self._prev[wid] = w.styleSheet() or ""
            # Append a minimal border; avoid overwriting existing styles entirely.
            border_css = (
                "\n/* tour_highlight */\n"
                "border: 2px solid rgba(0, 120, 215, 200);\n"
                "border-radius: 6px;\n"
            )
            w.setStyleSheet((self._prev[wid] + border_css).strip())
            self._current = w
        except Exception:
            log.exception("Highlighter.apply failed")
            self._current = None


# ---------- Tour dialog ----------

class TourDialog(QDialog):
    def __init__(self, parent: QWidget, steps: List[TourStep], state: QObject) -> None:
        super().__init__(parent)
        self.setWindowTitle("Guided tour")
        # Modeless, stays on top of the app window.
        self.setWindowModality(Qt.NonModal)
        self.setWindowFlags(self.windowFlags() | Qt.Tool)

        self._steps = steps
        self._state = state
        self._i = 0
        self._hl = _Highlighter()

        # Typography: use the application's base font (ThemeManager sets a
        # platform-appropriate family such as Segoe UI on Windows).
        try:
            self.setFont(parent.font() if parent is not None else QApplication.instance().font())
        except Exception:
            pass

        # UI
        self._lbl_title = QLabel(self)
        self._lbl_title.setTextInteractionFlags(Qt.TextSelectableByMouse)
        try:
            f = self._lbl_title.font()
            f.setBold(True)
            # Bump one point for hierarchy.
            pt = f.pointSizeF() if f.pointSizeF() > 0 else float(f.pointSize() or 11)
            f.setPointSizeF(pt + 1.0)
            self._lbl_title.setFont(f)
        except Exception:
            pass

        self._lbl_body = QLabel(self)
        self._lbl_body.setWordWrap(True)
        self._lbl_body.setTextInteractionFlags(Qt.TextSelectableByMouse)

        self._lbl_hint = QLabel(self)
        self._lbl_hint.setWordWrap(True)
        self._lbl_hint.setTextInteractionFlags(Qt.TextSelectableByMouse)
        # Use palette colors so the hint remains readable in dark/high-contrast themes.
        self._lbl_hint.setStyleSheet("color: palette(mid);")

        self._btn_back = QPushButton("Back", self)
        self._btn_next = QPushButton("Next", self)
        self._btn_close = QPushButton("Close", self)

        self._btn_back.clicked.connect(self._on_back)
        self._btn_next.clicked.connect(self._on_next)
        self._btn_close.clicked.connect(self._on_close)

        row = QHBoxLayout()
        row.addWidget(self._btn_back)
        row.addWidget(self._btn_next)
        row.addStretch(1)
        row.addWidget(self._btn_close)

        layout = QVBoxLayout()
        layout.addWidget(self._lbl_title)
        layout.addWidget(self._lbl_body)
        layout.addWidget(self._lbl_hint)
        layout.addLayout(row)
        self.setLayout(layout)

        self.resize(420, 220)
        self._apply_step()

    def closeEvent(self, ev) -> None:  # type: ignore[override]
        self._hl.clear()
        return super().closeEvent(ev)

    # ---- step control ----

    def _on_back(self) -> None:
        if self._i > 0:
            self._i -= 1
            self._apply_step()

    def _on_next(self) -> None:
        if self._i < len(self._steps) - 1:
            self._i += 1
            self._apply_step()
        else:
            self._on_close()

    def _on_close(self) -> None:
        self._hl.clear()
        self.close()

    def _apply_step(self) -> None:
        step = self._steps[self._i]
        self._lbl_title.setText(f"{self._i+1}/{len(self._steps)} — {step.title}")
        self._lbl_body.setText(step.body)
        self._lbl_hint.setText(step.hint or "")
        self._btn_back.setEnabled(self._i > 0)
        self._btn_next.setText("Finish" if self._i == len(self._steps) - 1 else "Next")

        # Navigate + resolve target after the event loop ticks (safer with complex UIs).
        def do_resolve() -> None:
            self._hl.clear()
            try:
                if step.navigate:
                    step.navigate(self._state)
            except Exception:
                log.exception("Tour step navigate failed: %s", step.id)

            target = None
            try:
                if step.target:
                    target = step.target(self._state)
            except Exception:
                log.exception("Tour step target resolver failed: %s", step.id)
                target = None

            if target is not None and isinstance(target, QWidget) and target.isVisible():
                # Guard: ignore near-zero sized widgets.
                try:
                    if target.width() < 4 or target.height() < 4:
                        target = None
                except Exception:
                    target = None

            if target is not None:
                self._hl.apply(target)
                self._position_near(target)
                _ensure_visible(target)
            else:
                # Center on parent if no target.
                self._center_on_parent()

        QTimer.singleShot(0, do_resolve)

    def _center_on_parent(self) -> None:
        try:
            p = self.parentWidget()
            if p is None:
                return
            pg = p.frameGeometry()
            dg = self.frameGeometry()
            x = pg.center().x() - dg.width() // 2
            y = pg.center().y() - dg.height() // 2
            self.move(_clamp_to_screen(QPoint(x, y), dg.size()))
        except Exception:
            log.exception("TourDialog._center_on_parent failed")

    def _position_near(self, w: QWidget) -> None:
        try:
            g = w.rect()
            top_left = w.mapToGlobal(g.topLeft())
            bottom_left = w.mapToGlobal(g.bottomLeft())
            # Prefer below-right placement; clamp to screen.
            x = bottom_left.x() + 8
            y = bottom_left.y() + 8
            dg = self.frameGeometry()
            self.move(_clamp_to_screen(QPoint(x, y), dg.size()))
        except Exception:
            log.exception("TourDialog._position_near failed")
            self._center_on_parent()


# ---------- Helpers ----------

def _screen_geometry() -> QRect:
    scr = QApplication.primaryScreen()
    if scr is None:
        return QRect(0, 0, 1920, 1080)
    return scr.availableGeometry()

def _clamp_to_screen(p: QPoint, size) -> QPoint:
    sg = _screen_geometry()
    x = max(sg.left(), min(p.x(), sg.right() - size.width()))
    y = max(sg.top(), min(p.y(), sg.bottom() - size.height()))
    return QPoint(x, y)

def _ensure_visible(w: QWidget) -> None:
    """Try to reveal w if it is inside tabs/stacked widgets/scroll areas."""
    try:
        # Tabs / stacked widgets: walk up and activate containing page.
        p = w.parentWidget()
        child = w
        while p is not None:
            if isinstance(p, QTabWidget):
                idx = p.indexOf(child)
                if idx >= 0:
                    p.setCurrentIndex(idx)
            elif isinstance(p, QStackedWidget):
                idx = p.indexOf(child)
                if idx >= 0:
                    p.setCurrentIndex(idx)
            elif isinstance(p, QScrollArea):
                # ensureVisible expects coords in content widget; approximate using center.
                center = w.rect().center()
                pos = w.mapTo(p.widget(), center) if p.widget() is not None else None
                if pos is not None:
                    p.ensureVisible(pos.x(), pos.y(), 32, 32)
            child = p
            p = p.parentWidget()
    except Exception:
        log.exception("_ensure_visible failed")


# ---------- Step definitions (minimal + resilient) ----------

def _find_child_by_attr(state: QObject, *attrs: str) -> Optional[QWidget]:
    """Try a few common attributes from MainWindow without assuming exact structure."""
    for a in attrs:
        try:
            w = getattr(state, a, None)
            if isinstance(w, QWidget):
                return w
        except Exception:
            continue
    return None

def _find_nav_button(state: QObject, text_contains: str) -> Optional[QWidget]:
    """Find a QPushButton/QToolButton by text, if present."""
    try:
        mw = state  # type: ignore
        # brute-force over all children widgets; safe and rare.
        for w in mw.findChildren(QWidget):
            try:
                t = getattr(w, "text", None)
                if callable(t):
                    s = t()
                    if s and text_contains.lower() in s.lower():
                        return w
            except Exception:
                continue
    except Exception:
        pass
    return None

def _steps_for_mainwindow(mw: QObject) -> List[TourStep]:
    return [
        TourStep(
            id="welcome",
            title="Welcome",
            body=(
                "This tour points out the main panels used for running the schematic simulator "
                "and inspecting run outputs. All metrics are unitless proxies for hypothesis exploration."
            ),
            hint="Use Next/Back to navigate. Close ends the tour at any time.",
        ),
        TourStep(
            id="run_controls",
            title="Run controls",
            body="Configure the simulation (duration, dt, seed) and start a run. Runs are saved with manifests and warnings.",
            target=lambda s: _find_child_by_attr(s, "panel_run", "run_panel", "panel_sim"),
            navigate=None,
            hint="If this panel is not visible, the tour will continue without a highlight.",
        ),
        TourStep(
            id="analytics",
            title="Analytics",
            body="Load a run directory and compute plots/summaries from saved artifacts.",
            target=lambda s: _find_child_by_attr(s, "panel_analytics", "analytics_panel"),
            hint="Analytics are deterministic for a fixed run directory.",
        ),
        TourStep(
            id="export",
            title="Export bundles",
            body="Export a self-contained bundle for sharing (includes metadata and non-clinical notice acknowledgement).",
            target=lambda s: _find_child_by_attr(s, "panel_export", "export_panel"),
        ),
        TourStep(
            id="finish",
            title="Finish",
            body="End of tour. You can rerun the tour from the Help menu at any time.",
        ),
    ]


# ---------- Public entrypoint ----------

_dialog_ref: Optional[TourDialog] = None

def start_tour(main_window: QObject) -> None:
    """Start the guided tour.

    This function is intentionally best-effort and should never crash the app.
    """
    global _dialog_ref
    try:
        if _dialog_ref is not None:
            try:
                _dialog_ref.close()
            except Exception:
                pass
            _dialog_ref = None

        mw_widget = main_window if isinstance(main_window, QWidget) else None
        if mw_widget is None:
            raise TypeError("start_tour expects a QWidget main window")

        steps = _steps_for_mainwindow(main_window)
        dlg = TourDialog(parent=mw_widget, steps=steps, state=main_window)
        _dialog_ref = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
    except Exception:
        log.exception("Failed to start guided tour")
        try:
            QMessageBox.warning(
                main_window if isinstance(main_window, QWidget) else None,
                "Guided tour unavailable",
                "The guided tour could not be started. The application can continue normally.\n\n"
                "See logs for details.",
            )
        except Exception:
            pass
