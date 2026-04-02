"""GUI logging dock.

Key features:
- live log console as a QDockWidget
- color-coded levels (INFO/WARN/ERROR)
- text search + level filters
- copy selected + export logs
- diagnostics export (env snapshot + last 2000 lines + state)

This integrates with :func:`brain_sim.gui.logging_bridge.install_gui_logging` by
providing an ``append(line: str)`` callback.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
from pathlib import Path
from typing import Iterable, List, Optional

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from .typography import apply_typography_recursive
from .dialogs import show_error, show_info


_LEVEL_RE = re.compile(r"\b(INFO|WARNING|WARN|ERROR|CRITICAL)\b", re.IGNORECASE)


def _guess_level(line: str) -> str:
    m = _LEVEL_RE.search(line or "")
    if not m:
        return "INFO"
    lvl = m.group(1).upper()
    if lvl == "WARN":
        return "WARNING"
    return lvl


class LogDock(QDockWidget):
    """A dockable, filterable log console."""

    def __init__(self, parent=None):
        super().__init__("Logs", parent)
        self.setObjectName("LogDock")
        self.setAllowedAreas(Qt.BottomDockWidgetArea | Qt.TopDockWidgetArea)

        self._entries: List[str] = []

        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(8, 8, 8, 8)
        self.setWidget(w)

        # Controls
        row = QHBoxLayout()
        row.addWidget(QLabel("Filter:"))
        self.in_search = QLineEdit()
        self.in_search.setPlaceholderText("Search logs…")
        row.addWidget(self.in_search, 1)

        self.chk_info = QCheckBox("INFO")
        self.chk_warn = QCheckBox("WARN")
        self.chk_err = QCheckBox("ERROR")
        for c in (self.chk_info, self.chk_warn, self.chk_err):
            c.setChecked(True)
            row.addWidget(c)

        self.btn_copy = QPushButton("Copy")
        self.btn_export = QPushButton("Export logs…")
        row.addWidget(self.btn_copy)
        row.addWidget(self.btn_export)
        root.addLayout(row)

        # Text
        self.txt = QPlainTextEdit()
        self.txt.setReadOnly(True)
        self.txt.setLineWrapMode(QPlainTextEdit.NoWrap)
        # A monospace font helps scanning; app theme sets global font size.
        self.txt.setProperty("role", "mono")
        apply_typography_recursive(self)
        root.addWidget(self.txt, 1)

        # Wiring
        self.in_search.textChanged.connect(lambda _: self._refresh())
        self.chk_info.toggled.connect(lambda _: self._refresh())
        self.chk_warn.toggled.connect(lambda _: self._refresh())
        self.chk_err.toggled.connect(lambda _: self._refresh())
        self.btn_copy.clicked.connect(self._copy_selected_or_all)
        self.btn_export.clicked.connect(self._export_dialog)

    # -------- public API --------

    def append(self, line: str, *, level: Optional[str] = None) -> None:
        """Append a line to the log buffer."""
        if not line:
            return
        ts = _dt.datetime.now().strftime("%H:%M:%S")
        lvl = (level or _guess_level(line)).upper()
        if lvl == "WARN":
            lvl = "WARNING"
        msg = f"{ts}  {lvl:<7}  {line}" if "  " not in line[:12] else line
        self._entries.append(msg)
        # Keep a bounded memory buffer.
        if len(self._entries) > 100_000:
            self._entries = self._entries[-50_000:]
        # Incremental update (fast) if passes filter; otherwise refresh later.
        if self._passes_filter(msg):
            self.txt.appendPlainText(msg)

    def tail(self, n: int = 2000) -> List[str]:
        return self._entries[-int(max(1, n)) :]

    def export_text(self, path: Path) -> None:
        path = Path(path)
        path.write_text("\n".join(self._entries), encoding="utf-8")

    def export_diagnostics_dialog(self, parent=None, *, extra_text: str = "") -> Optional[Path]:
        """Export a diagnostics JSON bundle.

        The caller may add extra text (e.g., traceback).
        """
        from .app import diagnostics_bundle_json, load_state  # local import

        p, _ = QFileDialog.getSaveFileName(parent, "Save diagnostics", str(Path.cwd() / "brainsim_diagnostics.json"), "JSON (*.json)")
        if not p:
            return None
        out = Path(p).resolve()
        state = load_state()
        out.write_text(diagnostics_bundle_json(state=state, logs=self.tail(2000), extra=extra_text), encoding="utf-8")
        return out

    # -------- internals --------

    def _level_enabled(self, lvl: str) -> bool:
        lvl = (lvl or "INFO").upper()
        if lvl in {"ERROR", "CRITICAL"}:
            return bool(self.chk_err.isChecked())
        if lvl in {"WARNING", "WARN"}:
            return bool(self.chk_warn.isChecked())
        return bool(self.chk_info.isChecked())

    def _passes_filter(self, line: str) -> bool:
        if not self._level_enabled(_guess_level(line)):
            return False
        q = (self.in_search.text() or "").strip().lower()
        if q and q not in line.lower():
            return False
        return True

    def _refresh(self) -> None:
        # Full refresh for filter changes.
        self.txt.blockSignals(True)
        self.txt.setPlainText("\n".join([e for e in self._entries if self._passes_filter(e)]))
        self.txt.blockSignals(False)
        # Keep cursor at end.
        c = self.txt.textCursor()
        c.movePosition(c.End)
        self.txt.setTextCursor(c)

    def _copy_selected_or_all(self) -> None:
        sel = self.txt.textCursor().selectedText()
        txt = sel if sel else self.txt.toPlainText()
        if not txt:
            return
        from PyQt5.QtWidgets import QApplication

        cb = QApplication.clipboard()
        cb.setText(txt)
        show_info(self, "Copied", "Log text copied to the clipboard.")

    def _export_dialog(self) -> None:
        p, _ = QFileDialog.getSaveFileName(self, "Export logs", str(Path.cwd() / "brain_sim_logs.txt"), "Text (*.txt)")
        if not p:
            return
        try:
            self.export_text(Path(p))
            show_info(self, "Exported", "Logs were exported.", details=str(p))
        except Exception as e:  # noqa: BLE001
            show_error(self, "Export failed", "Could not export logs.", details=str(e))
