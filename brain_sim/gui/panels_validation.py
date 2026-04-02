"""Validation panel (S10).

Shows `validation_report.json` for the currently selected run and allows
re-running validation checks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from PyQt5.QtWidgets import QHeaderView


class ValidationPanel(QWidget):
    """Display validation report and per-check statuses."""

    validation_requested = pyqtSignal(object)  # Path

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._run_dir: Optional[Path] = None

        root = QVBoxLayout()
        self.setLayout(root)

        top = QHBoxLayout()
        self.lbl_title = QLabel("Validation")
        self.lbl_status = QLabel("No run loaded.")
        self.btn_run = QPushButton("Run validation")
        self.btn_run.setEnabled(False)
        top.addWidget(self.lbl_title)
        top.addStretch(1)
        top.addWidget(self.lbl_status)
        top.addWidget(self.btn_run)
        root.addLayout(top)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Check", "Status", "Value", "Message"])
        self.table.verticalHeader().setVisible(False)
        self.table.setWordWrap(True)
        self.table.setAlternatingRowColors(True)
        try:
            hh = self.table.horizontalHeader()
            hh.setStretchLastSection(True)
            hh.setSectionResizeMode(QHeaderView.Interactive)
        except Exception:
            pass
        root.addWidget(self.table, 1)

        # Scientific checks (Phase 4)
        sci_hdr = QHBoxLayout()
        self.lbl_sci = QLabel("Scientific sanity")
        self.lbl_sci_status = QLabel("")
        sci_hdr.addWidget(self.lbl_sci)
        sci_hdr.addStretch(1)
        sci_hdr.addWidget(self.lbl_sci_status)
        root.addLayout(sci_hdr)

        self.table_sci = QTableWidget(0, 4)
        self.table_sci.setHorizontalHeaderLabels(["Check", "Status", "Value", "Message"])
        self.table_sci.verticalHeader().setVisible(False)
        self.table_sci.setWordWrap(True)
        self.table_sci.setAlternatingRowColors(True)
        try:
            hh2 = self.table_sci.horizontalHeader()
            hh2.setStretchLastSection(True)
            hh2.setSectionResizeMode(QHeaderView.Interactive)
        except Exception:
            pass
        root.addWidget(self.table_sci, 1)

        lbl_raw = QLabel("Raw report")
        lbl_raw.setToolTip("Format: JSON")
        root.addWidget(lbl_raw)
        self.txt_raw = QTextEdit()
        self.txt_raw.setReadOnly(True)
        self.txt_raw.setMinimumHeight(160)
        root.addWidget(self.txt_raw, 0)

        self.btn_run.clicked.connect(self._emit_validate)

    def load_run(self, run_dir: Optional[Path]) -> None:
        self._run_dir = Path(run_dir).resolve() if run_dir else None
        self.btn_run.setEnabled(bool(self._run_dir))
        self._refresh()

    def _emit_validate(self) -> None:
        if not self._run_dir:
            return
        self.validation_requested.emit(self._run_dir)

    def _refresh(self) -> None:
        self.table.setRowCount(0)
        if hasattr(self, 'table_sci'):
            self.table_sci.setRowCount(0)
        self.txt_raw.setPlainText("")
        if not self._run_dir:
            self.lbl_status.setText("No run loaded.")
            if hasattr(self, "lbl_sci_status"):
                self.lbl_sci_status.setText("")
            return

        p = self._run_dir / "validation_report.json"
        if not p.exists():
            self.lbl_status.setText("No validation report found.")
            if hasattr(self, "lbl_sci_status"):
                self.lbl_sci_status.setText("")
            return

        try:
            report = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            self.lbl_status.setText("Could not read the validation report.")
            return

        overall = str(report.get("overall_status", "")).upper() or "UNKNOWN"
        self.lbl_status.setText(f"Overall: {overall}")
        sci_overall = str(report.get("scientific_overall_status", "")).upper() or str((report.get("scientific") or {}).get("overall_status","")).upper() or "UNKNOWN"
        if hasattr(self, "lbl_sci_status"):
            self.lbl_sci_status.setText(f"Scientific: {sci_overall}")

        checks = report.get("checks", []) or []
        self.table.setRowCount(len(checks))
        for i, c in enumerate(checks):
            cid = str(c.get("id", ""))
            st = str(c.get("status", ""))
            val = c.get("value")
            msg = str(c.get("message", ""))
            self.table.setItem(i, 0, QTableWidgetItem(cid))
            self.table.setItem(i, 1, QTableWidgetItem(st))
            self.table.setItem(i, 2, QTableWidgetItem(json.dumps(val, ensure_ascii=False) if val is not None else ""))
            self.table.setItem(i, 3, QTableWidgetItem(msg))

        # Populate scientific checks separately
        sci = report.get('scientific') or {}
        sci_checks = sci.get('checks', []) or []
        if hasattr(self, 'table_sci'):
            self.table_sci.setRowCount(len(sci_checks))
            for j, c in enumerate(sci_checks):
                cid = str(c.get('id', ''))
                st = str(c.get('status', ''))
                val = c.get('value')
                msg = str(c.get('message', ''))
                self.table_sci.setItem(j, 0, QTableWidgetItem(cid))
                self.table_sci.setItem(j, 1, QTableWidgetItem(st))
                self.table_sci.setItem(j, 2, QTableWidgetItem(json.dumps(val, ensure_ascii=False) if val is not None else ''))
                self.table_sci.setItem(j, 3, QTableWidgetItem(msg))
            self.table_sci.resizeColumnsToContents()
        self.table.resizeColumnsToContents()
        self.txt_raw.setPlainText(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))

    def reload_report(self) -> None:
        """Public method: refresh view after validation finishes."""
        self._refresh()