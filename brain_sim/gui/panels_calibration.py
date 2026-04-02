"""Calibration panel.

This panel presents calibration targets and fit summaries in a reviewer-friendly
layout. Raw JSON is available behind a toggle.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from PyQt5.QtCore import QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .design_tokens import SPACING
from .text_utils import artifact_details, artifact_title, humanize_key
from .typography import apply_typography_recursive
from .ui_strings import UIStrings


class CalibrationPanel(QWidget):
    """View calibration targets and run bounded fitting."""

    generate_targets_requested = pyqtSignal(object)  # Path
    run_fit_requested = pyqtSignal(object)  # Path

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._run_dir: Optional[Path] = None

        root = QVBoxLayout(self)
        root.setContentsMargins(SPACING.md, SPACING.md, SPACING.md, SPACING.md)
        root.setSpacing(SPACING.md)

        # Title row
        top = QHBoxLayout()
        top.setSpacing(SPACING.sm)
        self.lbl_title = QLabel(UIStrings.CAL_TITLE)
        self.lbl_title.setObjectName("title_calibration")
        self.lbl_status = QLabel(UIStrings.NO_RUN_LOADED)
        self.lbl_status.setProperty("kind", "hint")
        self.lbl_status.setObjectName("help_calibration_status")
        self.btn_targets = QPushButton(UIStrings.CAL_BTN_GENERATE_TARGETS)
        self.btn_fit = QPushButton(UIStrings.CAL_BTN_RUN_FIT)
        self.btn_targets.setEnabled(False)
        self.btn_fit.setEnabled(False)
        top.addWidget(self.lbl_title)
        top.addStretch(1)
        top.addWidget(self.lbl_status)
        top.addWidget(self.btn_targets)
        top.addWidget(self.btn_fit)
        root.addLayout(top)

        self.lbl_disclaimer = QLabel(UIStrings.CAL_DISCLAIMER)
        self.lbl_disclaimer.setWordWrap(True)
        self.lbl_disclaimer.setObjectName("help_calibration_disclaimer")
        self.lbl_disclaimer.setProperty("kind", "hint")
        root.addWidget(self.lbl_disclaimer)

        # Targets summary
        hdr_targets = QLabel(UIStrings.CAL_TARGETS_HEADER)
        hdr_targets.setObjectName("hdr_cal_targets")
        root.addWidget(hdr_targets)

        self.table_targets = QTableWidget(0, 4)
        self.table_targets.setHorizontalHeaderLabels(["Target", "Value", "Unit", "Tolerance"])
        self.table_targets.setMinimumHeight(170)
        self.table_targets.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table_targets.setSelectionBehavior(QTableWidget.SelectRows)
        self.table_targets.setSelectionMode(QTableWidget.SingleSelection)
        self.table_targets.horizontalHeader().setStretchLastSection(True)
        root.addWidget(self.table_targets, 0)

        # Targets status + raw JSON toggle
        row = QHBoxLayout()
        row.setSpacing(SPACING.sm)
        self.lbl_targets_chip = QLabel(UIStrings.CAL_STATUS_MISSING)
        self.lbl_targets_chip.setProperty("kind", "hint")
        self.lbl_targets_chip.setObjectName("help_cal_targets_chip")
        self.chk_raw = QCheckBox(UIStrings.CAL_BTN_VIEW_RAW)
        row.addWidget(self.lbl_targets_chip)
        row.addStretch(1)
        row.addWidget(self.chk_raw)
        root.addLayout(row)

        self.txt_targets_raw = QTextEdit()
        self.txt_targets_raw.setReadOnly(True)
        self.txt_targets_raw.setObjectName("mono_cal_targets_raw")
        self.txt_targets_raw.setVisible(False)
        self.txt_targets_raw.setMinimumHeight(160)
        root.addWidget(self.txt_targets_raw, 0)

        # Fit report summary
        hdr_fit = QLabel(UIStrings.CAL_FIT_HEADER)
        hdr_fit.setObjectName("hdr_cal_fit")
        hdr_fit.setToolTip(artifact_details("weight_fit_report.json"))
        root.addWidget(hdr_fit)

        self.txt_fit = QTextEdit()
        self.txt_fit.setReadOnly(True)
        self.txt_fit.setObjectName("mono_cal_fit")
        self.txt_fit.setMinimumHeight(120)
        root.addWidget(self.txt_fit, 1)

        # Artifacts row
        hdr_art = QLabel(UIStrings.CAL_ARTIFACTS_HEADER)
        hdr_art.setObjectName("hdr_cal_artifacts")
        root.addWidget(hdr_art)
        art = QHBoxLayout()
        art.setSpacing(SPACING.sm)
        self.btn_open_targets = QPushButton(UIStrings.CAL_BTN_OPEN_TARGETS)
        self.btn_copy_path = QPushButton(UIStrings.CAL_BTN_COPY_PATH)
        self.btn_reveal = QPushButton(UIStrings.CAL_BTN_REVEAL)
        self.btn_open_targets.setEnabled(False)
        self.btn_copy_path.setEnabled(False)
        self.btn_reveal.setEnabled(False)
        art.addWidget(self.btn_open_targets)
        art.addWidget(self.btn_copy_path)
        art.addWidget(self.btn_reveal)
        art.addStretch(1)
        root.addLayout(art)

        self.btn_targets.clicked.connect(self._emit_targets)
        self.btn_fit.clicked.connect(self._emit_fit)
        self.chk_raw.toggled.connect(self.txt_targets_raw.setVisible)
        self.btn_open_targets.clicked.connect(self._open_targets)
        self.btn_copy_path.clicked.connect(self._copy_targets_path)
        self.btn_reveal.clicked.connect(self._reveal_targets)

        apply_typography_recursive(self)

    # ---------- Public API ----------
    def load_run(self, run_dir: Optional[Path]) -> None:
        self._run_dir = Path(run_dir).resolve() if run_dir else None
        self.btn_targets.setEnabled(bool(self._run_dir))
        self.btn_fit.setEnabled(bool(self._run_dir))
        self.reload_reports()

    # ---------- Actions ----------
    def _emit_targets(self) -> None:
        if self._run_dir:
            self.generate_targets_requested.emit(self._run_dir)

    def _emit_fit(self) -> None:
        if self._run_dir:
            self.run_fit_requested.emit(self._run_dir)

    def _targets_path(self) -> Optional[Path]:
        if not self._run_dir:
            return None
        return self._run_dir / "calibration_targets.json"

    def _open_targets(self) -> None:
        p = self._targets_path()
        if not p or not p.exists():
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

    def _copy_targets_path(self) -> None:
        p = self._targets_path()
        if not p:
            return
        from PyQt5.QtWidgets import QApplication

        cb = QApplication.clipboard()
        cb.setText(str(p))

    def _reveal_targets(self) -> None:
        p = self._targets_path()
        if not p:
            return
        try:
            # Windows Explorer reveal
            if os.name == "nt":
                os.startfile(str(p.parent))  # type: ignore[attr-defined]
            else:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(p.parent)))
        except Exception:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(p.parent)))

    # ---------- Rendering ----------
    def _set_targets_table(self, targets: List[Dict[str, Any]]) -> None:
        self.table_targets.setRowCount(0)
        for t in targets:
            name = t.get("name") or t.get("target_id") or t.get("id") or ""
            name = humanize_key(str(name))
            value = t.get("value", t.get("target", ""))
            unit = t.get("unit", "")
            tol = t.get("tolerance", t.get("tol", ""))
            r = self.table_targets.rowCount()
            self.table_targets.insertRow(r)
            for c, v in enumerate([name, value, unit, tol]):
                item = QTableWidgetItem(str(v))
                self.table_targets.setItem(r, c, item)

    def reload_reports(self) -> None:
        self.table_targets.setRowCount(0)
        self.txt_targets_raw.setPlainText("")
        self.txt_fit.setPlainText("")
        self.lbl_targets_chip.setText(UIStrings.CAL_STATUS_MISSING)
        self.btn_open_targets.setEnabled(False)
        self.btn_copy_path.setEnabled(False)
        self.btn_reveal.setEnabled(False)

        if not self._run_dir:
            self.lbl_status.setText(UIStrings.NO_RUN_LOADED)
            return

        self.lbl_status.setText(f"Run: {self._run_dir.name}")

        p_targets = self._run_dir / "calibration_targets.json"
        p_fit = self._run_dir / "weight_fit_report.json"

        if p_targets.exists():
            try:
                obj = json.loads(p_targets.read_text(encoding="utf-8"))
                self.txt_targets_raw.setPlainText(json.dumps(obj, indent=2, sort_keys=True))
                # Try common shapes
                targets = obj.get("targets") if isinstance(obj, dict) else None
                if isinstance(targets, list):
                    self._set_targets_table(targets)
                else:
                    # Fall back to a simple dict summary
                    if isinstance(obj, dict):
                        flat = []
                        for k, v in list(obj.items())[:25]:
                            flat.append({"name": k, "value": v, "unit": "", "tolerance": ""})
                        self._set_targets_table(flat)
                self.lbl_targets_chip.setText(UIStrings.CAL_STATUS_LOADED)
                self.btn_open_targets.setEnabled(True)
                self.btn_copy_path.setEnabled(True)
                self.btn_reveal.setEnabled(True)
                self.btn_open_targets.setToolTip(artifact_title(p_targets))
            except Exception:
                self.txt_targets_raw.setPlainText("Could not read the targets file.")

        if p_fit.exists():
            try:
                rep = json.loads(p_fit.read_text(encoding="utf-8"))
                best_loss = rep.get("objective", {}).get("best_loss", None)
                components = rep.get("objective", {}).get("components", []) or []
                lines = []
                lines.append(f"Best loss: {best_loss}")
                for c in components[:8]:
                    tid = humanize_key(str(c.get("target_id", "")))
                    lines.append(
                        f"- {tid}: target={c.get('target')} pred={c.get('predicted')} residual={c.get('residual')}"
                    )
                self.txt_fit.setPlainText("\n".join(lines))
            except Exception:
                self.txt_fit.setPlainText("Could not read the fit report.")

        apply_typography_recursive(self)
