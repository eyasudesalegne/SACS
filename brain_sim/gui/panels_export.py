"""Export panel.

The GUI's export flow is intentionally composable:
- analytics results are saved via brain_sim.analytics_io.save_analytics
- plots are exported via the plotting module (if matplotlib installed)
This panel primarily triggers these actions and displays status.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget, QFileDialog, QTextEdit, QCheckBox


class ExportPanel(QWidget):
    export_bundle_clicked = pyqtSignal(object)  # dict with out_dir Path and options

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        root = QVBoxLayout()
        self.setLayout(root)

        root.addWidget(QLabel("Export a research report bundle for the current run or loaded result."))

        lbl = QLabel("Research-only schematic simulator. Outputs are unitless proxies for hypothesis exploration; not clinically validated, not diagnostic, not medical advice.")
        lbl.setWordWrap(True)
        lbl.setProperty('warning', True)
        root.addWidget(lbl)

        self.chk_ack = QCheckBox('I understand this is research-only and not clinically validated')
        root.addWidget(self.chk_ack)

        row = QHBoxLayout()
        self.lbl_out = QLabel("Output: choose folder")
        self.btn_choose = QPushButton("Browse…")
        row.addWidget(self.lbl_out, 1)
        row.addWidget(self.btn_choose)
        root.addLayout(row)

        self.btn_export = QPushButton("Export research bundle")
        self.btn_export.setProperty("primary", True)
        self.btn_export.setEnabled(False)
        root.addWidget(self.btn_export)

        self.txt_status = QTextEdit()
        self.txt_status.setReadOnly(True)
        self.txt_status.setMinimumHeight(200)
        root.addWidget(self.txt_status, 1)

        self._out_dir: Optional[Path] = None
        self.btn_choose.clicked.connect(self._choose)
        self.chk_ack.stateChanged.connect(lambda _=None: self.btn_export.setEnabled(bool(self._out_dir is not None and self.chk_ack.isChecked())))
        self.btn_export.clicked.connect(self._emit)

    def set_status(self, text: str) -> None:
        self.txt_status.setPlainText(text)

    def _choose(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Choose export output directory", str(Path.cwd()))
        if d:
            self._out_dir = Path(d).resolve()
            self.lbl_out.setText(f"Output: {self._out_dir}")
            self.btn_export.setEnabled(bool(self.chk_ack.isChecked()))

    def _emit(self) -> None:
        if self._out_dir is None:
            return
        self.export_bundle_clicked.emit({"out_dir": self._out_dir, "non_clinical_notice_acknowledged": bool(self.chk_ack.isChecked())})
