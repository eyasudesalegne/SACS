"""Compare/Aggregate panel."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
    QFileDialog,
    QTextEdit,
    QComboBox,
)

from brain_sim.analytics_config import AnalyticsConfig


class ComparePanel(QWidget):
    """Select multiple run directories and aggregate analytics."""

    aggregate_clicked = pyqtSignal(object)  # dict with run_dirs, config_path(optional), config(optional)
    overlay_requested = pyqtSignal(object)  # dict with run_dirs, metric

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        root = QVBoxLayout()
        self.setLayout(root)

        top = QHBoxLayout()
        self.btn_add = QPushButton("Add run folders…")
        self.btn_remove = QPushButton("Remove")
        self.btn_clear = QPushButton("Clear list")
        top.addWidget(self.btn_add)
        top.addWidget(self.btn_remove)
        top.addWidget(self.btn_clear)
        top.addStretch(1)
        root.addLayout(top)

        self.list_runs = QListWidget()
        root.addWidget(self.list_runs, 1)

        plot_row = QHBoxLayout()
        plot_row.addWidget(QLabel("Overlay plot:"))
        self.combo_metric = QComboBox()
        # Researcher-friendly labels in the UI; stable internal keys are stored as userData.
        overlay_choices = [
            ("Anxiety index", "anxiety_index"),
            ("Amygdala rate (Hz)", "amy_rate_hz"),
            ("mPFC rate (Hz)", "pfc_rate_hz"),
        ]
        for label, key in overlay_choices:
            self.combo_metric.addItem(label, key)
        self.combo_metric.setToolTip(
            "Select a time series to overlay across runs. The internal key is preserved in configs and reports."
        )
        self.btn_plot = QPushButton("Plot overlay")
        plot_row.addWidget(self.combo_metric)
        plot_row.addWidget(self.btn_plot)
        plot_row.addStretch(1)
        root.addLayout(plot_row)

        self._fig_canvas = None
        try:
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

            self._fig = Figure(figsize=(5, 3), tight_layout=True)
            self._ax = self._fig.add_subplot(111)
            self._fig_canvas = FigureCanvas(self._fig)
            self._fig_canvas.setMinimumHeight(240)
            root.addWidget(self._fig_canvas, 0)
        except Exception:
            self._fig = None
            self._ax = None

        cfg_row = QHBoxLayout()
        self.lbl_cfg = QLabel("Config: use current analytics selection")
        self.btn_cfg = QPushButton("Load analytics config…")
        cfg_row.addWidget(self.lbl_cfg, 1)
        cfg_row.addWidget(self.btn_cfg)
        root.addLayout(cfg_row)

        bottom = QHBoxLayout()
        self.btn_aggregate = QPushButton("Run aggregation")
        self.btn_aggregate.setProperty("primary", True)
        bottom.addStretch(1)
        bottom.addWidget(self.btn_aggregate)
        root.addLayout(bottom)

        self.txt_summary = QTextEdit()
        self.txt_summary.setReadOnly(True)
        self.txt_summary.setMinimumHeight(160)
        root.addWidget(self.txt_summary)

        self._config_path: Optional[Path] = None

        self.btn_add.clicked.connect(self._add_runs)
        self.btn_remove.clicked.connect(self._remove_selected)
        self.btn_clear.clicked.connect(lambda: self.list_runs.clear())
        self.btn_cfg.clicked.connect(self._pick_cfg)
        self.btn_aggregate.clicked.connect(self._emit_aggregate)
        self.btn_plot.clicked.connect(self._emit_overlay)

    def set_summary(self, text: str) -> None:
        self.txt_summary.setPlainText(text)

    def set_overlay(self, curves, metric: str) -> None:
        """Update the embedded overlay plot.

        curves: iterable of (label, t_array, y_array)
        """
        if not getattr(self, "_ax", None) or self._fig_canvas is None:
            return
        curves = list(curves or [])
        self._ax.clear()
        for label, t, y in curves:
            try:
                self._ax.plot(t, y, label=label)
            except Exception:
                continue
        self._ax.set_xlabel("t")
        self._ax.set_ylabel(self._pretty_overlay_label(metric))
        if curves:
            self._ax.legend(loc="best", fontsize=8)
        self._fig_canvas.draw_idle()

    @staticmethod
    def _pretty_overlay_label(metric_key: str) -> str:
        """Map internal overlay keys to UI-friendly labels."""
        return {
            "anxiety_index": "Anxiety index",
            "amy_rate_hz": "Amygdala rate (Hz)",
            "pfc_rate_hz": "mPFC rate (Hz)",
        }.get(metric_key, metric_key)

    def _add_runs(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select a directory containing run directories", str(Path.cwd()))
        if not d:
            return
        root = Path(d)
        # Add direct subdirectories as runs
        for p in sorted(root.iterdir()):
            if p.is_dir():
                self.list_runs.addItem(str(p.resolve()))

    def _remove_selected(self) -> None:
        for it in self.list_runs.selectedItems():
            self.list_runs.takeItem(self.list_runs.row(it))

    def _pick_cfg(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Load analytics config", str(Path.cwd()), "TOML (*.toml)")
        if p:
            self._config_path = Path(p).resolve()
            self.lbl_cfg.setText(f"Config: {self._config_path}")

    def _emit_aggregate(self) -> None:
        run_dirs: List[str] = [self.list_runs.item(i).text() for i in range(self.list_runs.count())]
        self.aggregate_clicked.emit({"run_dirs": run_dirs, "config_path": self._config_path})

    def _emit_overlay(self) -> None:
        run_dirs: List[str] = [self.list_runs.item(i).text() for i in range(self.list_runs.count())]
        metric = str(self.combo_metric.currentData() or self.combo_metric.currentText() or "anxiety_index").strip()
        self.overlay_requested.emit({"run_dirs": run_dirs, "metric": metric})

