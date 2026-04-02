from __future__ import annotations

"""Robustness panel (Phase 3).

Runs a seed sweep (default N=20) and displays stability badges + histograms.
"""

import json
from pathlib import Path
from typing import Optional, List, Tuple

from PyQt5.QtCore import pyqtSignal, QUrl
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QSpinBox,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from brain_sim.science.sweeps import SweepConfig, run_seed_sweep

from .runs_index import scan_runs
from .typography import apply_typography_recursive
from .dialogs import show_warning, show_error
from .workers import FunctionWorker, TaskManager


class RobustnessPanel(QWidget):
    sweep_completed = pyqtSignal(object)  # Path

    def __init__(self, parent: Optional[QWidget] = None, *, runs_root: Optional[Path] = None):
        super().__init__(parent)
        self._runs_root = Path(runs_root or Path("runs")).resolve()
        self._current_run_dir: Optional[Path] = None
        self._taskman = TaskManager(max_threads=2)
        self._active_worker: Optional[FunctionWorker] = None

        root = QVBoxLayout()
        self.setLayout(root)
        apply_typography_recursive(self)

        title = QLabel("Robustness")
        title.setProperty("role", "title")
        title.setProperty("role", "h1")
        root.addWidget(title)

        hint = QLabel(
            "Runs a seed sweep and reports distributions and sign-consistency badges. "
            "This screen summarizes stability. It is not a proof of validity."
        )
        hint.setWordWrap(True)
        root.addWidget(hint)

        row = QHBoxLayout()
        row.addWidget(QLabel("Run:"))
        self.cmb_runs = QComboBox()
        self.cmb_runs.setMinimumWidth(420)
        row.addWidget(self.cmb_runs, 1)
        self.btn_refresh = QPushButton("Refresh")
        row.addWidget(self.btn_refresh)
        root.addLayout(row)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Seeds:"))
        self.spn_seeds = QSpinBox()
        self.spn_seeds.setRange(2, 200)
        self.spn_seeds.setValue(20)
        row2.addWidget(self.spn_seeds)
        row2.addStretch(1)
        self.btn_run = QPushButton("Run seed sweep")
        self.btn_run.setProperty("primary", True)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        row2.addWidget(self.btn_run)
        row2.addWidget(self.btn_cancel)
        root.addLayout(row2)

        prow = QHBoxLayout()
        self.lbl_progress = QLabel("Idle.")
        self.pbar = QProgressBar()
        self.pbar.setRange(0, 100)
        self.pbar.setValue(0)
        prow.addWidget(self.lbl_progress, 1)
        prow.addWidget(self.pbar, 0)
        root.addLayout(prow)

        self.viewer = QTextBrowser()
        self.viewer.setOpenExternalLinks(False)
        root.addWidget(self.viewer, 1)

        arow = QHBoxLayout()
        self.btn_open_dir = QPushButton("Open run folder")
        self.btn_open_dir.setEnabled(False)
        arow.addWidget(self.btn_open_dir)
        arow.addStretch(1)
        root.addLayout(arow)

        self.btn_refresh.clicked.connect(self.refresh_runs)
        self.cmb_runs.currentIndexChanged.connect(lambda _: self._on_run_changed())
        self.btn_run.clicked.connect(self._start_sweep)
        self.btn_cancel.clicked.connect(self._cancel)
        self.btn_open_dir.clicked.connect(self._open_run_dir)

        self.refresh_runs(select_run=self._current_run_dir)

    def set_runs_root(self, runs_root: Path) -> None:
        self._runs_root = Path(runs_root).resolve()
        self.refresh_runs(select_run=self._current_run_dir)

    def set_current_run(self, run_dir: Optional[Path]) -> None:
        self._current_run_dir = Path(run_dir).resolve() if run_dir else None
        self.refresh_runs(select_run=self._current_run_dir)

    def refresh_runs(self, *, select_run: Optional[Path] = None) -> None:
        cur = Path(select_run).resolve() if select_run else None
        runs = scan_runs(self._runs_root)
        items: List[Tuple[str, Path]] = []
        for rm in runs:
            ts = rm.timestamp or rm.path.name
            label = f"{ts}  —  {rm.path.name}"
            items.append((label, Path(rm.path).resolve()))

        self.cmb_runs.blockSignals(True)
        self.cmb_runs.clear()
        for label, p in items:
            self.cmb_runs.addItem(label, str(p))
        self.cmb_runs.blockSignals(False)

        if cur is not None:
            for i in range(self.cmb_runs.count()):
                if Path(self.cmb_runs.itemData(i)).resolve() == cur:
                    self.cmb_runs.setCurrentIndex(i)
                    break
        self._on_run_changed()

    def _selected_run_dir(self) -> Optional[Path]:
        if self.cmb_runs.count() == 0:
            return None
        data = self.cmb_runs.currentData()
        if not data:
            return None
        return Path(str(data)).resolve()

    def _on_run_changed(self) -> None:
        self._current_run_dir = self._selected_run_dir()
        self.btn_open_dir.setEnabled(bool(self._current_run_dir))
        self._load_existing()

    def _load_existing(self) -> None:
        self.viewer.clear()
        if not self._current_run_dir:
            self.viewer.setPlainText("No run selected.")
            return
        rep = self._current_run_dir / "seed_sweep_report.json"
        if rep.exists():
            self._render_report(self._current_run_dir)
        else:
            self.viewer.setPlainText("No seed sweep outputs found for this run. Click ‘Run seed sweep’. ")

    def _render_report(self, run_dir: Path) -> None:
        rep = run_dir / "seed_sweep_report.json"
        try:
            obj = json.loads(rep.read_text(encoding="utf-8"))
        except Exception:
            self.viewer.setPlainText("Failed to read the seed sweep report.")
            return

        badges = obj.get("badges", {}) or {}
        dist = obj.get("distributions", {}) or {}
        files = (obj.get("files", {}) or {})

        lines = []
        lines.append("<h3>Seed sweep summary</h3>")
        lines.append("<p><b>Badges</b></p><ul>")
        for k, v in badges.items():
            status = (v or {}).get("status", "?") if isinstance(v, dict) else str(v)
            msg = (v or {}).get("message", "") if isinstance(v, dict) else ""
            lines.append(f"<li><b>{k}</b>: <code>{status}</code> {msg}</li>")
        lines.append("</ul>")

        lines.append("<p><b>Distributions</b></p><ul>")
        for k, v in dist.items():
            if isinstance(v, dict):
                try:
                    lines.append(
                        f"<li><b>{k}</b>: mean={float(v.get('mean')):.4f} std={float(v.get('std')):.4f} min={float(v.get('min')):.4f} max={float(v.get('max')):.4f}</li>"
                    )
                except Exception:
                    lines.append(f"<li><b>{k}</b></li>")
        lines.append("</ul>")

        for label, fname in (
            ("Anxiety (base)", files.get("hist_anxiety_base")),
            ("Severity effect", files.get("hist_severity_effect")),
            ("Treatment effect", files.get("hist_treatment_effect")),
        ):
            if fname:
                p = run_dir / str(fname)
                if p.exists():
                    lines.append(f"<p><b>{label}</b><br><img src='{p.as_uri()}' width='520'></p>")

        if files.get("sensitivity_report"):
            lines.append(f"<p>Sensitivity: <code>{files.get('sensitivity_report')}</code></p>")

        self.viewer.setHtml("\n".join(lines))

    def _start_sweep(self) -> None:
        run_dir = self._current_run_dir
        if not run_dir:
            show_warning(self, "No run selected", "Select a run in the Runs tab.")
            return
        n = int(self.spn_seeds.value())

        self.btn_run.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.lbl_progress.setText("Running seed sweep…")
        self.pbar.setValue(5)

        def _work(ctx):
            ctx.progress(10, "Running seed sweep…")
            rep_path, _csv_path, _sens_path = run_seed_sweep(run_dir, cfg=SweepConfig(n_seeds=n))
            ctx.progress(100, "Done")
            return rep_path

        w = FunctionWorker(_work, name="seed_sweep")
        self._active_worker = w
        w.signals.progress.connect(lambda p, msg: (self.pbar.setValue(int(p)), self.lbl_progress.setText(str(msg))))
        w.signals.error.connect(lambda msg, tb: self._error("Seed sweep failed", msg, tb))
        w.signals.result.connect(self._on_done)
        self._taskman.start(w)

    def _cancel(self) -> None:
        if self._active_worker is not None:
            try:
                self._active_worker.cancel()
            except Exception:
                pass
        self.lbl_progress.setText("Cancel requested…")

    def _on_done(self, rep_path: object) -> None:
        self._active_worker = None
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.pbar.setValue(100)
        self.lbl_progress.setText("Seed sweep complete")
        if self._current_run_dir:
            self._render_report(self._current_run_dir)
        self.sweep_completed.emit(rep_path)

    def _error(self, title: str, msg: str, tb: str) -> None:
        self._active_worker = None
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.pbar.setValue(0)
        self.lbl_progress.setText("Idle.")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Critical)
        box.setWindowTitle(title)
        box.setText(msg or "Unknown error")
        box.setDetailedText(tb or "")
        box.exec_()

    def _open_run_dir(self) -> None:
        if not self._current_run_dir:
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._current_run_dir)))