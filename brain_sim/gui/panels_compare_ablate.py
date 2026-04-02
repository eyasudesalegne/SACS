from __future__ import annotations

"""Compare & Ablate panel (Phase 6).

Provides:
- Minimal baseline comparison (AR(1) fit) from saved records
- Small ablation runner to assess which components are necessary for key claims

All tasks run asynchronously via the existing worker/task manager.
"""

import json
from pathlib import Path
from typing import List, Optional, Tuple

from PyQt5.QtCore import pyqtSignal, QUrl
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import (
    QCheckBox,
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

from brain_sim.science.compare import compare_baseline
from brain_sim.science.ablations import DEFAULT_ABLATIONS, run_ablations

from .runs_index import scan_runs
from .typography import apply_typography_recursive
from .dialogs import show_warning, show_error
from .workers import FunctionWorker, TaskManager


class CompareAblatePanel(QWidget):
    completed = pyqtSignal(object)  # Path

    def __init__(self, parent: Optional[QWidget] = None, *, runs_root: Optional[Path] = None):
        super().__init__(parent)
        self._runs_root = Path(runs_root or Path("runs")).resolve()
        self._current_run_dir: Optional[Path] = None
        self._taskman = TaskManager(max_threads=2)
        self._active_worker: Optional[FunctionWorker] = None

        root = QVBoxLayout()
        self.setLayout(root)
        apply_typography_recursive(self)

        title = QLabel("Compare and Ablate")
        title.setProperty("role", "title")
        title.setProperty("role", "h1")
        root.addWidget(title)

        hint = QLabel(
            "Baselines and ablations are diagnostics for model complexity. "
            "They are not biological inference."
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

        # Baseline comparison
        brow = QHBoxLayout()
        self.btn_baseline = QPushButton("Run baseline comparison")
        self.btn_baseline.setProperty("primary", True)
        brow.addWidget(self.btn_baseline)
        brow.addStretch(1)
        root.addLayout(brow)

        # Ablations
        root.addWidget(QLabel("Ablations:"))
        self._ablation_checks: List[Tuple[str, QCheckBox]] = []
        for spec in DEFAULT_ABLATIONS:
            cb = QCheckBox(spec.label)
            cb.setChecked(True)
            root.addWidget(cb)
            self._ablation_checks.append((spec.key, cb))

        arow = QHBoxLayout()
        arow.addWidget(QLabel("Seeds:"))
        self.spn_seeds = QSpinBox()
        self.spn_seeds.setRange(2, 50)
        self.spn_seeds.setValue(5)
        arow.addWidget(self.spn_seeds)
        arow.addStretch(1)
        self.btn_ablate = QPushButton("Run ablations")
        self.btn_ablate.setProperty("primary", True)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        arow.addWidget(self.btn_ablate)
        arow.addWidget(self.btn_cancel)
        root.addLayout(arow)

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

        foot = QHBoxLayout()
        self.btn_open_dir = QPushButton("Open run folder")
        self.btn_open_dir.setEnabled(False)
        foot.addWidget(self.btn_open_dir)
        foot.addStretch(1)
        root.addLayout(foot)

        self.btn_refresh.clicked.connect(self.refresh_runs)
        self.cmb_runs.currentIndexChanged.connect(lambda _: self._on_run_changed())
        self.btn_baseline.clicked.connect(self._start_baseline)
        self.btn_ablate.clicked.connect(self._start_ablations)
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
        parts = []
        b = self._current_run_dir / "baseline_comparison.json"
        a = self._current_run_dir / "ablation_report.json"
        if b.exists():
            parts.append("<h3>Baseline comparison</h3>" + self._render_json_snippet(b))
        if a.exists():
            parts.append("<h3>Ablations</h3>" + self._render_json_snippet(a))
        if not parts:
            self.viewer.setPlainText("No comparison artifacts found yet. Run an action above.")
        else:
            self.viewer.setHtml("\n<hr/>\n".join(parts))

    def _render_json_snippet(self, path: Path) -> str:
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return "<pre>Failed to parse JSON.</pre>"
        txt = json.dumps(obj, indent=2, sort_keys=True)
        # Keep UI snappy
        if len(txt) > 6000:
            txt = txt[:6000] + "\n... (truncated)"
        return f"<pre>{txt}</pre>"

    def _set_busy(self, busy: bool, msg: str = "") -> None:
        self.btn_cancel.setEnabled(busy)
        self.btn_baseline.setEnabled(not busy)
        self.btn_ablate.setEnabled(not busy)
        self.btn_refresh.setEnabled(not busy)
        self.cmb_runs.setEnabled(not busy)
        self.lbl_progress.setText(msg or ("Running…" if busy else "Idle."))
        if not busy:
            self.pbar.setValue(0)

    def _start_baseline(self) -> None:
        run_dir = self._current_run_dir
        if not run_dir:
            show_warning(self, "Compare and Ablate", "No run is selected. Select a run in the Runs tab.")
            return

        def _job(ctx):
            ctx.progress(10, "Fitting baseline…")
            p = compare_baseline(run_dir, seed=0)
            ctx.progress(100, "Done")
            return p

        self._launch_worker(_job, name="baseline")

    def _start_ablations(self) -> None:
        run_dir = self._current_run_dir
        if not run_dir:
            show_warning(self, "Compare and Ablate", "No run is selected. Select a run in the Runs tab.")
            return
        selected = [k for (k, cb) in self._ablation_checks if cb.isChecked()]
        if not selected:
            show_warning(self, "Compare and Ablate", "Select at least one ablation to run the comparison.")
            return
        n = int(self.spn_seeds.value())

        def _job(ctx):
            ctx.progress(5, "Running ablations…")
            p = run_ablations(run_dir, selected=selected, n_seeds=n, seed0=0)
            ctx.progress(100, "Done")
            return p

        self._launch_worker(_job, name="ablations")

    def _launch_worker(self, fn, *, name: str) -> None:
        if self._active_worker is not None:
            return
        w = FunctionWorker(fn, name=name)
        self._active_worker = w
        self._set_busy(True, "Starting…")

        w.signals.progress.connect(lambda p, m: (self.pbar.setValue(int(p)), self.lbl_progress.setText(str(m))))

        def _err(msg: str, tb: str) -> None:
            self._active_worker = None
            self._set_busy(False)
            show_error(self, "Compare and Ablate", "Comparison failed.", details=msg)

        def _done(res) -> None:
            self._active_worker = None
            self._set_busy(False)
            self._load_existing()
            self.completed.emit(res)

        w.signals.error.connect(_err)
        w.signals.result.connect(_done)
        w.signals.cancelled.connect(lambda: (setattr(self, "_active_worker", None), self._set_busy(False)))
        self._taskman.start(w)

    def _cancel(self) -> None:
        if self._active_worker is not None:
            self._active_worker.cancel()

    def _open_run_dir(self) -> None:
        if not self._current_run_dir:
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._current_run_dir)))