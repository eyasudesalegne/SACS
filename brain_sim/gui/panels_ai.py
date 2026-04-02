"""Reports panel.

Generates a post-run report for a selected run folder.

Notes:
- Runs in a background worker to keep the UI responsive.
- Writes report artifacts into the selected run directory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, List, Tuple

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
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from brain_sim.ai.summary import build_ai_payload
from brain_sim.ai.client import run_gpt_analysis
from brain_sim.ai.report import write_ai_artifacts, write_local_ai_artifacts
from brain_sim.ai.config import load_openai_config

from .runs_index import scan_runs
from .workers import FunctionWorker, TaskManager
from .typography import apply_typography_recursive
from .dialogs import show_info, show_error


class AiAnalyzerPanel(QWidget):
    """Report generation workflow."""

    analysis_completed = pyqtSignal(object)  # Path

    def __init__(self, parent: Optional[QWidget] = None, *, runs_root: Optional[Path] = None):
        super().__init__(parent)
        self._runs_root = Path(runs_root or Path("runs")).resolve()
        self._current_run_dir: Optional[Path] = None

        self._taskman = TaskManager(max_threads=2)

        root = QVBoxLayout()
        self.setLayout(root)

        # Apply global typography roles (system font + consistent point sizes).
        apply_typography_recursive(self)

        header = QLabel("Reports")
        header.setProperty("role", "h1")
        root.addWidget(header)

        hint = QLabel(
            "Generates a post-run report using a configured language‑model API. "
            "If no API key is configured, you can still generate a local summary (no external API call). "
            "Enable the detailed option for a more thorough report."
        )
        hint.setWordWrap(True)
        root.addWidget(hint)

        self.lbl_keywarn = QLabel("")
        self.lbl_keywarn.setWordWrap(True)
        self.lbl_keywarn.setStyleSheet("color: #d18f00; font-weight: bold;")
        root.addWidget(self.lbl_keywarn)

        # Controls
        row = QHBoxLayout()
        row.addWidget(QLabel("Run:"))
        self.cmb_runs = QComboBox()
        self.cmb_runs.setMinimumWidth(420)
        row.addWidget(self.cmb_runs, 1)
        self.btn_refresh = QPushButton("Refresh")
        row.addWidget(self.btn_refresh)
        root.addLayout(row)

        row2 = QHBoxLayout()
        self.chk_deep = QCheckBox("Detailed report")
        self.chk_deep.setChecked(False)
        row2.addWidget(self.chk_deep)
        row2.addStretch(1)
        self.btn_analyze = QPushButton("Analyze selected run")
        self.btn_local = QPushButton("Generate local run summary")
        self.btn_local.setToolTip(
            "Writes a local summary into the run folder without calling any external API."
        )
        self.btn_analyze.setProperty("primary", True)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        row2.addWidget(self.btn_local)
        row2.addWidget(self.btn_analyze)
        row2.addWidget(self.btn_cancel)
        root.addLayout(row2)

        # Progress
        prow = QHBoxLayout()
        self.lbl_progress = QLabel("Idle.")
        self.pbar = QProgressBar()
        self.pbar.setRange(0, 100)
        self.pbar.setValue(0)
        prow.addWidget(self.lbl_progress, 1)
        prow.addWidget(self.pbar, 0)
        root.addLayout(prow)

        # Viewer
        self.viewer = QTextBrowser()
        self.viewer.setOpenExternalLinks(True)
        root.addWidget(self.viewer, 1)

        # Actions
        arow = QHBoxLayout()
        self.btn_open = QPushButton("Open report file")
        self.btn_copy = QPushButton("Copy report")
        self.btn_rerun = QPushButton("Re-run")
        self.btn_open.setEnabled(False)
        self.btn_copy.setEnabled(False)
        self.btn_rerun.setEnabled(False)
        arow.addWidget(self.btn_open)
        arow.addWidget(self.btn_copy)
        arow.addStretch(1)
        arow.addWidget(self.btn_rerun)
        root.addLayout(arow)

        # Wiring
        self.btn_refresh.clicked.connect(self.refresh_runs)
        self.cmb_runs.currentIndexChanged.connect(lambda _: self._on_run_changed())
        self.btn_analyze.clicked.connect(self._start_analysis)
        self.btn_local.clicked.connect(self._start_local)
        self.btn_cancel.clicked.connect(self._cancel_analysis)
        self.btn_open.clicked.connect(self._open_report)
        self.btn_copy.clicked.connect(self._copy_report)
        self.btn_rerun.clicked.connect(self._start_analysis)

        self.refresh_runs(select_run=self._current_run_dir)

    # ---- public API ----
    def set_runs_root(self, runs_root: Path) -> None:
        self._runs_root = Path(runs_root).resolve()
        self.refresh_runs(select_run=self._current_run_dir)

    def set_current_run(self, run_dir: Optional[Path]) -> None:
        self._current_run_dir = Path(run_dir).resolve() if run_dir else None
        self.refresh_runs(select_run=self._current_run_dir)

    # ---- internal helpers ----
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
        self._update_key_ui()

    def _selected_run_dir(self) -> Optional[Path]:
        if self.cmb_runs.count() == 0:
            return None
        data = self.cmb_runs.currentData()
        if not data:
            return None
        return Path(str(data)).resolve()

    def _on_run_changed(self) -> None:
        run_dir = self._selected_run_dir()
        self._current_run_dir = run_dir
        self._load_existing_report(run_dir)
        self._update_key_ui()

    def _load_existing_report(self, run_dir: Optional[Path]) -> None:
        self.viewer.clear()
        self.btn_open.setEnabled(False)
        self.btn_copy.setEnabled(False)
        self.btn_rerun.setEnabled(bool(run_dir))
        if not run_dir:
            self.viewer.setPlainText("No run selected.")
            return
        p = run_dir / "ai_report.md"
        if p.exists():
            self._render_markdown(p.read_text(encoding="utf-8"))
            self.btn_open.setEnabled(True)
            self.btn_copy.setEnabled(True)
        else:
            self.viewer.setPlainText("No report found for this run yet. Click “Analyze selected run”. ")

    def _render_markdown(self, md: str) -> None:
        if hasattr(self.viewer, "setMarkdown"):
            try:
                self.viewer.setMarkdown(md)
                return
            except Exception:
                pass
        esc = (
            (md or "")
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
        self.viewer.setHtml(
            "<pre style='white-space: pre-wrap;'>" + esc + "</pre>"
        )

    
    def _update_key_ui(self) -> None:
        cfg = load_openai_config()
        has_key = bool(cfg.api_key and str(cfg.api_key).strip())
        if has_key:
            self.lbl_keywarn.setText("")
            self.btn_analyze.setEnabled(True)
        else:
            self.lbl_keywarn.setText(
                "No API key is configured. Set one in Settings → Reports or via OPENAI_API_KEY. "
                "You can still generate a local summary (no external call)."
            )
            # allow local summary; GPT call will be disabled until key present
            self.btn_analyze.setEnabled(False)
        self.btn_local.setEnabled(bool(self._selected_run_dir()))

# ---- analysis workflow ----
    def _start_analysis(self) -> None:
        run_dir = self._selected_run_dir()
        if not run_dir:
            show_info(self, "Reports", "No run is selected. Select a run in the Runs tab.")
            return
        deep = bool(self.chk_deep.isChecked())

        self.btn_analyze.setEnabled(False)
        self.btn_local.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.btn_rerun.setEnabled(False)
        self.pbar.setValue(0)
        self.lbl_progress.setText("Starting…")

        def _work(ctx):
            ctx.progress(2, "Building summary…")
            payload = build_ai_payload(run_dir, deep_dive=deep)
            ctx.check_cancelled()
            ctx.progress(35, "Analyzing…")
            result = run_gpt_analysis(payload, deep_dive=deep)
            ctx.check_cancelled()
            ctx.progress(85, "Writing report…")
            paths = write_ai_artifacts(run_dir, payload, result)
            ctx.progress(100, "Done.")
            return paths.get("ai_report.md")

        w = FunctionWorker(_work, name="ai_analyze")
        w.signals.progress.connect(self._on_progress)
        w.signals.result.connect(self._on_done)
        w.signals.error.connect(self._on_error)
        w.signals.cancelled.connect(self._on_cancelled)
        w.signals.finished.connect(self._on_finished)
        self._taskman.start(w)

    def _cancel_analysis(self) -> None:
        self._taskman.cancel("ai_analyze")
        self.lbl_progress.setText("Cancel requested…")

    def _on_progress(self, pct: int, msg: str) -> None:
        self.pbar.setValue(int(pct))
        self.lbl_progress.setText(str(msg) if msg else "Working…")

    def _on_done(self, report_path_obj) -> None:
        report_path = None
        try:
            report_path = Path(report_path_obj) if report_path_obj else None
        except Exception:
            report_path = None
        if report_path and report_path.exists():
            self._render_markdown(report_path.read_text(encoding="utf-8"))
            self.btn_open.setEnabled(True)
            self.btn_copy.setEnabled(True)
        self.analysis_completed.emit(self._current_run_dir)

    def _on_cancelled(self) -> None:
        self.lbl_progress.setText("Cancelled.")
        self.pbar.setValue(0)

    def _on_finished(self) -> None:
        self._update_key_ui()
        self.btn_cancel.setEnabled(False)
        self.btn_rerun.setEnabled(bool(self._current_run_dir))

    def _on_error(self, msg: str, tb: str) -> None:
        title = "AI analysis failed"
        user_msg = msg
        if "OPENAI_API_KEY" in (msg or ""):
            user_msg = "OPENAI_API_KEY is not set. Set it to enable model-based reports."
        elif "401" in (msg or "") or "Unauthorized" in (msg or ""):
            user_msg = "Authentication failed (check your API key)."

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Critical)
        box.setWindowTitle(title)
        box.setText(user_msg)
        box.setInformativeText("You can view technical details if needed.")
        box.setDetailedText(tb)
        box.exec_()
        self.lbl_progress.setText("Error.")

    # ---- viewer actions ----
    def _open_report(self) -> None:
        run_dir = self._selected_run_dir()
        if not run_dir:
            return
        p = run_dir / "ai_report.md"
        if not p.exists():
            show_info(self, "Open report", "No report was found for this run.", details="Expected artifact: ai_report.md")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

    def _copy_report(self) -> None:
        from PyQt5.QtWidgets import QApplication

        cb = QApplication.clipboard()
        cb.setText(self.viewer.toPlainText())
    def _start_local(self) -> None:
        run_dir = self._selected_run_dir()
        if not run_dir:
            show_info(self, "Reports", "No run is selected. Select a run in the Runs tab.")
            return
        deep = bool(self.chk_deep.isChecked())

        self.btn_local.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.btn_rerun.setEnabled(False)
        self.pbar.setValue(0)
        self.lbl_progress.setText("Starting…")

        def _work(ctx):
            ctx.progress(5, "Building summary…")
            payload = build_ai_payload(run_dir, deep_dive=deep)
            ctx.check_cancelled()
            ctx.progress(70, "Writing report…")
            paths = write_local_ai_artifacts(run_dir, payload, reason="OPENAI_API_KEY is not set")
            ctx.progress(100, "Done.")
            return paths.get("ai_report.md")

        w = FunctionWorker(_work, name="ai_analyze")
        w.signals.progress.connect(self._on_progress)
        w.signals.result.connect(self._on_done)
        w.signals.error.connect(self._on_error)
        w.signals.cancelled.connect(self._on_cancelled)
        w.signals.finished.connect(self._on_finished)
        self._taskman.start(w)
