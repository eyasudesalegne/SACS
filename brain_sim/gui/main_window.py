"""Main application window for the production GUI.

This is a modular redesign inspired by the legacy gui3 workflow, while keeping
the public entry point ``python -m brain_sim.gui3`` and the exported
:class:`brain_sim.gui3.MainWindow` for backwards compatibility and tests.
"""

from __future__ import annotations

import json
import os
import hashlib
from pathlib import Path
from typing import Any, Dict, Optional

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QDockWidget,
    QHBoxLayout,
    QLabel,
    # Navigation uses a custom rail widget.
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QSplitter,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from brain_sim.analytics_config import AnalyticsConfig, load_analytics_config
from brain_sim.analytics_io import save_analytics
from brain_sim.analytics_runner import run_all_analytics, run_analytics
from brain_sim.analytics_aggregate import aggregate_runs
from brain_sim.analytics_core import AnalyticsResult, SimulationData

from .workers import FunctionWorker, TaskManager
from .panels_simulation import SimulationPanel, SimulationParams
from .panels_runs import RunsPanel
from .panels_analytics import AnalyticsPanel
from .panels_calibration import CalibrationPanel
from .panels_robustness import RobustnessPanel
from .panels_ai import AiAnalyzerPanel
from .panels_compare import ComparePanel
from .panels_compare_ablate import CompareAblatePanel
from .panels_export import ExportPanel
from .panels_settings import SettingsPanel, GuiSettings
from .panels_validation import ValidationPanel
from .logging_bridge import install_gui_logging, StdStreamCapture
from .logging_view import LogDock
from .state import AppState
from .theme import ThemeManager
from .typography import apply_typography_recursive
from .widgets.nav_rail import NavItem, NavRail
from .text_utils import humanize_key
from .ui_strings import UIStrings


def _start_guided_tour(mw: QMainWindow) -> None:
    """Launch the guided tour overlay."""
    try:
        from .onboarding.tour import start_tour
        start_tour(mw)
    except Exception:
        import logging
        from PyQt5.QtWidgets import QMessageBox

        logging.getLogger(__name__).exception("Failed to start guided tour")
        try:
            QMessageBox.warning(
                mw,
                "Guided tour unavailable",
                "The guided tour could not be started.\n\n"
                "Check the log for details. The application can continue normally.",
            )
        except Exception:
            pass



def _load_records_curve(run_dir: Path, metric: str):
    """Load a time-series curve from a run directory.

    Truthfulness policy:
    - Only plot data that exists in run artifacts.
    - If required files/keys are missing, raise a ValueError.
    """

    import numpy as np

    run_dir = Path(run_dir).resolve()
    rec_path = run_dir / "records.npz"
    if not rec_path.exists():
        raise ValueError(f"Missing required artifact: {rec_path}")

    with np.load(rec_path, allow_pickle=False) as z:
        if "t" not in z.files:
            raise ValueError(f"Run artifact missing 't' in {rec_path}")
        if metric not in z.files:
            raise ValueError(f"Run artifact missing '{metric}' in {rec_path}")
        t = z["t"].astype(float)
        y = z[metric].astype(float)
    return t, y


def _stable_hash(obj: Any) -> str:
    data = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(data).hexdigest()[:16]


# -------- In-app help (HTML) --------
_HELP_HTML = """    <h2>Schematic Anxiety Simulation</h2>
<p>This tool generates <b>unitless proxies</b> and <b>heuristic indices</b> intended for hypothesis exploration, <b>not</b> clinical inference.</p>
<h3>Quick start</h3>
<ol>
  <li><b>Simulation</b>: choose duration/dt/seed, severity and treatment, then run.</li>
  <li><b>Runs</b>: browse runs_root, load a run, add notes, and run validation.</li>
  <li><b>Analytics</b>: select metrics, run analytics, then view plots and 3D views.</li>
</ol>
<h3>Artifacts written per run</h3>
<ul>
  <li>Recorded signals, metrics, and science metadata</li>
  <li>Connectome provenance</li>
  <li>Plasticity model</li>
  <li>Functional connectivity</li>
  <li>Validation report</li>
</ul>
<h3>Important notes</h3>
<ul>
  <li><b>Connectome</b>: schematic connectivity. Citations and confidence are recorded, not definitive.</li>
  <li><b>Fitting</b>: bounded calibration to match targets. <b>Not</b> biological inference.</li>
  <li><b>Learning experiments mode</b>: OFF by default to avoid unvalidated drift.</li>
  <li><b>Functional connectivity</b>: undirected correlation. Common drive and global signals can confound.</li>
</ul>
"""
class MainWindow(QMainWindow):
    """Production-grade GUI main window."""

    def __init__(self, *, state: Optional[AppState] = None, on_state_changed=None):
        super().__init__()
        self.setWindowTitle(UIStrings.APP_TITLE)

        # App icon (title bar + taskbar)
        try:
            from PyQt5.QtGui import QIcon
            from .resources import resource_path

            # Resources are packaged inside the brain_sim module.
            self.setWindowIcon(QIcon(str(resource_path("gui/assets/app.ico"))))
        except Exception:
            pass
        # Keep the window fully resizable on Windows (some Qt builds can lose resize handles).
        try:
            self.setWindowFlags(self.windowFlags() | Qt.WindowMinMaxButtonsHint | Qt.WindowMaximizeButtonHint)
        except Exception:
            pass
        self.resize(1500, 950)
        self.setMinimumSize(1100, 720)

        self._state = state or AppState()
        self._on_state_changed = on_state_changed

        # state
        self._settings = GuiSettings(runs_root=Path(self._state.runs_root or "runs").resolve(),
                                    theme=self._state.ui.theme,
                                    font_pt=self._state.ui.font_pt,
                                    density=self._state.ui.density)
        self._taskman = TaskManager(max_threads=4)

        self.current_run_dir: Optional[Path] = None
        self.current_data: Optional[SimulationData] = None
        self.current_result: Optional[AnalyticsResult] = None
        self.current_group_result: Optional[Any] = None  # GroupAnalyticsResult

        # Guard against accidental duplicate simulation launches caused by
        # spurious signal emissions or re-entrancy. This does not block
        # intentional consecutive runs; it only suppresses immediate duplicates
        # with identical parameters within a short time window.
        self._last_run_params_sig: Optional[tuple] = None
        self._last_run_finish_ts: float = 0.0

        # Keeps stdout/stderr capture handle so we could disable later (settings).
        self._std_capture: Optional[StdStreamCapture] = None

        self._log_dock: Optional[LogDock] = None

        self._init_ui()

        # Sanity check for required bundled resources (dev + frozen builds).
        try:
            from .resources import ensure_resource_exists
            ensure_resource_exists("brain_sim/params/priors.yaml")
        except Exception as e:  # noqa: BLE001
            # Friendly message; details go to logs.
            try:
                import logging
                logging.getLogger(__name__).exception("Missing required resource")
                from PyQt5.QtWidgets import QMessageBox

                QMessageBox.critical(
                    self,
                    "Missing resources",
                    "A required resource file is missing. Reinstall the application or rebuild the package.",
                    QMessageBox.Ok,
                )
            except Exception:
                pass

    # ---------- UI ----------
    def _init_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout()
        central.setLayout(outer)

        # Persistent scope disclaimer (also echoed in exported bundles).
        self.lbl_disclaimer = QLabel("Research-only schematic simulator. Outputs are unitless proxies for hypothesis exploration; not clinically validated, not diagnostic, not medical advice.")
        self.lbl_disclaimer.setWordWrap(True)
        self.lbl_disclaimer.setProperty('warning', True)
        outer.addWidget(self.lbl_disclaimer, 0)

        # Top area: sidebar + pages
        top_split = QSplitter(Qt.Horizontal)
        self._top_split = top_split
        outer.addWidget(top_split, 1)

        # Sidebar: collapsible navigation rail
        st = self.style()
        items = [
            NavItem(UIStrings.NAV_SIMULATION, st.standardIcon(st.SP_MediaPlay)),
            NavItem(UIStrings.NAV_RUNS, st.standardIcon(st.SP_DirOpenIcon)),
            NavItem(UIStrings.NAV_VALIDATION, st.standardIcon(st.SP_DialogApplyButton)),
            NavItem(UIStrings.NAV_CALIBRATION, st.standardIcon(st.SP_ArrowRight)),
            NavItem(UIStrings.NAV_ROBUSTNESS, st.standardIcon(st.SP_ArrowRight)),
            NavItem(UIStrings.NAV_ANALYTICS, st.standardIcon(st.SP_FileDialogContentsView)),
            NavItem(UIStrings.NAV_REPORTS, st.standardIcon(st.SP_MessageBoxInformation)),
            NavItem("Compare and Aggregate", st.standardIcon(st.SP_DialogApplyButton)),
            NavItem("Compare and Ablate", st.standardIcon(st.SP_ArrowRight)),
            NavItem(UIStrings.NAV_EXPORT, st.standardIcon(st.SP_DialogSaveButton)),
            NavItem(UIStrings.NAV_SETTINGS, st.standardIcon(st.SP_FileDialogDetailedView)),
        ]
        self.nav = NavRail(items=items)
        self.nav.set_collapsed(bool(self._state.ui.nav_collapsed))
        top_split.addWidget(self.nav)

        # Pages
        self.pages = QStackedWidget()
        top_split.addWidget(self.pages)
        top_split.setStretchFactor(0, 0)
        top_split.setStretchFactor(1, 1)

        # Status bar
        self.lbl_status = QLabel("Ready.")
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        sb = self.statusBar()
        sb.addWidget(self.lbl_status, 1)
        sb.addPermanentWidget(self.progress, 0)

        # Logging dock (filterable, exportable)
        self._log_dock = LogDock(self)
        self.addDockWidget(Qt.BottomDockWidgetArea, self._log_dock)
        self._log_dock.setVisible(True)

        # Route backend logs into the log dock. This captures:
        # - standard library `logging` records
        # - `print()` output (stdout) and tracebacks (stderr) from worker threads
        self._std_capture = install_gui_logging(append_line=self._append_raw_log_line)

        # Pages content
        self.page_sim = SimulationPanel()
        self.page_runs = RunsPanel(default_root=self._settings.runs_root)
        self.page_validation = ValidationPanel()
        self.page_calibration = CalibrationPanel()
        self.page_robustness = RobustnessPanel(runs_root=self._settings.runs_root)
        self.page_analytics = AnalyticsPanel()
        self.page_ai = AiAnalyzerPanel(runs_root=self._settings.runs_root)
        self.page_compare = ComparePanel()
        self.page_compare_ablate = CompareAblatePanel(runs_root=self._settings.runs_root)
        self.page_export = ExportPanel()
        self.page_settings = SettingsPanel(
            default_runs_root=self._settings.runs_root,
            default_theme=self._settings.theme,
            default_font_pt=self._settings.font_pt,
            default_density=self._settings.density,
        )

        for w in [
            self.page_sim,
            self.page_runs,
            self.page_validation,
            self.page_calibration,
            self.page_robustness,
            self.page_analytics,
            self.page_ai,
            self.page_compare,
            self.page_compare_ablate,
            self.page_export,
            self.page_settings,
        ]:
            self.pages.addWidget(w)

        # If AI analysis writes a report, refresh the runs table so the "AI ✓" badge appears.
        try:
            self.page_ai.analysis_completed.connect(lambda _: self.page_runs.refresh())
        except Exception:
            pass

        # Menus
        self._init_menu()

        # Wiring
        self.nav.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.nav.currentRowChanged.connect(self._on_page_changed)
        self.nav.collapseToggled.connect(self._on_nav_collapsed)

        self.page_settings.settings_changed.connect(self._on_settings_changed)

        self.page_runs.run_selected.connect(self._load_run_dir_async)
        self.page_runs.run_validation_requested.connect(self._run_validation_async)
        try:
            self.page_runs.run_replay_requested.connect(self._replay_run_async)
        except Exception:
            pass
        self.page_validation.validation_requested.connect(self._run_validation_async)

        self.page_calibration.generate_targets_requested.connect(self._generate_calibration_targets_async)
        self.page_calibration.run_fit_requested.connect(self._run_calibration_fit_async)

        self.page_sim.run_clicked.connect(self._run_sim_async)
        self.page_sim.stop_clicked.connect(self._cancel_sim)
        self.page_sim.analyze_now_clicked.connect(self._analyze_current_async)
        self.page_sim.plot_now_clicked.connect(self._show_plots_tab)

        self.page_analytics.run_analytics_clicked.connect(self._run_analytics_from_ui_async)
        self.page_analytics.run_suites_clicked.connect(self._run_suites_from_ui_async)
        self.page_analytics.compare_runs_clicked.connect(self._compare_runs_from_ui_async)
        self.page_analytics.load_config_clicked.connect(self._load_toml_into_editor)
        self.page_analytics.save_config_clicked.connect(self._save_editor_toml)

        self.page_compare.aggregate_clicked.connect(self._aggregate_async)
        self.page_compare.overlay_requested.connect(self._overlay_async)

        self.page_export.export_bundle_clicked.connect(self._export_bundle_async)

        # Restore last session navigation (best effort)
        try:
            idx = max(0, min(int(self._state.ui.last_page), int(self.pages.count() - 1)))
            self.nav.list.setCurrentRow(idx)
            self.pages.setCurrentIndex(idx)
        except Exception:
            pass
        try:
            self.page_analytics.tabs.setCurrentIndex(int(self._state.ui.last_analytics_tab))
            self.page_analytics.tabs.currentChanged.connect(self._on_analytics_tab_changed)
        except Exception:
            pass

    def _init_menu(self) -> None:
        m = self.menuBar()
        filem = m.addMenu("&File")
        act_open = QAction("Open run directory…", self)
        act_open.triggered.connect(self._choose_run_dir)
        filem.addAction(act_open)

        act_quit = QAction("Quit", self)
        act_quit.triggered.connect(QApplication.instance().quit)  # type: ignore[union-attr]
        filem.addAction(act_quit)

        toolsm = m.addMenu("&Tools")
        act_prov = QAction("Connectome provenance…", self)
        act_prov.setStatusTip("View machine-readable connectome provenance and citations")
        act_prov.triggered.connect(self._show_connectome_provenance)
        toolsm.addAction(act_prov)

        act_fit = QAction("Fit weights…", self)
        act_fit.setStatusTip("Bounded weight fitting and sensitivity screening (schematic)")
        act_fit.triggered.connect(self._fit_weights_dialog)
        toolsm.addAction(act_fit)

        act_plast = QAction("Plasticity model…", self)
        act_plast.setStatusTip("View machine-readable plasticity gate semantics and sanity checks")
        act_plast.triggered.connect(self._show_plasticity_model)
        toolsm.addAction(act_plast)

        helpm = m.addMenu("&Help")
        act_help = QAction("Project Help…", self)
        act_help.triggered.connect(self._show_help_dialog)
        helpm.addAction(act_help)

        act_tour = QAction(UIStrings.MENU_HELP_GUIDED_TOUR, self)
        act_tour.setStatusTip("Step-by-step tour of the interface")
        act_tour.triggered.connect(lambda: _start_guided_tour(self))
        helpm.addAction(act_tour)


        act_about = QAction("Model Card…", self)
        act_about.triggered.connect(self._show_model_card_dialog)
        helpm.addAction(act_about)


    def _show_help_dialog(self) -> None:
        """Show an in-app help dialog with project-specific guidance."""
        from PyQt5.QtWidgets import QDialog, QVBoxLayout, QTextBrowser, QPushButton

        dlg = QDialog(self)
        dlg.setWindowTitle(f"Help – {UIStrings.APP_TITLE}")
        dlg.resize(900, 720)
        lay = QVBoxLayout()
        dlg.setLayout(lay)

        txt = QTextBrowser()
        txt.setOpenExternalLinks(False)
        txt.setHtml(_HELP_HTML)
        lay.addWidget(txt, 1)

        btn = QPushButton("Close")
        btn.clicked.connect(dlg.accept)
        lay.addWidget(btn, 0)
        dlg.exec_()

    def _show_model_card_dialog(self) -> None:
        """Show the (non-clinical) model card inside the app.

        We try to load docs/MODEL_CARD.md from a source checkout. In packaged
        installs the docs/ folder may not be present; in that case we fall back
        to a concise in-app summary and the canonical disclaimer banner.
        """
        from pathlib import Path
        from PyQt5.QtWidgets import QDialog, QVBoxLayout, QTextBrowser, QPushButton

        dlg = QDialog(self)
        dlg.setWindowTitle("Model Card")
        dlg.resize(900, 720)
        lay = QVBoxLayout()
        dlg.setLayout(lay)

        tb = QTextBrowser()
        tb.setOpenExternalLinks(True)
        # Professional, readable typography. Use app's base UI font.
        try:
            from PyQt5.QtGui import QFontDatabase

            ui_font = self.font()
            tb.document().setDefaultFont(ui_font)
            mono = QFontDatabase.systemFont(QFontDatabase.FixedFont)
            tb.setStyleSheet(
                "QTextBrowser { padding: 12px; line-height: 1.35; }\n"
                "pre, code { font-family: '%s'; }" % (mono.family(),)
            )
            # Improve markdown/HTML default styling for headings/lists.
            tb.document().setDefaultStyleSheet(
                "h1 { font-size: 18pt; font-weight: 700; margin-top: 8px; }\n"
                "h2 { font-size: 14pt; font-weight: 700; margin-top: 14px; }\n"
                "h3 { font-size: 12pt; font-weight: 700; margin-top: 12px; }\n"
                "p { margin-top: 8px; margin-bottom: 8px; }\n"
                "li { margin-top: 4px; margin-bottom: 4px; }\n"
                "pre { background: rgba(127,127,127,0.12); padding: 10px; border-radius: 8px; }\n"
                "code { background: rgba(127,127,127,0.10); padding: 2px 4px; border-radius: 4px; }\n"
            )
        except Exception:
            pass

        pkg_dir = Path(__file__).resolve().parents[1]  # brain_sim/
        repo_root = pkg_dir.parent  # repo root in editable installs
        model_card = repo_root / "docs" / "MODEL_CARD.md"

        if model_card.exists():
            content = model_card.read_text(encoding="utf-8", errors="replace")
            # Prefer Markdown rendering when supported (Qt >= 5.14).
            if hasattr(tb, "setMarkdown"):
                try:
                    tb.setMarkdown(content)
                except Exception:
                    tb.setPlainText(content)
            else:
                tb.setPlainText(content)
        else:
            tb.setHtml(
                "<h2>Schematic anxiety-circuit simulator (brain_sim)</h2>"
                "<p><b>Research-only schematic simulator.</b> Outputs are unitless proxy "
                "metrics for hypothesis exploration; not clinically validated, not "
                "diagnostic, and not suitable for medical decision making.</p>"
                "<p>This application is a controlled sandbox for exploring how a "
                "schematic multi-region circuit responds to parameter perturbations. "
                "It is not a biological replica and should not be used for clinical "
                "interpretation.</p>"
            )

        lay.addWidget(tb, 1)
        btn = QPushButton("Close")
        btn.clicked.connect(dlg.accept)
        lay.addWidget(btn, 0)
        dlg.exec_()

    def _show_connectome_provenance(self) -> None:
        """Open the connectome provenance viewer."""
        from .connectome_tools import ConnectomeProvenanceDialog

        dlg = ConnectomeProvenanceDialog(self, run_dir=self.current_run_dir)
        dlg.exec_()

    def _fit_weights_dialog(self) -> None:
        """Open bounded fitting dialog.

        Truthfulness tooltip:
        Fitting is calibration on a schematic model, not biological inference.
        """
        from .connectome_tools import FitWeightsDialog

        dlg = FitWeightsDialog(self, run_dir=self.current_run_dir)
        dlg.exec_()

    def _show_plasticity_model(self) -> None:
        """Open a viewer for plasticity_model.json from the current run."""
        from .connectome_tools import PlasticityModelDialog

        dlg = PlasticityModelDialog(self, run_dir=self.current_run_dir)
        dlg.exec_()

    # ---------- Logging / status ----------
    def _append_log(self, msg: str, level: str = "INFO") -> None:
        self._append_raw_log_line(f"{level}: {msg}")

    def _append_raw_log_line(self, line: str) -> None:
        """Append a pre-formatted log line to the UI console."""
        if self._log_dock is not None:
            self._log_dock.append(line)

    def _set_status(self, msg: str) -> None:
        self.lbl_status.setText(msg)

    def _set_progress(self, pct: int, msg: str = "") -> None:
        self.progress.setValue(int(pct))
        if msg:
            self._set_status(msg)

    # ---------- Persisted UI state ----------

    def _notify_state_changed(self) -> None:
        if callable(self._on_state_changed):
            try:
                self._on_state_changed(self._state)
            except Exception:
                pass

    def _on_page_changed(self, idx: int) -> None:
        self._state.ui.last_page = int(idx)
        self._notify_state_changed()

    def _on_nav_collapsed(self, collapsed: bool) -> None:
        self._state.ui.nav_collapsed = bool(collapsed)
        # Ensure the splitter re-allocates space immediately when the nav rail collapses/expands.
        try:
            if hasattr(self, '_top_split') and self._top_split is not None:
                nav_w = int(self.nav.sizeHint().width())
                total = int(self._top_split.size().width())
                # Keep nav small when collapsed, otherwise use its size hint.
                if bool(collapsed):
                    nav_w = min(nav_w, 80)
                else:
                    nav_w = max(nav_w, 220)
                self._top_split.setSizes([nav_w, max(200, total - nav_w)])
        except Exception:
            pass
        self._notify_state_changed()

    def _on_analytics_tab_changed(self, idx: int) -> None:
        self._state.ui.last_analytics_tab = int(idx)
        self._notify_state_changed()

    def _error(self, title: str, msg: str, details: str = "") -> None:
        self._append_log(msg, "ERROR")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Critical)
        box.setWindowTitle(title)
        box.setText(msg)
        if details:
            box.setDetailedText(details)
        box.exec_()

    def _info(self, msg: str) -> None:
        self._append_log(msg, "INFO")
        self._set_status(msg)

    # ---------- Validation (VAL-01) ----------
    def _run_validation_async(self, run_dir: object) -> None:
        """Run validation checks for a run directory."""
        from pathlib import Path

        p = Path(str(run_dir)).resolve()

        def _do_validate(ctx, run_path: Path):
            ctx.log(f"Running validation checks for: {run_path}")
            from brain_sim.validation_report import write_validation_report

            out = write_validation_report(run_path)
            ctx.progress(100, "Validation complete")
            return str(out)

        from .workers import FunctionWorker

        w = FunctionWorker(_do_validate, name="validate", args=(p,))
        w.signals.progress.connect(self._set_progress)
        w.signals.log.connect(lambda m, lvl="INFO": self._append_log(m, lvl))
        w.signals.error.connect(lambda msg, tb: self._error("Validation failed", msg, tb))
        w.signals.result.connect(lambda out: self._on_validation_written(out))
        self._taskman.start(w)



    def _on_validation_written(self, out: str) -> None:
        self._info(f"Wrote validation report: {out}")
        try:
            self.page_runs.refresh()
        except Exception:
            pass
        try:
            self.page_validation.reload_report()
        except Exception:
            pass

    # ---------- Calibration (Phase 2) ----------
    def _generate_calibration_targets_async(self, run_dir: object) -> None:
        """Generate calibration targets from run artifacts."""
        from pathlib import Path

        p = Path(str(run_dir)).resolve()

        def _do(ctx, run_path: Path):
            ctx.log("Building calibration targets…")
            from brain_sim.science.targets import build_calibration_targets_from_run, save_calibration_targets

            payload = build_calibration_targets_from_run(run_path)
            out = save_calibration_targets(run_path / "calibration_targets.json", payload)
            ctx.progress(100, "Targets written")
            return str(out)

        w = FunctionWorker(_do, name="calib_targets", args=(p,))
        w.signals.progress.connect(self._set_progress)
        w.signals.log.connect(lambda m, lvl="INFO": self._append_log(m, lvl))
        w.signals.error.connect(lambda msg, tb: self._error("Targets failed", msg, tb))

        def _done(out_path: str):
            self._info(f"Wrote calibration targets: {out_path}")
            try:
                self.page_calibration.reload_reports()
            except Exception:
                pass

        w.signals.result.connect(_done)
        self._taskman.start(w)

    def _run_calibration_fit_async(self, run_dir: object) -> None:
        """Run bounded fit using calibration targets."""
        from pathlib import Path

        p = Path(str(run_dir)).resolve()

        def _do(ctx, run_path: Path):
            ctx.log("Loading targets…")
            from brain_sim.science.targets import build_calibration_targets_from_run, save_calibration_targets
            from brain_sim.science.weight_fit import FitBounds, FitConfig, fit_scales_to_targets, save_weight_fit_report
            from brain_sim.science.sensitivity import SensitivityConfig, save_sensitivity_report, screen_edges_tornado
            from brain_sim.connectome_data import get_builtin_typed_connectome

            # Ensure targets exist.
            tgt_path = run_path / "calibration_targets.json"
            if tgt_path.exists():
                try:
                    targets = json.loads(tgt_path.read_text(encoding="utf-8"))
                except Exception:
                    targets = build_calibration_targets_from_run(run_path)
            else:
                targets = build_calibration_targets_from_run(run_path)
            save_calibration_targets(tgt_path, targets)

            ctx.progress(25, "Running bounded optimizer…")
            edges = get_builtin_typed_connectome()
            keys = [(e.pre_region, e.post_region) for e in edges]

            cfg = FitConfig(
                n_iter=80,
                step_sigma=0.18,
                elite_frac=0.15,
                seed=0,
                bounds=FitBounds(min_scale=0.6, max_scale=1.4),
            )
            best, report = fit_scales_to_targets(keys, targets, cfg=cfg)

            # Sensitivity tornado on the same surrogate objective.
            # Recreate the objective in-place to avoid hidden coupling.
            target_mean = 0.45
            for t in targets.get("targets", []) or []:
                if str(t.get("id", "")) == "target_mean_anxiety_proxy":
                    try:
                        target_mean = float(t.get("value"))
                    except Exception:
                        target_mean = 0.45

            import numpy as np

            limbic = {"LA", "BLA", "CeA", "aBNST", "pBNST"}
            pfc = {"vmPFC", "mPFC", "dACC", "rACC", "DLPFC", "OFC"}

            def _base(region: str) -> str:
                return str(region).split("_")[0]

            def objective(scales) -> float:
                drive = 0.0
                ctrl = 0.0
                for (pre, post), s in scales.items():
                    pre_b = _base(pre)
                    post_b = _base(post)
                    if pre_b in limbic and post_b in limbic:
                        drive += float(s)
                    if pre_b in pfc and post_b in limbic:
                        ctrl += float(s)
                score = 1.0 / (1.0 + np.exp(-0.2 * (drive - ctrl)))
                return float((float(score) - float(target_mean)) ** 2)

            ctx.progress(70, "Sensitivity screening…")
            _, srep = screen_edges_tornado(keys, objective, base_scales=best, cfg=SensitivityConfig(delta=0.15, seed=0))

            out_fit = run_path / "weight_fit_report.json"
            out_sens = run_path / "sensitivity_report.json"
            save_weight_fit_report(out_fit, report)
            save_sensitivity_report(out_sens, srep)
            ctx.progress(100, "Calibration complete")
            return {"targets": str(tgt_path), "fit": str(out_fit), "sens": str(out_sens)}

        w = FunctionWorker(_do, name="calib_fit", args=(p,))
        w.signals.progress.connect(self._set_progress)
        w.signals.log.connect(lambda m, lvl="INFO": self._append_log(m, lvl))
        w.signals.error.connect(lambda msg, tb: self._error("Calibration fit failed", msg, tb))

        def _done(out: Dict[str, str]):
            self._info(f"Wrote calibration artifacts: {out}")
            try:
                self.page_calibration.reload_reports()
            except Exception:
                pass
            try:
                self.page_runs.refresh()
            except Exception:
                pass

        w.signals.result.connect(_done)
        self._taskman.start(w)

    # ---------- Replay (Phase 1) ----------
    def _replay_run_async(self, run_dir: object) -> None:
        """Replay a run folder from saved artifacts."""
        from pathlib import Path

        p = Path(str(run_dir)).resolve()

        def _do_replay(ctx, run_path: Path):
            ctx.log(f"Replaying run from artifacts: {run_path}")
            ctx.progress(5, "Replaying from saved artifacts…")
            from brain_sim.science.replay import replay_run

            out_dir = replay_run(run_path)
            ctx.progress(100, "Replay complete")
            return str(out_dir)

        from .workers import FunctionWorker

        w = FunctionWorker(_do_replay, name="replay", args=(p,))
        w.signals.progress.connect(self._set_progress)
        w.signals.log.connect(lambda m, lvl="INFO": self._append_log(m, lvl))
        w.signals.error.connect(lambda msg, tb: self._error("Replay failed", msg, tb))

        def _done(out_dir: str):
            self._info(f"Replay exports written to: {out_dir}")
            # Reload current run views so new exports/plots are discoverable.
            try:
                self._load_run_dir_async(p)
            except Exception:
                pass
            try:
                QMessageBox.information(self, "Replay complete", f"Replay exports written to:\n\n{out_dir}")
            except Exception:
                pass

        w.signals.result.connect(_done)
        self._taskman.start(w)

    def _show_plots_tab(self) -> None:
        """Navigate to the Analytics → Plots tab and render a default plot."""
        # Sidebar order: Simulation, Runs, Validation, Calibration, Robustness, Analytics, Reports,
        # Compare & Aggregate, Compare & Ablate, Export, Settings
        try:
            self.nav.list.setCurrentRow(5)
            self.page_analytics.activate_plots_tab()
            # Prefer raster if we have data; otherwise no-op.
            self.page_analytics._render_plot()  # noqa: SLF001 (UI convenience)
            self._info("Showing embedded plots.")
        except Exception:  # noqa: BLE001
            self._info("Plot view is not available.")

    # ---------- Settings ----------
    def _on_settings_changed(self, s: GuiSettings) -> None:
        self._settings = s
        self._state.runs_root = str(s.runs_root)
        # Live theme switching (safe; just reapplies app QSS).
        try:
            from PyQt5.QtWidgets import QApplication
            app = QApplication.instance()
            if app is not None:
                ThemeManager().apply(app, theme=s.theme, font_pt=s.font_pt, density=s.density)
                # Re-apply typography roles after any font/theme changes.
                try:
                    apply_typography_recursive(self)
                    for page in [
                        self.page_sim,
                        self.page_runs,
                        self.page_validation,
                        self.page_calibration,
                        self.page_analytics,
                        self.page_compare,
                        self.page_compare_ablate,
                        self.page_robustness,
                        self.page_export,
                        self.page_ai,
                        self.page_settings,
                    ]:
                        apply_typography_recursive(page)
                except Exception:
                    pass
                self._state.ui.theme = s.theme
                self._state.ui.font_pt = int(s.font_pt)
                self._state.ui.density = str(s.density)
                self._notify_state_changed()
        except Exception:  # noqa: BLE001
            pass
        self.page_runs._root = s.runs_root  # noqa: SLF001 (small controlled access)
        self.page_runs.lbl_root.setText(f"Runs root: {s.runs_root}")
        self.page_runs.refresh()
        try:
            self.page_ai.set_runs_root(s.runs_root)
        except Exception:
            pass
        try:
            self.page_compare_ablate.set_runs_root(s.runs_root)
        except Exception:
            pass
        self._info("Settings updated.")
        self._notify_state_changed()

    # ---------- Run loading ----------
    def _choose_run_dir(self) -> None:
        from PyQt5.QtWidgets import QFileDialog

        d = QFileDialog.getExistingDirectory(self, "Select a run directory", str(self._settings.runs_root))
        if d:
            self._load_run_dir_async(Path(d))

    def _load_run_dir_async(self, run_dir: Path) -> None:
        run_dir = Path(run_dir).resolve()

        def _load(ctx):
            ctx.log(f"Loading run: {run_dir}")
            data = SimulationData.from_run_dir(run_dir)
            ctx.progress(100, "Loaded run.")
            return data

        w = FunctionWorker(_load, name="load_run")
        w.signals.log.connect(self._append_log)
        w.signals.progress.connect(self._set_progress)
        w.signals.result.connect(lambda data: self._on_loaded_run(run_dir, data))
        w.signals.error.connect(lambda m, tb: self._error("Load run failed", m, tb))
        self._taskman.start(w)

    def _on_loaded_run(self, run_dir: Path, data: SimulationData) -> None:
        self.current_run_dir = run_dir
        try:
            self.page_validation.load_run(run_dir)
        except Exception:
            pass
        try:
            self.page_calibration.load_run(run_dir)
        except Exception:
            pass
        try:
            self.page_robustness.set_current_run(run_dir)
        except Exception:  # noqa: BLE001
            pass
        self._state.last_run_dir = str(run_dir)
        self._notify_state_changed()
        self.current_data = data
        self.current_result = None
        self.page_sim.set_run_artifacts_available(True)
        try:
            self.page_analytics.set_plot_context(self.current_data, self.current_result)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.page_ai.set_current_run(self.current_run_dir)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.page_compare_ablate.set_current_run(self.current_run_dir)
        except Exception:  # noqa: BLE001
            pass
        self._info(f"Loaded run: {run_dir}")

    # ---------- Simulation ----------
    def _cancel_sim(self) -> None:
        self._taskman.cancel("run_sim")
        self.page_sim.set_running(False)
        self._set_status("Cancel requested…")

    def _run_sim_async(self, params: SimulationParams) -> None:
        # Suppress immediate duplicate launches with identical parameters.
        # This addresses cases where the run signal is emitted twice (e.g.,
        # rapid double-click or accidental re-entrancy) and prevents
        # "recursive" re-running reported by users.
        try:
            import time as _time

            sig = (
                float(getattr(params, "duration", 0.0)),
                float(getattr(params, "dt", 0.0)),
                int(getattr(params, "seed", 0)),
                float(getattr(params, "neuron_scale", 0.0)),
                float(getattr(params, "physiology_time_scale", 1.0)),
                int(getattr(params, "record_weights_every_steps", 0)),
                int(getattr(params, "log_every_steps", 0)),
                float(getattr(params, "severity", 0.0)),
                str(getattr(params, "severity_profile", "")),
                str(getattr(params, "treatment_name", "")),
                float(getattr(params, "intensity", 0.0)),
                float(getattr(params, "dosage", 0.0)),
                float(getattr(params, "frequency", 0.0)),
                bool(getattr(params, "learning_mode", False)),
                str(getattr(params, "protocol_name", "")),
                bool(getattr(params, "use_example", False)),
            )
            # If the last run finished very recently and parameters are identical,
            # assume this is an accidental duplicate emission.
            prev_sig = getattr(self, "_last_run_params_sig", None)
            if (
                prev_sig is not None
                and sig == prev_sig
                and (_time.time() - float(getattr(self, "_last_run_finish_ts", 0.0))) < 2.0
            ):
                self._append_log("Run suppressed: detected immediate duplicate run signal.")
                return

            # Record the signature at launch time.
            self._last_run_params_sig = sig
        except Exception:
            # Never block a run if guard fails.
            pass

        self.page_sim.set_running(True)
        self._set_progress(0, "Starting simulation…")

        def _run(ctx):
            from brain_sim.simulation import SimulationWithAnalytics
            from brain_sim.treatments import apply_severity_to_sim, apply_treatment  # type: ignore

            # Build simulation object.
            sim_kwargs = dict(
                duration=params.duration,
                dt=params.dt,
                seed=params.seed,
                learning_mode=bool(getattr(params, "learning_mode", False)),
                protocol_name=(None if getattr(params, 'protocol_name', 'none') == 'none' else getattr(params, 'protocol_name', None)),
                neuron_scale=params.neuron_scale,
                physiology_time_scale=params.physiology_time_scale,
                record_weights_every_steps=params.record_weights_every_steps,
                log_every_steps=params.log_every_steps,
            )

            # Out-of-box example dataset (bundled). Normal runs remain unchanged.
            if bool(getattr(params, "use_example", False)):
                try:
                    from brain_sim.data_paths import get_data_path

                    sim_kwargs.update(
                        dict(
                            connectome_mode="yaml",
                            connectome_path=str(get_data_path("example_data/connectome_tiny.json")),
                        )
                    )
                    ctx.log("Using bundled example dataset (tiny connectome).", "INFO")
                except Exception as e:  # noqa: BLE001
                    ctx.log(f"Failed to locate bundled example dataset; falling back to default connectome: {e}", "WARN")

            sim = SimulationWithAnalytics(
                **sim_kwargs,
            )

            # Apply severity/treatment via wrappers (do not modify core API).
            try:
                apply_severity_to_sim(sim, params.severity, params.severity_profile)
            except Exception as e:  # noqa: BLE001
                ctx.log(f"Severity application failed (continuing): {e}", "WARN")

            if params.treatment_name and params.treatment_name != "None":
                try:
                    apply_treatment(sim, params.treatment_name, params.intensity, params.dosage, params.frequency)
                except Exception as e:  # noqa: BLE001
                    ctx.log(f"Treatment application failed (continuing): {e}", "WARN")

            # Cooperative run loop (avoids GUI freezing; supports cancel).
            steps = int(getattr(sim, "steps", int(params.duration / params.dt)))
            t = 0.0
            for i in range(steps):
                if i % 100 == 0:
                    ctx.check_cancelled()
                    pct = int((i / max(1, steps)) * 100)
                    ctx.progress(pct, f"Simulating… {pct}%")
                sim.step(t)
                t += params.dt

            ctx.progress(100, "Simulation complete.")

            # Save run (atomic best-effort): write into a temp folder then move into place.
            out_root = self._settings.runs_root
            out_root.mkdir(parents=True, exist_ok=True)
            run_name = f"run_{_safe_ts()}_seed{params.seed}"
            final_dir = (out_root / run_name).resolve()
            tmp_dir = (out_root / f".tmp_{run_name}").resolve()
            # Clean up any stale temp folder from a previous crash.
            if tmp_dir.exists():
                try:
                    import shutil

                    shutil.rmtree(tmp_dir, ignore_errors=True)
                except Exception:
                    pass
            tmp_dir.mkdir(parents=True, exist_ok=True)

            sim.save_run(tmp_dir)
            # Export REQUIRED truthful 3D visualization artifacts.
            # Non-negotiable: no fallbacks, no sampling for neuron coordinates.
            viz_error: str | None = None
            try:
                from brain_sim.network_viz import export_viz_artifacts, VizCaps  # local import
                caps = VizCaps(
                    max_neurons_saved=max(10000, int(getattr(sim, "neurons", self._settings.max_neurons) or self._settings.max_neurons)),
                    max_edges_saved=250000,
                )
                export_viz_artifacts(sim, tmp_dir, caps=caps)
            except Exception as e:  # noqa: BLE001
                # The run is still saved, but the 3D viewer must fail loudly rather than inventing a fallback.
                viz_error = (
                    "The simulation finished and the run was saved, but exporting the REQUIRED 3D visualization artifacts failed.\n\n"
                    "This project forbids fallback or placeholder visualizations. As a result, the 3D viewer will not render this run until export succeeds.\n\n"
                    f"Error: {e}\n\n"
                    "Install the 3D extras and run again."
                )
                ctx.log(f"Visualization export failed: {e}", "ERROR")
                try:
                    (tmp_dir / "viz_export_error.txt").write_text(str(e), encoding="utf-8")
                except Exception:
                    pass


            # Add env.json with provenance (best-effort)
            try:
                env = {
                    "seed": params.seed,
                    "dt": params.dt,
                    "duration": params.duration,
                    "neuron_scale": params.neuron_scale,
                    "physiology_time_scale": params.physiology_time_scale,
                    "learning_mode": bool(getattr(params, "learning_mode", False)),
                    "severity": params.severity,
                    "severity_profile": params.severity_profile,
                    "treatment_name": params.treatment_name,
                    "treatment": {
                        "intensity": params.intensity,
                        "dosage": params.dosage,
                        "frequency": params.frequency,
                    },
                }
                (tmp_dir / "env.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
            except Exception:  # noqa: BLE001
                pass

            # Finalize the run folder atomically (best effort).
            # If we cannot move, keep tmp_dir and surface the error.
            try:
                if final_dir.exists():
                    # Extremely unlikely due to timestamp, but be safe.
                    final_dir = final_dir.with_name(final_dir.name + "_dup")
                import shutil

                shutil.move(str(tmp_dir), str(final_dir))
            except Exception as e:  # noqa: BLE001
                ctx.log(f"Failed to finalize run directory (leaving temp folder): {e}", "ERROR")
                # Keep tmp_dir as the run_dir so the user can recover artifacts.
                final_dir = tmp_dir

            data = SimulationData.from_sim(sim)
            # Critical for truthful 3D viz: NetworkVizData.from_simdata requires a run_dir so
            # it can load exported viz artifacts (viz_regions.npz, viz_coords_full.npz, ...).
            # When SimulationData is built from an in-memory simulation, attach the saved run_dir.
            try:
                data.run_dir = str(final_dir)
            except Exception:
                # Worst case: add attribute dynamically
                try:
                    setattr(data, "run_dir", str(final_dir))
                except Exception:
                    pass
            return {
                "run_dir": final_dir,
                "data": data,
                "auto_analyze": self.page_sim.auto_analyze(),
                "viz_error": viz_error,
            }

        w = FunctionWorker(_run, name="run_sim")
        w.signals.log.connect(self._append_log)
        w.signals.progress.connect(self._set_progress)
        w.signals.error.connect(lambda m, tb: self._error("Simulation failed", m, tb))
        w.signals.cancelled.connect(lambda: self._info("Simulation cancelled."))
        w.signals.result.connect(self._on_sim_finished)
        w.signals.finished.connect(lambda: self.page_sim.set_running(False))
        self._taskman.start(w)

    def _on_sim_finished(self, payload: Dict[str, Any]) -> None:
        try:
            import time as _time

            self._last_run_finish_ts = _time.time()
        except Exception:
            pass
        self.current_run_dir = Path(payload["run_dir"])
        self.current_data = payload["data"]
        self.current_result = None
        self.page_sim.set_run_artifacts_available(True)
        # Push context to analytics/3D views immediately so the user can inspect the
        # truthful 3D network for this run without having to manually load the run.
        try:
            self.page_analytics.set_plot_context(self.current_data, self.current_result)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.page_ai.set_current_run(self.current_run_dir)
        except Exception:  # noqa: BLE001
            pass
        self._info(f"Saved run to: {self.current_run_dir}")
        if payload.get("viz_error"):
            try:
                show_error(self, "Visualization export failed", "The run completed, but visualization artifacts could not be exported.", details=str(payload.get("viz_error")))
            except Exception:
                pass
        if payload.get("auto_analyze"):
            self._analyze_current_async()

    # ---------- Analytics ----------
    def _load_toml_into_editor(self, path: Path) -> None:
        try:
            txt = Path(path).read_text(encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            self._error("Load config failed", str(e))
            return
        self.page_analytics.set_toml_text(txt)
        self._info(f"Loaded config: {path}")

    def _save_editor_toml(self, path: Path) -> None:
        try:
            Path(path).write_text(self.page_analytics.txt_toml.toPlainText(), encoding="utf-8")  # noqa: SLF001
        except Exception as e:  # noqa: BLE001
            self._error("Save config failed", str(e))
            return
        self._info(f"Saved config: {path}")

    def _analyze_current_async(self) -> None:
        if self.current_data is None:
            self._error("No data", "Load a run or run a simulation first.")
            return

        # default: run all metrics with defaults
        def _run(ctx):
            ctx.log("Running analytics (default)…")
            res = run_analytics(self.current_data, metrics=None, overrides=None)
            # Mark selection for methods-grade schema export.
            try:
                res.misc = dict(res.misc or {})
                res.misc["analytics_config_used"] = {
                    "metrics": "ALL",
                    "overrides": {},
                }
            except Exception:
                pass
            return res

        self._run_analytics_worker(_run, "analyze_default")

    def _run_analytics_from_ui_async(self, req: Dict[str, Any]) -> None:
        if self.current_data is None:
            self._error("No data", "Load a run or run a simulation first.")
            return

        metrics = req.get("metrics") or None
        overrides = req.get("overrides") or None

        # Apply global caps from settings if not provided.
        overrides = dict(overrides or {})
        for m, params in list(overrides.items()):
            params = dict(params)
            params.setdefault("max_neurons", self._settings.max_neurons)
            params.setdefault("max_pairs", self._settings.max_pairs)
            params.setdefault("max_points", self._settings.max_points)
            overrides[m] = params

        def _run(ctx):
            ctx.log(f"Running analytics: {metrics or 'ALL'}")
            res = run_analytics(self.current_data, metrics=metrics, overrides=overrides)
            # Persist the exact selection/overrides used (no secrets).
            try:
                res.misc = dict(res.misc or {})
                res.misc["analytics_config_used"] = {
                    "metrics": list(metrics) if metrics is not None else "ALL",
                    "overrides": overrides,
                }
            except Exception:
                pass
            return res

        self._run_analytics_worker(_run, "analyze_ui")

    # ---------- New analytics suites (orchestrator-based) ----------
    def _run_suites_from_ui_async(self, req: Dict[str, Any]) -> None:
        if self.current_data is None:
            self._error("No data", "Load a run or run a simulation first.")
            return
        if self.current_run_dir is None:
            self._error("No run directory", "Suites write artifacts to a run directory. Load a run or run a simulation first.")
            return

        analyses = list(req.get("analyses") or [])
        context = dict(req.get("context") or {})
        # Provide treatment trace if available for phase analyses.
        if getattr(self.current_data, "treatment_trace", None) is not None:
            context.setdefault("treatment_trace", self.current_data.treatment_trace)

        records = dict(self.current_data.records or {})
        spikes = getattr(self.current_data, "spikes", None)
        cfg = dict(self.current_data.config or {})
        run_dir = Path(self.current_run_dir).resolve()

        def _run(ctx):
            from brain_sim.analytics.orchestrator import run_analytics as run_suites

            ctx.log(f"Running suites: {', '.join(analyses) if analyses else 'default'}")
            res = run_suites(run_dir, records, spikes, cfg, analyses=analyses, context=context)
            return res

        def _on_done(res):
            try:
                # show a concise summary
                lines = [f"Suites OK: {res.ok}", f"Run dir: {res.run_dir}", ""]
                for o in res.analyses:
                    if o.ok:
                        lines.append(f"✅ {o.name}")
                    else:
                        lines.append(f"❌ {o.name}: {o.error}")
                self.page_analytics.set_summary("\n".join(lines))
            except Exception:
                pass

            # Load validation JSON into panel
            try:
                import json

                vp = Path(res.validation_path)
                txt = json.dumps(json.loads(vp.read_text(encoding="utf-8")), indent=2)
                self.page_analytics.set_validation_text(txt)
            except Exception as e:  # noqa: BLE001
                self.page_analytics.set_validation_text(f"Failed to read validation: {e}")

            self._info("Suites complete.")

        w = FunctionWorker(_run, name="analytics_suites")
        w.signals.log.connect(self._append_log)
        w.signals.progress.connect(self._set_progress)
        w.signals.error.connect(lambda m, tb: self._error("Suites failed", m, tb))
        w.signals.result.connect(_on_done)
        self._taskman.start(w)

    def _compare_runs_from_ui_async(self, _req: Dict[str, Any]) -> None:
        # Pick baseline and condition run directories.
        from PyQt5.QtWidgets import QFileDialog

        runs_root = str(self._settings.runs_root)
        bdir = QFileDialog.getExistingDirectory(self, "Select BASELINE run directory", runs_root)
        if not bdir:
            return
        cdir = QFileDialog.getExistingDirectory(self, "Select CONDITION run directory", runs_root)
        if not cdir:
            return

        out_root = self._settings.runs_root
        out_root.mkdir(parents=True, exist_ok=True)
        out_dir = (out_root / f"compare_{_safe_ts()}").resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        def _run(ctx):
            from brain_sim.analytics_core import SimulationData
            from brain_sim.analytics.orchestrator import run_analytics as run_suites

            ctx.log(f"Loading baseline run: {bdir}")
            bdata = SimulationData.from_run_dir(Path(bdir))
            ctx.log(f"Loading condition run: {cdir}")
            cdata = SimulationData.from_run_dir(Path(cdir))

            context = {
                "baseline_records": dict(bdata.records or {}),
                "condition_records": dict(cdata.records or {}),
            }
            # store provenance refs
            cfg = {
                "baseline_run": str(Path(bdir).resolve()),
                "condition_run": str(Path(cdir).resolve()),
            }
            return run_suites(out_dir, dict(cdata.records or {}), cdata.spikes, cfg, analyses=["comparison_effects"], context=context)

        def _on_done(res):
            try:
                self.page_analytics.set_summary(
                    f"Compare complete. Output: {res.run_dir}\n\nSee analysis_comparison_effects.json and comparison_summary.md"
                )
            except Exception:
                pass
            try:
                import json

                vp = Path(res.validation_path)
                txt = json.dumps(json.loads(vp.read_text(encoding="utf-8")), indent=2)
                self.page_analytics.set_validation_text(txt)
            except Exception as e:  # noqa: BLE001
                self.page_analytics.set_validation_text(f"Failed to read validation: {e}")
            self._info("Compare runs complete.")

        w = FunctionWorker(_run, name="compare_runs")
        w.signals.log.connect(self._append_log)
        w.signals.progress.connect(self._set_progress)
        w.signals.error.connect(lambda m, tb: self._error("Compare failed", m, tb))
        w.signals.result.connect(_on_done)
        self._taskman.start(w)

    def _run_analytics_worker(self, fn, name: str) -> None:
        w = FunctionWorker(fn, name=name)
        w.signals.log.connect(self._append_log)
        w.signals.progress.connect(self._set_progress)
        w.signals.error.connect(lambda m, tb: self._error("Analytics failed", m, tb))
        w.signals.result.connect(self._on_analytics_finished)
        self._taskman.start(w)

    def _on_analytics_finished(self, res: AnalyticsResult) -> None:
        self.current_result = res
        # Save to run dir if available
        if self.current_run_dir is not None:
            try:
                save_analytics(res, self.current_run_dir)
                self._append_log(f"Saved analytics to {self.current_run_dir}", "INFO")
            except Exception as e:  # noqa: BLE001
                self._append_log(f"Failed to save analytics: {e}", "WARN")

        d = res.to_dict()
        h = _stable_hash(d)
        summary = f"Result hash: {h}\nSchema: {res.schema_version}\n\n"
        # include a few headline metrics
        summary += "Region metrics:\n"
        for k in list(res.region_metrics.keys())[:10]:
            summary += f"  - {humanize_key(k)}\n"
        summary += "\nTime series:\n"
        for k in list(res.time_series.keys())[:10]:
            summary += f"  - {humanize_key(k)}\n"
        if getattr(res, "treatment_effects", None):
            summary += f"\nTreatment effects: {len(res.treatment_effects)} entries\n"
        self.page_analytics.set_summary(summary)
        try:
            self.page_analytics.set_plot_context(self.current_data, res)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.page_ai.set_current_run(self.current_run_dir)
        except Exception:  # noqa: BLE001
            pass
        self._info("Analytics complete.")

    # ---------- Aggregation ----------
    def _aggregate_async(self, payload: Dict[str, Any]) -> None:
        run_dirs = [Path(p).resolve() for p in (payload.get("run_dirs") or [])]
        if not run_dirs:
            self._error("No runs selected", "Add at least one run directory to aggregate.")
            return

        cfg_path = payload.get("config_path")
        cfg: Optional[AnalyticsConfig] = None
        if cfg_path:
            try:
                cfg = load_analytics_config(cfg_path)
            except Exception as e:  # noqa: BLE001
                self._error("Config error", str(e))
                return

        # If no config file, attempt to parse from Analytics TOML editor if present.
        if cfg is None:
            try:
                cfg = AnalyticsConfig.from_toml_str(self.page_analytics.txt_toml.toPlainText())  # type: ignore[attr-defined]
            except Exception:
                cfg = AnalyticsConfig(metrics=None, params={})

        def _run(ctx):
            ctx.log(f"Aggregating {len(run_dirs)} runs…")
            grp = aggregate_runs([str(p) for p in run_dirs], cfg)
            return grp

        w = FunctionWorker(_run, name="aggregate")
        w.signals.log.connect(self._append_log)
        w.signals.progress.connect(self._set_progress)
        w.signals.error.connect(lambda m, tb: self._error("Aggregate failed", m, tb))
        w.signals.result.connect(self._on_aggregate_finished)
        self._taskman.start(w)

    def _on_aggregate_finished(self, grp: Any) -> None:
        self.current_group_result = grp
        # best-effort summary
        summary = "Aggregation complete.\n"
        try:
            summary += f"Runs: {len(getattr(grp, 'runs', []))}\n"
            summary += f"Region metrics aggregated: {len(getattr(grp, 'region_metrics', {}) or {})}\n"
        except Exception:  # noqa: BLE001
            pass
        self.page_compare.set_summary(summary)
        try:
            self.page_ai.set_current_run(self.current_run_dir)
        except Exception:  # noqa: BLE001
            pass
        self._info("Aggregation complete.")

    # ---------- Compare overlays ----------
    def _overlay_async(self, payload: Dict[str, Any]) -> None:
        """Asynchronously load and plot an overlay of a metric across runs."""
        run_dirs = [Path(p).resolve() for p in (payload.get("run_dirs") or [])]
        metric = str(payload.get("metric") or "anxiety_index").strip()

        if not run_dirs:
            self._error("No runs selected", "Add at least one run directory to plot.")
            return

        def _run(ctx):
            ctx.log(f"Overlay plot: {metric} across {len(run_dirs)} runs")
            curves = []
            # Load each run curve (truthful; fail loudly on missing data).
            for i, rd in enumerate(run_dirs, start=1):
                ctx.progress(int(100 * (i - 1) / max(1, len(run_dirs))), f"Loading {rd.name}…")
                t, y = _load_records_curve(rd, metric)
                curves.append((rd.name, t, y))
            ctx.progress(100, "Overlay ready")
            return metric, curves

        w = FunctionWorker(_run, name="overlay")
        w.signals.log.connect(self._append_log)
        w.signals.progress.connect(self._set_progress)
        w.signals.error.connect(lambda m, tb: self._error("Overlay failed", m, tb))
        w.signals.result.connect(self._on_overlay_finished)
        self._taskman.start(w)

    def _on_overlay_finished(self, result) -> None:
        try:
            metric, curves = result
        except Exception:  # noqa: BLE001
            self._error("Overlay failed", "Unexpected overlay result payload.")
            return

        try:
            self.page_compare.set_overlay(curves, metric)
            self.page_compare.set_summary(
                "Overlay plot ready.\n" + "\n".join([f"- {lbl}: {len(t)} points" for lbl, t, _y in curves])
            )
            self._info("Overlay plot updated.")
        except Exception as e:  # noqa: BLE001
            self._error("Overlay failed", str(e))

    # ---------- Export ----------
    def _export_bundle_async(self, payload: Dict[str, Any]) -> None:
        out_dir = Path(payload["out_dir"]).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        def _run(ctx):
            ctx.log(f"Exporting bundle to {out_dir}")
            # Save analytics if present
            if self.current_result is not None:
                save_analytics(self.current_result, out_dir)
            # Save group result (json)
            if self.current_group_result is not None:
                try:
                    (out_dir / "group_analytics.json").write_text(
                        json.dumps(self.current_group_result.to_dict(), indent=2), encoding="utf-8"
                    )
                except Exception:
                    # fallback repr
                    (out_dir / "group_analytics.txt").write_text(repr(self.current_group_result), encoding="utf-8")

            # Export metadata (scope disclaimer + versioning)
            try:
                meta = {
                    'schema_version': 1,
                    'non_clinical_notice_acknowledged': bool(payload.get('non_clinical_notice_acknowledged', False)),
                    'model_version': getattr(__import__('brain_sim'), '__version__', ''),
                }
                # Best-effort git commit (editable installs)
                try:
                    import subprocess
                    repo_root = Path(__file__).resolve().parents[2]
                    cp = subprocess.run(['git','rev-parse','HEAD'], cwd=str(repo_root), capture_output=True, text=True)
                    if cp.returncode == 0:
                        meta['git_commit'] = cp.stdout.strip()
                except Exception:
                    pass
                (out_dir / 'export_meta.json').write_text(json.dumps(meta, indent=2, sort_keys=True), encoding='utf-8')
            except Exception as e:
                ctx.log(f'WARN: failed to write export_meta.json: {e}')

            ctx.progress(100, "Export complete.")
            return str(out_dir)

        w = FunctionWorker(_run, name="export")
        w.signals.log.connect(self._append_log)
        w.signals.progress.connect(self._set_progress)
        w.signals.error.connect(lambda m, tb: self._error("Export failed", m, tb))
        w.signals.result.connect(lambda p: self.page_export.set_status(f"Exported bundle to: {p}"))
        self._taskman.start(w)


def _safe_ts() -> str:
    import datetime as _dt

    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")