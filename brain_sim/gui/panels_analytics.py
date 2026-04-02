"""Analytics configuration and execution panel."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QAbstractItemView,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QFileDialog,
    QLineEdit,
    QTabWidget,
)

from brain_sim.analytics_config import AnalyticsConfig
from brain_sim.analytics_registry import ANALYTICS_REGISTRY

from brain_sim.gui.plot_widgets import PlotCanvas
from brain_sim.gui.network_3d import Network3DWidget
from brain_sim.gui.network_3d_view import BrainNetwork3DView
from .typography import apply_typography_recursive
from .text_utils import humanize_key
from brain_sim.science.schema import PERSISTENT_UI_DISCLAIMER



class AnalyticsPanel(QWidget):
    """Select metrics, edit params, and run analytics on loaded data.

    This widget is UI-only; it emits signals and lets the controller decide
    where data comes from (live sim vs run dir) and where to save outputs.
    """

    run_analytics_clicked = pyqtSignal(object)  # dict with keys: metrics, overrides, config(optional)
    run_suites_clicked = pyqtSignal(object)  # dict with keys: analyses, context(optional)
    compare_runs_clicked = pyqtSignal(object)  # controller opens pickers
    load_config_clicked = pyqtSignal(object)  # Path
    save_config_clicked = pyqtSignal(object)  # Path

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        root = QVBoxLayout()
        self.setLayout(root)
        apply_typography_recursive(self)

        # Persistent scientific disclaimer (Global Spec A)
        info = QLabel(PERSISTENT_UI_DISCLAIMER)
        info.setWordWrap(True)
        info.setProperty("role", "caption")
        info.setStyleSheet(
            "padding: 6px; border: 1px solid rgba(0,0,0,0.15); border-radius: 6px; "
            "background: rgba(255, 243, 205, 0.65);"
        )
        root.addWidget(info)

        # Top controls
        top = QHBoxLayout()
        self.combo_level = QComboBox()
        # Display labels should be user-facing (capitalized), but internal logic
        # should remain case-insensitive.
        self.combo_level.addItems(["All", "Simple", "Intermediate", "Advanced"])
        self.btn_select_recommended = QPushButton("Recommended metrics")
        self.btn_clear = QPushButton("Clear selection")
        lbl_level = QLabel("Metric level:")
        lbl_level.setStyleSheet("font-weight: bold;")
        top.addWidget(lbl_level)
        top.addWidget(self.combo_level)
        top.addStretch(1)
        top.addWidget(self.btn_select_recommended)
        top.addWidget(self.btn_clear)
        root.addLayout(top)

        splitter = QSplitter()
        root.addWidget(splitter, 1)

        # Left: metric list
        left = QWidget()
        left_l = QVBoxLayout()
        left.setLayout(left_l)

        # Metrics list (kept compact; users can filter by metric level)
        self.list_metrics = QListWidget()
        self.list_metrics.setSelectionMode(QAbstractItemView.SingleSelection)
        left_l.addWidget(QLabel("Analytics metrics"))
        left_l.addWidget(self.list_metrics, 0)
        # Make metrics take less vertical space; suites below can take the rest.
        self.list_metrics.setMaximumHeight(220)

        # Analytics suites (orchestrator-based) — placed below metrics and allowed to expand
        self.lbl_suites = QLabel("Analytics suites")
        self.lbl_suites.setToolTip(
            "Run curated analytics suites that write reproducible artifacts into the current run folder.\n"
            "Hover a suite name for details."
        )
        left_l.addWidget(self.lbl_suites)
        self.list_suites = QListWidget()
        self.list_suites.setSelectionMode(QAbstractItemView.NoSelection)
        left_l.addWidget(self.list_suites, 1)

        suites_btns = QHBoxLayout()
        self.btn_run_suites = QPushButton("Run suites")
        self.btn_run_suites.setProperty("primary", True)
        self.btn_compare_runs = QPushButton("Compare runs…")
        self.btn_open_output = QPushButton("Open run folder")
        suites_btns.addWidget(self.btn_run_suites)
        suites_btns.addWidget(self.btn_compare_runs)
        suites_btns.addWidget(self.btn_open_output)
        left_l.addLayout(suites_btns)

        # Keep the panel uncluttered; suite tooltips provide details.
        self.lbl_suite_hint = None

        # Right: editor + TOML
        right = QWidget()
        right_l = QVBoxLayout()
        right.setLayout(right_l)

        self.tabs = QTabWidget()
        # Tabs: keep selected tab readable even when it becomes bold.
        # Use scroll buttons when the window is narrow so labels don't clip.
        self.tabs.setUsesScrollButtons(True)
        tb = self.tabs.tabBar()
        tb.setElideMode(Qt.ElideNone)
        tb.setExpanding(False)
        tb.setDocumentMode(True)
        tb.setMinimumHeight(34)
        right_l.addWidget(self.tabs, 1)

        # Params tab
        params_tab = QWidget()
        params_l = QVBoxLayout()
        params_tab.setLayout(params_l)
        self.lbl_metric_desc = QLabel("Select a metric to edit its parameters.")
        self.lbl_metric_desc.setWordWrap(True)
        params_l.addWidget(self.lbl_metric_desc)

        self.params_form = QWidget()
        self.params_form_layout = QFormLayout()
        self.params_form.setLayout(self.params_form_layout)
        params_l.addWidget(self.params_form)
        params_l.addStretch(1)
        self.tabs.addTab(params_tab, "Parameters")

        # TOML tab
        toml_tab = QWidget()
        toml_l = QVBoxLayout()
        toml_tab.setLayout(toml_l)

        self.txt_toml = QTextEdit()
        self.txt_toml.setPlaceholderText(
            "[analytics]\nmetrics = [\"<metric_key>\"]\n\n"
            "[analytics.params.<metric_key>]\n<parameter> = <value>\n"
        )
        toml_l.addWidget(self.txt_toml, 1)

        toml_btns = QHBoxLayout()
        self.btn_load_toml = QPushButton("Load TOML…")
        self.btn_save_toml = QPushButton("Save TOML…")
        self.btn_apply_toml = QPushButton("Apply TOML to UI")
        self.btn_generate_toml = QPushButton("Generate TOML from UI")
        toml_btns.addWidget(self.btn_load_toml)
        toml_btns.addWidget(self.btn_save_toml)
        toml_btns.addStretch(1)
        toml_btns.addWidget(self.btn_apply_toml)
        toml_btns.addWidget(self.btn_generate_toml)
        toml_l.addLayout(toml_btns)
        self.tabs.addTab(toml_tab, "TOML config")

        # Summary tab
        summary_tab = QWidget()
        summary_l = QVBoxLayout()
        summary_tab.setLayout(summary_l)

        self.lbl_known_limits = QLabel(
            "Known limitations: metrics are schematic proxies; results depend on model settings and seed. "
            "Treat analyses as hypothesis generators, not clinical inference."
        )
        self.lbl_known_limits.setWordWrap(True)
        self.lbl_known_limits.setProperty("role", "caption")
        summary_l.addWidget(self.lbl_known_limits)

        self.txt_summary = QTextEdit()
        self.txt_summary.setReadOnly(True)
        summary_l.addWidget(self.txt_summary, 1)

        summary_l.addWidget(QLabel("Validation / warnings"))
        self.txt_validation = QTextEdit()
        self.txt_validation.setReadOnly(True)
        self.txt_validation.setPlaceholderText("analytics_validation.json will appear here after running suites")
        summary_l.addWidget(self.txt_validation, 1)
        self.tabs.addTab(summary_tab, "Last result summary")

        # Plots tab (optional matplotlib embedding)
        plots_tab = QWidget()
        plots_l = QVBoxLayout()
        plots_tab.setLayout(plots_l)

        self.lbl_plot_hint = QLabel(
            "Render plots from the loaded run data and/or the last analytics result. "
            "If matplotlib is not installed, this panel will show a placeholder."
        )
        self.lbl_plot_hint.setWordWrap(True)
        plots_l.addWidget(self.lbl_plot_hint)

        controls = QHBoxLayout()
        self.combo_plot_kind = QComboBox()
        self.combo_plot_kind.addItems(["Spike raster (t vs gid)", "Time series", "Region summary bars", "Matrix heatmap"])
        self.combo_plot_metric = QComboBox()
        self.chk_overlay_phases = QCheckBox("Overlay treatment phases")
        self.chk_overlay_phases.setChecked(True)

        self.btn_render_plot = QPushButton("Render plot")
        self.btn_render_plot.setProperty("primary", True)
        self.btn_save_plot = QPushButton("Export plot…")

        lbl_pt = QLabel("Plot type:")
        lbl_pt.setStyleSheet("font-weight: bold;")
        controls.addWidget(lbl_pt)
        controls.addWidget(self.combo_plot_kind)
        lbl_pm = QLabel("Metric:")
        lbl_pm.setStyleSheet("font-weight: bold;")
        controls.addWidget(lbl_pm)
        controls.addWidget(self.combo_plot_metric, 1)
        controls.addWidget(self.chk_overlay_phases)
        controls.addWidget(self.btn_render_plot)
        controls.addWidget(self.btn_save_plot)
        plots_l.addLayout(controls)

        self.plot_canvas = PlotCanvas()
        plots_l.addWidget(self.plot_canvas, 1)

        self.tabs.addTab(plots_tab, "Plots")

        # 3D Brain Network tab (optional PyVista/VTK via pyvistaqt)
        net_tab = QWidget()
        net_l = QVBoxLayout(net_tab)
        try:
            from brain_sim.gui.panels_network_inspector import NetworkInspectorPanel

            split3d = QSplitter(Qt.Horizontal)
            self.brain3d = BrainNetwork3DView()
            split3d.addWidget(self.brain3d)
            self.net_inspector = NetworkInspectorPanel()
            self.net_inspector.bind_view(self.brain3d)
            split3d.addWidget(self.net_inspector)
            split3d.setStretchFactor(0, 4)
            split3d.setStretchFactor(1, 2)
            net_l.addWidget(split3d, 1)
        except Exception:
            # Fallback: view only
            self.brain3d = BrainNetwork3DView()
            net_l.addWidget(self.brain3d, 1)
            self.net_inspector = None
        self.tabs.addTab(net_tab, "3D Brain Network")

        # 3D correlation graph (VTK/PyVista backend - same stack as Brain Network)
        net2_tab = QWidget()
        net2_l = QVBoxLayout(net2_tab)
        self.network3d = Network3DWidget()
        net2_l.addWidget(self.network3d, 1)
        self.tabs.addTab(net2_tab, "3D Correlation Graph")


        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)

        # Bottom actions
        bottom = QHBoxLayout()
        self.btn_run = QPushButton("Run selected analytics")
        self.btn_run.setProperty("primary", True)
        self.btn_run.setEnabled(True)
        bottom.addStretch(1)
        bottom.addWidget(self.btn_run)
        root.addLayout(bottom)

        # internal state
        # Store parameter *values* per metric, not widget refs.
        # Widgets in the form are destroyed/rebuilt when switching metrics; keeping
        # QLineEdit objects across rebuilds causes 'wrapped C/C++ object ... deleted'.
        self._param_values: Dict[str, Dict[str, str]] = {}
        self._current_metric: Optional[str] = None
        self._current_param_editors: Dict[str, QLineEdit] = {}
        self._plot_data = None  # SimulationData
        self._plot_result = None  # AnalyticsResult

        # wiring
        self.combo_level.currentTextChanged.connect(self._rebuild_metrics)
        self.list_metrics.currentItemChanged.connect(self._on_metric_selected)
        self.btn_clear.clicked.connect(self._clear_selection)
        self.btn_select_recommended.clicked.connect(self._select_recommended)

        self.btn_load_toml.clicked.connect(self._choose_load_toml)
        self.btn_save_toml.clicked.connect(self._choose_save_toml)
        self.btn_apply_toml.clicked.connect(self._apply_toml)
        self.btn_generate_toml.clicked.connect(self._generate_toml)

        self.btn_run.clicked.connect(self._emit_run)

        # suites wiring
        self.btn_run_suites.clicked.connect(self._emit_run_suites)
        self.btn_compare_runs.clicked.connect(lambda: self.compare_runs_clicked.emit({}))
        self.btn_open_output.clicked.connect(self._open_output_folder)

        # plot wiring
        self.combo_plot_kind.currentTextChanged.connect(self._refresh_plot_metric_choices)
        self.btn_render_plot.clicked.connect(self._render_plot)
        self.btn_save_plot.clicked.connect(self._save_plot)
        self._refresh_plot_metric_choices()

        self._rebuild_metrics()
        self._load_suites_into_ui()

    def set_summary(self, text: str) -> None:
        self.txt_summary.setPlainText(text)

    def set_validation_text(self, text: str) -> None:
        try:
            self.txt_validation.setPlainText(text)
        except Exception:
            pass

    def _load_suites_into_ui(self) -> None:
        """Populate the suites checklist from the new analytics orchestrator registry."""
        try:
            from brain_sim.analytics.registry import get, list_names
            from brain_sim.gui.ui_strings import UIStrings

            names = list(list_names())
        except Exception:
            names = []

        self.list_suites.clear()
        for n in names:
            display = UIStrings.SUITE_LABELS.get(n, n.replace("_", " ").title())
            it = QListWidgetItem(display)
            it.setData(Qt.UserRole, n)  # keep internal name for execution
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Unchecked)

            # Hover help (suite description + expected artifacts)
            try:
                spec = get(n).spec
                tip_lines = [spec.description.strip()] if spec.description else []
                if spec.outputs:
                    tip_lines.append("Writes: " + ", ".join(spec.outputs))
                it.setToolTip("\n".join(tip_lines) if tip_lines else display)
            except Exception:
                it.setToolTip(display)

            # helpful defaults
            if n in {"comparison_effects", "dynamics", "network_metrics"}:
                it.setCheckState(Qt.Checked)
            self.list_suites.addItem(it)

    def _emit_run_suites(self) -> None:
        analyses: List[str] = []
        for i in range(self.list_suites.count()):
            it = self.list_suites.item(i)
            if it.checkState() == Qt.Checked:
                internal = it.data(Qt.UserRole)
                analyses.append(str(internal) if internal else it.text())

        if not analyses:
            self.set_validation_text("No suites selected. Check at least one suite.")
            return

        self.run_suites_clicked.emit({"analyses": analyses, "context": {}})

    def _open_output_folder(self) -> None:
        """Open the most relevant output folder in the OS file explorer.

        Priority:
        1) the currently loaded run directory (plot context)
        2) the most recent run directory we have seen
        """
        run_dir = None
        if getattr(self, "_plot_data", None) is not None:
            run_dir = getattr(self._plot_data, "run_dir", None)
        if run_dir is None and getattr(self, "_plot_result", None) is not None:
            run_dir = getattr(self._plot_result, "run_dir", None)
        if run_dir is None:
            run_dir = getattr(self, "_last_run_dir", None)

        if not run_dir:
            self.set_validation_text("No run folder is currently loaded yet.")
            return

        try:
            import os, sys, subprocess
            path = str(run_dir)
            if sys.platform.startswith("win"):
                os.startfile(path)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", path])
            else:
                subprocess.Popen(["xdg-open", path])
        except Exception as e:
            self.set_validation_text(f"Failed to open folder: {e}")


    def _metric_meta(self, name: str) -> Dict[str, Any]:
        """Return metric metadata as a plain dict for UI consumption.

        Registry metadata is stored as a :class:`~brain_sim.analytics_registry.MetricMeta`
        dataclass (attached to the metric function as ``_analytics_meta``).
        Older UI code expects a mapping with ``.get``.
        """
        fn = ANALYTICS_REGISTRY[name]
        meta = getattr(fn, "_analytics_meta", None)
        if meta is None:
            return {}
        # Support both dict-style and MetricMeta dataclass-style metadata.
        if isinstance(meta, dict):
            return dict(meta)
        # Dataclass / simple object
        d: Dict[str, Any] = {}
        for key in (
            "name",
            "level",
            "description",
            "definition",
            "units",
            "windowing",
            "limitations",
            "expected_ranges",
            "references",
            "completeness",
            "default_config",
            "param_specs",
        ):
            if hasattr(meta, key):
                val = getattr(meta, key)
                # Dataclasses: keep UI consumption simple (plain dicts)
                if key == "param_specs" and isinstance(val, dict):
                    out_specs = {}
                    for k, spec in val.items():
                        try:
                            out_specs[k] = {
                                "key": getattr(spec, "key", k),
                                "label": getattr(spec, "label", str(k)),
                                "units": getattr(spec, "units", ""),
                                "help": getattr(spec, "help", ""),
                                "type": getattr(spec, "type", "auto"),
                                "min": getattr(spec, "min", None),
                                "max": getattr(spec, "max", None),
                                "step": getattr(spec, "step", None),
                                "choices": getattr(spec, "choices", None),
                                "display_format": getattr(spec, "display_format", ""),
                                "aliases": getattr(spec, "aliases", None),
                            }
                        except Exception:
                            out_specs[k] = {"key": k, "label": str(k)}
                    d[key] = out_specs
                else:
                    d[key] = val
        return d

    def _rebuild_metrics(self) -> None:
        level = self.combo_level.currentText().strip().lower()
        self.list_metrics.clear()
        for name in sorted(ANALYTICS_REGISTRY.keys()):
            meta = self._metric_meta(name)
            mlevel = str(meta.get("level", "")).lower()
            if level != "all" and mlevel != level:
                continue
            display = humanize_key(name)
            # UI polish: metric names should stand on their own.
            # If the internal key includes a level prefix (simple_/intermediate_/advanced_),
            # the humanized label would start with "Simple/Intermediate/Advanced".
            # Remove that prefix so the list reads cleaner.
            if mlevel in ("simple", "intermediate", "advanced"):
                prefix = mlevel.capitalize() + " "
                if display.startswith(prefix):
                    display = display[len(prefix) :]
            item = QListWidgetItem(display)
            item.setData(Qt.UserRole, name)
            item.setCheckState(0)
            desc = meta.get("description") or ""
            level_label = (mlevel.capitalize() if mlevel else "Unknown")
            tip = f"{display}\nCategory: {level_label}\nInternal name: {name}"
            if desc:
                tip += f"\n\n{desc}"
            item.setToolTip(tip)
            self.list_metrics.addItem(item)

    def _clear_selection(self) -> None:
        for i in range(self.list_metrics.count()):
            self.list_metrics.item(i).setCheckState(0)

    def _select_recommended(self) -> None:
        # Heuristic: include 1-2 representative metrics per level.
        recommended = {
            "simple_firing_rates",
            "simple_spike_counts",
            "intermediate_fano_factor",
            "intermediate_isi_cv",
            "advanced_spike_entropy",
            "advanced_neuromodulator_correlation",
        }
        for i in range(self.list_metrics.count()):
            item = self.list_metrics.item(i)
            mname = item.data(Qt.UserRole) or item.text()
            item.setCheckState(2 if str(mname) in recommended else 0)

    def _on_metric_selected(self, cur: Optional[QListWidgetItem], prev: Optional[QListWidgetItem]) -> None:
        if not cur:
            return
        name = str(cur.data(Qt.UserRole) or cur.text())
        meta = self._metric_meta(name)
        desc = meta.get("description") or ""
        definition = meta.get("definition") or ""
        units = meta.get("units") or ""
        windowing = meta.get("windowing") or ""
        limitations = meta.get("limitations") or ""
        completeness = meta.get("completeness") or "partial"
        maturity_help = {
            "partial": "Implemented, but missing one or more validation or reporting elements.",
            "complete": "Fully implemented with expected validation and reporting.",
            "experimental": "Available for exploration; may change and may lack validation.",
        }
        level = meta.get("level") or ""
        title = humanize_key(name)
        level_label = str(level).capitalize() if level else ""
        html = f"<b>{title}</b>"
        if level_label:
            html += f"<br/><span style='color:#888;'>Category:</span> {level_label}"
        if units:
            html += f"<br/><span style='color:#888;'>Units:</span> {units}"
        if completeness:
            html += f"<br/><span style='color:#888;'>Maturity:</span> {str(completeness).capitalize()}"

        body = definition.strip() or desc.strip()
        if body:
            html += f"<br/><br/><b>Definition</b><br/>{body}"
        if windowing:
            html += f"<br/><br/><b>Windowing</b><br/>{windowing}"
        if limitations:
            html += f"<br/><br/><b>Limitations</b><br/>{limitations}"
        else:
            html += "<br/><br/><b>Limitations</b><br/>Schematic metric; interpret qualitatively."

        self.lbl_metric_desc.setText(html)
        try:
            key = str(completeness).strip().lower()
            tip = maturity_help.get(key, "Metric completeness indicator.")
            self.lbl_metric_desc.setToolTip(f"Maturity: {str(completeness).capitalize()}\n{tip}")
        except Exception:
            pass
        self._build_param_form(name)

    def _build_param_form(self, metric: str) -> None:
        """Build the parameter editor form for the selected metric.

        Note: editors are rebuilt per selection; store values as strings rather than
        holding widget references (Qt may delete old widgets).
        """

        self._current_metric = metric

        self._current_param_editors.clear()

        # Clear existing rows and release widgets.
        while self.params_form_layout.rowCount():
            row = self.params_form_layout.takeRow(0)
            for item in (row.labelItem, row.fieldItem):
                if item is None:
                    continue
                w = item.widget()
                if w is not None:
                    w.deleteLater()


        meta = self._metric_meta(metric)

        defaults = dict(meta.get("default_config", {}) or {})

        saved = self._param_values.get(metric, {})

        # ParameterSpec upgrade: keep serialized keys stable, but show human labels.
        # If a metric didn't provide explicit specs, the registry auto-infers them.
        param_specs = dict(meta.get("param_specs", {}) or {})


        def _set_saved(mname: str, key: str, value: str) -> None:

            self._param_values.setdefault(mname, {})[key] = value


        for k, v in sorted(defaults.items()):

            ed = QLineEdit()

            if k in saved:

                ed.setText(saved[k])

            else:

                ed.setText(json.dumps(v) if isinstance(v, (dict, list)) else str(v))

            ed.setPlaceholderText(str(type(v).__name__))

            spec = param_specs.get(k, {}) if isinstance(param_specs, dict) else {}
            label = str(spec.get("label") or k)
            units = str(spec.get("units") or "")
            help_txt = str(spec.get("help") or "")
            ui_label = f"{label} ({units})" if units else label

            tip_parts = [f"Key: {k}"]
            if help_txt:
                tip_parts.append("")
                tip_parts.append(help_txt)
            ed.setToolTip("\n".join(tip_parts))

            ed.textChanged.connect(lambda val, mname=metric, key=k: _set_saved(mname, key, val))

            lbl = QLabel(ui_label)
            lbl.setToolTip(ed.toolTip())
            self.params_form_layout.addRow(lbl, ed)

            self._current_param_editors[k] = ed


        if not defaults:

            self.params_form_layout.addRow(QLabel("No parameters for this metric."), QLabel(""))


    def _choose_load_toml(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Load analytics config", str(Path.cwd()), "TOML (*.toml);;All files (*)")
        if p:
            self.load_config_clicked.emit(Path(p))

    def _choose_save_toml(self) -> None:
        p, _ = QFileDialog.getSaveFileName(self, "Save analytics config", str(Path.cwd() / "analytics_config.toml"), "TOML (*.toml)")
        if p:
            self.save_config_clicked.emit(Path(p))

    def set_toml_text(self, text: str) -> None:
        self.txt_toml.setPlainText(text)

    def _apply_toml(self) -> None:
        try:
            cfg = AnalyticsConfig.from_toml_str(self.txt_toml.toPlainText())
        except Exception as e:  # noqa: BLE001
            self.set_summary(f"Config parse error: {e}")
            return

        # Apply selection
        selected = set(cfg.metrics or [])
        for i in range(self.list_metrics.count()):
            it = self.list_metrics.item(i)
            mname = str(it.data(Qt.UserRole) or it.text())
            it.setCheckState(2 if mname in selected else 0)

        # Apply params (store values; rebuild current form if needed)
        for m, params in (cfg.params or {}).items():
            if m not in ANALYTICS_REGISTRY:
                continue
            store = self._param_values.setdefault(m, {})
            for k, v in params.items():
                store[k] = json.dumps(v) if isinstance(v, (dict, list)) else str(v)

        # If the currently-selected metric has params, refresh the form so the user sees them.
        cur_item = self.list_metrics.currentItem()
        cur = str(cur_item.data(Qt.UserRole) or cur_item.text()) if cur_item else None
        if cur:
            self._build_param_form(cur)

        self.set_summary("Applied TOML config to UI.")
    def _generate_toml(self) -> None:
        req = self._build_request()
        cfg = AnalyticsConfig(metrics=req["metrics"], params=req["overrides"])
        self.txt_toml.setPlainText(cfg.to_toml())

    def _build_request(self) -> Dict[str, Any]:
        metrics: List[str] = []
        overrides: Dict[str, Dict[str, Any]] = {}
        for i in range(self.list_metrics.count()):
            it = self.list_metrics.item(i)
            if it.checkState() == 2:
                name = str(it.data(Qt.UserRole) or it.text())
                metrics.append(name)
                eds = self._param_values.get(name)
                if eds:
                    params: Dict[str, Any] = {}
                    for k, txt in eds.items():
                        txt = (txt or "").strip()
                        if txt == "":
                            continue
                        # Best effort parsing: JSON first, then float/int, else string.
                        try:
                            params[k] = json.loads(txt)
                        except Exception:  # noqa: BLE001
                            try:
                                if "." in txt or "e" in txt.lower():
                                    params[k] = float(txt)
                                else:
                                    params[k] = int(txt)
                            except Exception:  # noqa: BLE001
                                params[k] = txt
                    if params:
                        overrides[name] = params
        if not metrics:
            metrics = []  # controller may interpret empty as "run all"
        return {"metrics": metrics, "overrides": overrides}

    def _emit_run(self) -> None:
        req = self._build_request()
        self.run_analytics_clicked.emit(req)


    # ---------- Plot context + rendering ----------
    def set_plot_context(self, data: Optional[object], result: Optional[object]) -> None:
        """Provide the latest loaded :class:`~brain_sim.analytics_core.SimulationData`
        and :class:`~brain_sim.analytics_core.AnalyticsResult` to the plots tab.

        The GUI remains functional if either is missing; some plots will be disabled.
        """
        self._plot_data = data
        self._plot_result = result
        self._last_run_dir = getattr(data, 'run_dir', None) or getattr(result, 'run_dir', None) or getattr(self, '_last_run_dir', None)
        # Provide context to the 3D brain network view (if present)
        if getattr(self, 'brain3d', None) is not None:
            try:
                from brain_sim.network_viz import NetworkVizData  # local import
                vdata = NetworkVizData.from_simdata(data, result=result) if data is not None else None
                self.brain3d.set_context(vdata)
                try:
                    # Provide run_dir to enable provenance lookup in the 3D view.
                    if hasattr(self.brain3d, "set_run_dir"):
                        self.brain3d.set_run_dir(self._last_run_dir)
                except Exception:
                    pass
                # Keep the 3D correlation graph on the same atlas-space backend.
                try:
                    if getattr(self, 'network3d', None) is not None and hasattr(self.network3d, 'set_context'):
                        self.network3d.set_context(vdata)
                except Exception:
                    pass
            except Exception as e:
                # Non-negotiable: no fallback. Surface the error to the user.
                try:
                    import logging
                    logging.getLogger(__name__).error("3D network viz unavailable: %s", e, exc_info=True)
                except Exception:
                    pass
                try:
                    if hasattr(self.brain3d, "set_error"):
                        self.brain3d.set_error(str(e))
                    else:
                        self.brain3d.set_context(None)
                except Exception:
                    pass
        # Provide result to 3D network view (if present)
        if getattr(self, 'network3d', None) is not None:
            try:
                # Upgraded FC view consumes SimulationData.records primarily.
                if hasattr(self.network3d, "set_data"):
                    self.network3d.set_data(data)
            except Exception:
                pass
            try:
                self.network3d.set_result(result)
            except Exception:
                pass
        self._refresh_plot_metric_choices()

    def activate_plots_tab(self) -> None:
        """Switch the right-hand tab widget to the Plots tab."""
        # Plots tab is the last one we add
        self.tabs.setCurrentIndex(self.tabs.count() - 1)

    def _refresh_plot_metric_choices(self) -> None:
        kind = (self.combo_plot_kind.currentText() or "").strip().lower()
        self.combo_plot_metric.blockSignals(True)
        self.combo_plot_metric.clear()

        if "raster" in kind:
            # no metric needed
            self.combo_plot_metric.addItem("(spikes)")
            self.combo_plot_metric.setEnabled(False)
        else:
            self.combo_plot_metric.setEnabled(True)
            if "time series" in kind:
                res = self._plot_result
                names = sorted(getattr(res, "time_series", {}).keys()) if res is not None else []
                if not names:
                    self.combo_plot_metric.addItem("(no time-series metrics)")
                    self.combo_plot_metric.setEnabled(False)
                else:
                    for n in names:
                        self.combo_plot_metric.addItem(humanize_key(n), n)
            elif "region" in kind:
                res = self._plot_result
                names = sorted(getattr(res, "region_metrics", {}).keys()) if res is not None else []
                if not names:
                    self.combo_plot_metric.addItem("(no region metrics)")
                    self.combo_plot_metric.setEnabled(False)
                else:
                    for n in names:
                        self.combo_plot_metric.addItem(humanize_key(n), n)
            elif "matrix" in kind:
                res = self._plot_result
                names = sorted(getattr(res, "matrices", {}).keys()) if res is not None else []
                if not names:
                    self.combo_plot_metric.addItem("(no matrix metrics)")
                    self.combo_plot_metric.setEnabled(False)
                else:
                    for n in names:
                        self.combo_plot_metric.addItem(humanize_key(n), n)

        self.combo_plot_metric.blockSignals(False)

    def _render_plot(self) -> None:
        """Render the selected plot into the embedded canvas (if available)."""
        if not getattr(self, "plot_canvas", None):
            return
        if not self.plot_canvas.enabled():
            # Placeholder only
            return

        fig, ax = self.plot_canvas.fig_ax()
        if fig is None or ax is None:
            return

        # Clear and render
        self.plot_canvas.clear()
        fig, ax = self.plot_canvas.fig_ax()
        if fig is None or ax is None:
            return

        kind = (self.combo_plot_kind.currentText() or "").strip().lower()
        metric = (self.combo_plot_metric.currentData() or self.combo_plot_metric.currentText() or "").strip()

        # Lazy import plotting utilities (matplotlib optional)
        try:
            from brain_sim import analytics_plotting as ap  # type: ignore
        except Exception:  # noqa: BLE001
            return

        data = self._plot_data
        res = self._plot_result

        try:
            if "raster" in kind:
                if data is None:
                    ax.set_title("No run loaded")
                else:
                    ap.raster_plot(data, ax=ax)
            elif "time series" in kind:
                if res is None or not metric or metric.startswith("("):
                    ax.set_title("No analytics time-series available")
                else:
                    ap.plot_time_series(res, metric, ax=ax)

                    # S5: uncertainty overlay for anxiety index when available.
                    if str(metric).strip() == "anxiety_index" and data is not None and getattr(data, "run_dir", None):
                        try:
                            import numpy as _np
                            from pathlib import Path as _Path
                            from brain_sim.io.safe_np import safe_np_load as _safe_np_load
                            from brain_sim.logger import logger as _log

                            rd = _Path(str(getattr(data, "run_dir"))).resolve()
                            fp = rd / "anxiety_index_components.npz"
                            if fp.exists():
                                with _safe_np_load(fp) as z:
                                    lo = _np.asarray(z["ci_lower"], dtype=float) if "ci_lower" in z.files else _np.asarray([], dtype=float)
                                    hi = _np.asarray(z["ci_upper"], dtype=float) if "ci_upper" in z.files else _np.asarray([], dtype=float)
                                ts = res.time_series.get("anxiety_index")
                                if ts is not None and lo.size == len(ts.t) and hi.size == len(ts.t) and lo.size > 0:
                                    ax.fill_between(ts.t, lo, hi, alpha=0.18, label="95% CI (heuristic)")
                                    ax.legend(loc="best", fontsize="small")
                        except Exception as e:  # noqa: BLE001
                            _log.warning("Failed to overlay anxiety index uncertainty band: %s", e)

                    # S5: truthful labeling
                    if str(metric).strip() == "anxiety_index":
                        ax.set_ylabel("Anxiety index (heuristic; arbitrary units)")
                    if self.chk_overlay_phases.isChecked() and data is not None:
                        try:
                            phases = ap.infer_treatment_phases(data)  # may return None
                        except Exception:  # noqa: BLE001
                            phases = None
                        if phases:
                            # Shade phases lightly
                            for name, (t0, t1) in phases.items():
                                ax.axvspan(float(t0), float(t1), alpha=0.12, label=name)
                            # Keep legend compact
                            ax.legend(loc="best", fontsize="small")
            elif "region" in kind:
                if res is None or not metric or metric.startswith("("):
                    ax.set_title("No region metrics available")
                else:
                    ap.bar_region_metric(res, metric, ax=ax)
            elif "matrix" in kind:
                if res is None or not metric or metric.startswith("("):
                    ax.set_title("No matrix metrics available")
                else:
                    ap.heatmap_matrix(res, metric, ax=ax)
            else:
                ax.set_title("Unknown plot type")
        except Exception as e:  # noqa: BLE001
            # Render error message in plot area, but don't crash GUI
            ax.text(0.5, 0.5, f"Plot failed:\n{type(e).__name__}: {e}", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()

        self.plot_canvas.draw()

    def _save_plot(self) -> None:
        if not getattr(self, "plot_canvas", None) or not self.plot_canvas.enabled():
            return
        fig, _ax = self.plot_canvas.fig_ax()
        if fig is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save plot",
            str(Path.cwd() / "plot.png"),
            "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)",
        )
        if not path:
            return
        try:
            fig.savefig(path, bbox_inches="tight")
        except Exception:  # noqa: BLE001
            # Ignore save errors here; controller logs elsewhere
            return
