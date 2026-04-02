
"""3D Correlation Graph (Functional Connectivity) — PyVista/VTK backend.

This view is intentionally **different** from the 3D Brain Network (mechanistic) view:

- **3D Brain Network**: model-defined mechanistic wiring (weights/sign/types).
- **3D Correlation Graph**: data-derived **functional connectivity** from run signals
  (preprocessing, time structure, region selection, robustness, and condition comparison).

Non-goals
---------
- This view does **not** claim causality. It visualizes correlation/partial correlation.

Implementation notes
--------------------
- Heavy computation runs in the GUI worker pool (no UI freezes).
- Compute is separated from render in :mod:`brain_sim.gui.fc_compute` (NumPy-only).
- Selection changes resparsify and update visibility without recomputing matrices.
- The 3D scene is updated incrementally; topology rebuilds only when needed.

No new runtime dependencies are introduced.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSlider,
    QSpinBox,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from brain_sim.gui.plot_widgets import PlotCanvas
from brain_sim.gui.workers import FunctionWorker
from brain_sim.gui.fc_compute import (
    FCMetricSettings,
    FCPreprocessSettings,
    FCRollingSettings,
    FCLagSettings,
    FCSparsifySettings,
    FCViewKey,
    build_signal_matrix,
    list_candidate_signals,
    compute_fc_matrix,
    rolling_fc,
    lagged_fc_peak,
    sparsify_edges,
    fc_mean_std_prevalence,
    fc_delta,
    rolling_mean_std,
)

log = logging.getLogger(__name__)


@dataclass
class ViewSettings:
    # Selection / focus
    selected_signals: List[str]
    focus_mode: str = "all"  # all | seed | among_selected
    seed_signal: Optional[str] = None
    top_k_neighbors: int = 12

    # Preprocess
    zscore: bool = True
    detrend: bool = False
    remove_global: bool = False
    smoothing_win: int = 1

    # Metric
    metric: str = "pearson"  # pearson | spearman | partial_global | lagged
    ridge: float = 1e-3

    # Sparsification
    sparsify_mode: str = "threshold"  # threshold | topk | density | mst
    abs_threshold: float = 0.30
    top_k: int = 8
    density: float = 0.10
    mst_extras: int = 0
    max_edges: int = 2500

    # Rolling
    rolling_enabled: bool = False
    window_s: float = 10.0
    step_s: float = 1.0
    window_index: int = 0
    rolling_display: str = "window"  # window | mean | std | prevalence
    play_interval_ms: int = 200

    # Lagged
    lag_enabled: bool = False
    max_lag_s: float = 2.0
    lag_max_pairs: int = 2500

    # Robustness / comparison
    multi_run_dirs: List[str] = None  # list of run dirs
    prevalence_threshold: float = 0.70
    delta_mode: bool = False
    run_a: Optional[str] = None
    run_b: Optional[str] = None
    delta_eps: float = 0.10

    # Overlay mechanistic wiring (optional)
    overlay_mechanistic: bool = False

    def __post_init__(self) -> None:
        if self.multi_run_dirs is None:
            self.multi_run_dirs = []


class _EdgeInspector(QDialog):
    """Shows pair drill-down: time series, scatter, rolling corr."""

    def __init__(self, parent: QWidget, title: str = "Pair inspector"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumSize(900, 600)
        lay = QVBoxLayout(self)

        self.lbl = QLabel("")
        self.lbl.setWordWrap(True)
        lay.addWidget(self.lbl)

        split = QSplitter(Qt.Horizontal)
        lay.addWidget(split, 1)

        left = QWidget()
        left_l = QVBoxLayout(left)
        self.plot_ts = PlotCanvas()
        left_l.addWidget(QLabel("Time series (overlay)"))
        left_l.addWidget(self.plot_ts, 1)
        self.plot_roll = PlotCanvas()
        left_l.addWidget(QLabel("Rolling correlation"))
        left_l.addWidget(self.plot_roll, 1)
        split.addWidget(left)

        right = QWidget()
        right_l = QVBoxLayout(right)
        self.plot_scatter = PlotCanvas()
        right_l.addWidget(QLabel("Scatter"))
        right_l.addWidget(self.plot_scatter, 1)
        split.addWidget(right)

        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 1)

        btns = QHBoxLayout()
        btns.addStretch(1)
        b = QPushButton("Close")
        b.clicked.connect(self.accept)
        btns.addWidget(b)
        lay.addLayout(btns)

    def set_text(self, s: str) -> None:
        self.lbl.setText(str(s))


class Network3DWidget(QWidget):
    """Research-grade 3D functional connectivity (correlation) view."""

    # Export hook for controller (optional)
    exported = pyqtSignal(str)  # folder

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        self._vdata = None  # optional NetworkVizData context (centroids + mechanistic adj)
        self._data = None   # SimulationData (for signals)
        self._available_signals: List[str] = []
        self._t = np.zeros((0,), dtype=float)
        self._X = np.zeros((0, 0), dtype=float)
        self._labels: List[str] = []

        self._settings = ViewSettings(selected_signals=[])

        # Caches
        self._matrix_cache: Dict[str, Dict[str, Any]] = {}  # hash -> {mat, meta, labels, t, X, rolling, lag}
        self._latest_cache_key: Optional[str] = None

        # Render state
        self._plotter = None
        self._interactor = None
        self._nodes_actor = None
        self._pos_actor = None
        self._neg_actor = None
        self._mech_actor = None
        self._edge_cells: List[Tuple[int, int]] = []  # cell index -> (i,j)
        self._last_topology_sig: Optional[Tuple] = None

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(80)
        self._debounce.timeout.connect(lambda: self._refresh("debounce"))

        # Rolling playback (animation) — cheap UI-side window stepping
        self._play_timer = QTimer(self)
        self._play_timer.setInterval(int(self._settings.play_interval_ms))
        self._play_timer.timeout.connect(self._play_step)
        self._is_playing = False

        # Cache for rolling prevalence by threshold (to avoid re-stacking)
        self._rolling_prev_cache: Dict[Tuple[str, float], np.ndarray] = {}

        self._worker = None  # last compute worker (for cancel)
        self._build_ui()

    # -------------------------
    # Public API (controller)
    # -------------------------

    def set_context(self, vdata: Any) -> None:
        """Provide atlas-space centroids (and optional mechanistic adjacency)."""
        self._vdata = vdata
        # If view already has data, just re-render positions / overlay
        self.request_refresh("context")

    def set_data(self, data: Any) -> None:
        """Provide SimulationData (from run dir or live sim snapshot)."""
        self._data = data
        self._load_signals_from_data()
        self.request_refresh("data")

    def set_result(self, result: Any) -> None:
        """Backwards compatible (older UI passes AnalyticsResult); kept non-fatal."""
        # We still accept matrices from AnalyticsResult, but the upgraded FC view
        # is primarily computed from SimulationData.records.
        self._result = result  # may be None
        self._populate_from_result_matrices(result)

    def request_refresh(self, reason: str = "") -> None:
        # Coalesce rapid UI changes (especially time slider)
        self._pending_reason = str(reason)
        self._debounce.start()

    # -------------------------
    # UI
    # -------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        # Always-visible warning (research truthfulness)
        # NOTE: QLabel does not render Markdown; use RichText to ensure emphasis is visible.
        # Keep wording professional and avoid punctuation like "( )" or "/" per UI requirements.
        self.lbl_warning = QLabel(
            "Functional connectivity is <b>data-derived</b> from correlation and partial correlation. "
            "It is not causal. Use preprocessing and robustness checks to reduce confounds."
        )
        self.lbl_warning.setTextFormat(Qt.RichText)
        self.lbl_warning.setWordWrap(True)
        self.lbl_warning.setProperty("warning", True)
        root.addWidget(self.lbl_warning)

        split = QSplitter(Qt.Horizontal)
        root.addWidget(split, 1)

        # -------- Left: controls (scrollable so it never "crunches") --------
        left = QWidget()
        left_l = QVBoxLayout(left)
        left_l.setContentsMargins(8, 8, 8, 8)

        scroll_left = QScrollArea()
        scroll_left.setWidgetResizable(True)
        scroll_left.setFrameShape(QFrame.NoFrame)
        scroll_left.setWidget(left)
        # Give the selector area enough horizontal space so list items and search are readable.
        # User requested further widening.
        scroll_left.setMinimumWidth(720)
        split.addWidget(scroll_left)

        # Signal selector
        left_l.addWidget(QLabel("Signals / Regions"))
        self.txt_search = QLineEdit()
        self.txt_search.setPlaceholderText("Search…")
        left_l.addWidget(self.txt_search)

        self.list_signals = QListWidget()
        self.list_signals.setSelectionMode(QAbstractItemView.NoSelection)
        # Alternating row colors look like black/white stripes under some
        # palettes and make items hard to read in the dark theme.
        self.list_signals.setAlternatingRowColors(False)
        # Force consistent dark styling regardless of platform palette.
        self.list_signals.setStyleSheet(
            """
            QListWidget {
                background-color: #0b0f16;
                color: #e8edf3;
                border: 1px solid rgba(255,255,255,0.10);
                border-radius: 10px;
            }
            QListWidget::item { padding: 6px; }
            QListWidget::item:selected { background-color: rgba(90, 140, 255, 0.28); }
            """
        )
        self.list_signals.setMinimumWidth(680)
        left_l.addWidget(self.list_signals, 1)

        row_sel = QHBoxLayout()
        self.btn_all = QPushButton("Select all")
        self.btn_none = QPushButton("Select none")
        self.btn_inv = QPushButton("Invert")
        row_sel.addWidget(self.btn_all)
        row_sel.addWidget(self.btn_none)
        row_sel.addWidget(self.btn_inv)
        left_l.addLayout(row_sel)

        # Focus / seed
        left_l.addSpacing(8)
        left_l.addWidget(QLabel("Focus / Seed"))
        frow = QFormLayout()
        self.combo_focus = QComboBox()
        self.combo_focus.addItems(["All selected", "Seed → others", "Among selected"])
        self.combo_seed = QComboBox()
        self.spin_topk_neighbors = QSpinBox()
        self.spin_topk_neighbors.setRange(1, 200)
        self.spin_topk_neighbors.setValue(self._settings.top_k_neighbors)
        frow.addRow("Mode", self.combo_focus)
        frow.addRow("Seed", self.combo_seed)
        frow.addRow("Top‑K neighbors", self.spin_topk_neighbors)
        left_l.addLayout(frow)

        # Compute settings
        left_l.addSpacing(8)
        left_l.addWidget(QLabel("Connectivity computation"))
        form = QFormLayout()

        self.chk_z = QCheckBox("Z-score per signal")
        self.chk_z.setChecked(True)
        self.chk_detrend = QCheckBox("Detrend (remove linear trend)")
        self.chk_global = QCheckBox("Remove global signal (mean across selected)")
        form.addRow(self.chk_z)
        form.addRow(self.chk_detrend)
        form.addRow(self.chk_global)

        self.spin_smooth = QSpinBox()
        self.spin_smooth.setRange(1, 101)
        self.spin_smooth.setValue(1)
        self.spin_smooth.setToolTip("Moving average window (samples). 1 = off.")
        form.addRow("Smoothing window", self.spin_smooth)

        self.combo_metric = QComboBox()
        self.combo_metric.addItems(["Pearson", "Spearman", "Partial (control global)", "Lagged (peak r)"])
        form.addRow("Metric", self.combo_metric)

        self.spin_ridge = QDoubleSpinBox()
        self.spin_ridge.setDecimals(6)
        self.spin_ridge.setRange(0.0, 1.0)
        self.spin_ridge.setValue(self._settings.ridge)
        self.spin_ridge.setSingleStep(1e-3)
        self.spin_ridge.setToolTip("Ridge used for partial correlation stability.")
        form.addRow("Partial ridge", self.spin_ridge)

        left_l.addLayout(form)

        # Sparsification
        left_l.addSpacing(8)
        left_l.addWidget(QLabel("Sparsification"))
        form2 = QFormLayout()
        self.combo_sparse = QComboBox()
        self.combo_sparse.addItems(["|r| ≥ threshold", "Top‑K per node", "Top density (%)", "MST (+ extras)"])
        self.slider_thr = QSlider(Qt.Horizontal)
        self.slider_thr.setRange(0, 1000)
        self.slider_thr.setValue(int(self._settings.abs_threshold * 1000))
        self.spin_topk = QSpinBox()
        self.spin_topk.setRange(0, 200)
        self.spin_topk.setValue(self._settings.top_k)
        self.slider_density = QSlider(Qt.Horizontal)
        self.slider_density.setRange(1, 100)
        self.slider_density.setValue(int(self._settings.density * 100))
        self.spin_mst_extras = QSpinBox()
        self.spin_mst_extras.setRange(0, 5000)
        self.spin_mst_extras.setValue(self._settings.mst_extras)
        self.spin_max_edges = QSpinBox()
        self.spin_max_edges.setRange(0, 100_000)
        self.spin_max_edges.setValue(self._settings.max_edges)
        form2.addRow("Mode", self.combo_sparse)
        form2.addRow("Threshold", self.slider_thr)
        form2.addRow("Top‑K", self.spin_topk)
        form2.addRow("Density %", self.slider_density)
        form2.addRow("MST extras", self.spin_mst_extras)
        form2.addRow("Max edges", self.spin_max_edges)
        left_l.addLayout(form2)

        # Time structure
        left_l.addSpacing(8)
        left_l.addWidget(QLabel("Time structure"))
        self.chk_rolling = QCheckBox("Rolling/windowed connectivity")
        self.chk_lag = QCheckBox("Lagged connectivity (peak r over ±L)")
        left_l.addWidget(self.chk_rolling)
        form3 = QFormLayout()
        self.spin_win_s = QDoubleSpinBox()
        self.spin_win_s.setRange(0.1, 10_000.0)
        self.spin_win_s.setValue(self._settings.window_s)
        self.spin_step_s = QDoubleSpinBox()
        self.spin_step_s.setRange(0.01, 10_000.0)
        self.spin_step_s.setValue(self._settings.step_s)
        form3.addRow("Window (s)", self.spin_win_s)
        form3.addRow("Step (s)", self.spin_step_s)
        left_l.addLayout(form3)

        self.lbl_window = QLabel("Window: –")
        left_l.addWidget(self.lbl_window)
        self.slider_window = QSlider(Qt.Horizontal)
        self.slider_window.setRange(0, 0)
        left_l.addWidget(self.slider_window)

        # Rolling aggregation + playback
        rrow = QFormLayout()
        self.combo_roll_display = QComboBox()
        self.combo_roll_display.addItems([
            "Display: current window",
            "Display: mean across windows",
            "Display: std across windows",
            "Display: prevalence across windows",
        ])
        rrow.addRow("Rolling display", self.combo_roll_display)
        left_l.addLayout(rrow)

        prow = QHBoxLayout()
        self.btn_play = QPushButton("Play")
        self.btn_play.setEnabled(False)
        self.spin_play_ms = QSpinBox()
        self.spin_play_ms.setRange(20, 2000)
        self.spin_play_ms.setValue(int(self._settings.play_interval_ms))
        self.spin_play_ms.setToolTip("Playback speed for rolling windows (ms per step)")
        prow.addWidget(self.btn_play)
        prow.addWidget(QLabel("Speed (ms)"))
        prow.addWidget(self.spin_play_ms)
        left_l.addLayout(prow)

        left_l.addWidget(self.chk_lag)
        form4 = QFormLayout()
        self.spin_lag_s = QDoubleSpinBox()
        self.spin_lag_s.setRange(0.0, 1000.0)
        self.spin_lag_s.setValue(self._settings.max_lag_s)
        self.spin_lag_pairs = QSpinBox()
        self.spin_lag_pairs.setRange(0, 200_000)
        self.spin_lag_pairs.setValue(self._settings.lag_max_pairs)
        form4.addRow("Max lag (s)", self.spin_lag_s)
        form4.addRow("Max pairs", self.spin_lag_pairs)
        left_l.addLayout(form4)

        # Robustness / delta
        left_l.addSpacing(8)
        left_l.addWidget(QLabel("Robustness / comparison"))
        self.btn_add_runs = QPushButton("Add runs…")
        self.btn_clear_runs = QPushButton("Clear runs")
        rr = QHBoxLayout()
        rr.addWidget(self.btn_add_runs)
        rr.addWidget(self.btn_clear_runs)
        left_l.addLayout(rr)
        self.lbl_runs = QLabel("Runs: 1 (current)")
        left_l.addWidget(self.lbl_runs)
        self.spin_prev = QDoubleSpinBox()
        self.spin_prev.setRange(0.0, 1.0)
        self.spin_prev.setSingleStep(0.05)
        self.spin_prev.setValue(self._settings.prevalence_threshold)
        self.spin_prev.setToolTip("Prevalence = fraction of runs where |r| passes threshold.")
        left_l.addWidget(QLabel("Prevalence threshold"))
        left_l.addWidget(self.spin_prev)

        self.chk_delta = QCheckBox("Condition delta mode (Run B − Run A)")
        left_l.addWidget(self.chk_delta)
        drow = QHBoxLayout()
        self.btn_pick_a = QPushButton("Pick Run A…")
        self.btn_pick_b = QPushButton("Pick Run B…")
        drow.addWidget(self.btn_pick_a)
        drow.addWidget(self.btn_pick_b)
        left_l.addLayout(drow)
        self.spin_delta_eps = QDoubleSpinBox()
        self.spin_delta_eps.setRange(0.0, 1.0)
        self.spin_delta_eps.setSingleStep(0.01)
        self.spin_delta_eps.setValue(self._settings.delta_eps)
        left_l.addWidget(QLabel("Show only changed edges (|Δ| > eps)"))
        left_l.addWidget(self.spin_delta_eps)

        # Overlay
        self.chk_overlay_mech = QCheckBox("Overlay mechanistic wiring (thin gray)")
        left_l.addWidget(self.chk_overlay_mech)

        # Actions
        left_l.addSpacing(8)
        act = QHBoxLayout()
        self.btn_compute = QPushButton("Compute / Update")
        self.btn_compute.setProperty("primary", True)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_export = QPushButton("Export FC bundle…")
        act.addWidget(self.btn_compute)
        act.addWidget(self.btn_cancel)
        act.addWidget(self.btn_export)
        left_l.addLayout(act)

        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        left_l.addWidget(self.lbl_status)

        # -------- Right: view --------
        right = QWidget()
        right_l = QVBoxLayout(right)
        right_l.setContentsMargins(0, 0, 0, 0)
        split.addWidget(right)

        self.view_container = QWidget()
        self.view_container.setLayout(QVBoxLayout())
        self.view_container.layout().setContentsMargins(0, 0, 0, 0)
        right_l.addWidget(self.view_container, 1)

        self.lbl_placeholder = QLabel(
            "3D Correlation Graph (Functional Connectivity)\n\n"
            "Load a run, select signals, set preprocessing + metric, then click Compute."
        )
        self.lbl_placeholder.setWordWrap(True)
        self.view_container.layout().addWidget(self.lbl_placeholder)

        # Make the 3D view noticeably wider than the controls.
        # (Users often want a large FC canvas for inspection and screenshots.)
        right.setMinimumWidth(900)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        # Best-effort initial sizing (Qt may override depending on window size).
        # Start with a wide left selector panel while keeping the 3D canvas dominant.
        # Start with a wider controls panel so Signals/Regions is readable by default.
        split.setSizes([760, 1200])

        # Wiring (connect once)
        self.txt_search.textChanged.connect(self._filter_signals)
        self.btn_all.clicked.connect(lambda: self._select_bulk("all"))
        self.btn_none.clicked.connect(lambda: self._select_bulk("none"))
        self.btn_inv.clicked.connect(lambda: self._select_bulk("invert"))
        self.list_signals.itemChanged.connect(lambda _it: self.request_refresh("selection"))

        self.combo_focus.currentIndexChanged.connect(lambda _: self.request_refresh("focus"))
        self.combo_seed.currentIndexChanged.connect(lambda _: self.request_refresh("seed"))
        self.spin_topk_neighbors.valueChanged.connect(lambda _: self.request_refresh("focus"))

        for w in [self.chk_z, self.chk_detrend, self.chk_global, self.spin_smooth,
                  self.combo_metric, self.spin_ridge,
                  self.combo_sparse, self.slider_thr, self.spin_topk, self.slider_density,
                  self.spin_mst_extras, self.spin_max_edges,
                  self.chk_rolling, self.spin_win_s, self.spin_step_s,
                  self.slider_window, self.combo_roll_display, self.spin_play_ms,
                  self.chk_lag, self.spin_lag_s, self.spin_lag_pairs,
                  self.spin_prev, self.chk_delta, self.spin_delta_eps,
                  self.chk_overlay_mech]:
            try:
                if isinstance(w, (QSlider, QSpinBox, QDoubleSpinBox)):
                    w.valueChanged.connect(lambda _=None: self.request_refresh("settings"))
                elif isinstance(w, QComboBox):
                    w.currentIndexChanged.connect(lambda _=None: self.request_refresh("settings"))
                elif isinstance(w, QCheckBox):
                    w.stateChanged.connect(lambda _=None: self.request_refresh("settings"))
            except Exception:
                pass

        self.btn_compute.clicked.connect(lambda: self._refresh("compute_click"))
        self.btn_cancel.clicked.connect(self._cancel_worker)
        self.btn_export.clicked.connect(self._export_bundle)
        self.btn_play.clicked.connect(self._toggle_play)
        self.btn_add_runs.clicked.connect(self._add_runs)
        self.btn_clear_runs.clicked.connect(self._clear_runs)
        self.btn_pick_a.clicked.connect(lambda: self._pick_run("A"))
        self.btn_pick_b.clicked.connect(lambda: self._pick_run("B"))

        self._rebuild_signal_list()

    # -------------------------
    # Data handling
    # -------------------------

    def _load_signals_from_data(self) -> None:
        rec = getattr(self._data, "records", None) if self._data is not None else None
        self._available_signals = list_candidate_signals(rec)
        if not self._settings.selected_signals:
            # default: region rates if present, else first few signals
            prefer = [k for k in self._available_signals if k.endswith("_rate_hz")]
            self._settings.selected_signals = (prefer[:16] if prefer else self._available_signals[:16])
        self._rebuild_signal_list()

    def _populate_from_result_matrices(self, result: Any) -> None:
        # Backwards compatible: if an AnalyticsResult provides a correlation matrix,
        # offer it as a static render-only matrix in the UI by inserting into cache.
        try:
            mats = getattr(result, "matrices", {}) if result is not None else {}
            for name, v in (mats or {}).items():
                labels = list(getattr(v, "labels", []))
                values = getattr(v, "values", v)
                arr = np.asarray(values, dtype=float)
                if arr.ndim == 2 and arr.shape[0] == arr.shape[1] and arr.shape[0] > 1:
                    key = f"static:{name}"
                    self._matrix_cache[key] = {
                        "labels": labels if labels else [f"R{i}" for i in range(arr.shape[0])],
                        "matrix": arr,
                        "meta": {"source": "AnalyticsResult", "name": str(name)},
                        "t": np.zeros((0,), dtype=float),
                        "X": np.zeros((0, arr.shape[0]), dtype=float),
                        "rolling": None,
                        "lag": None,
                    }
        except Exception:
            pass

    # -------------------------
    # UI helpers
    # -------------------------

    def _rebuild_signal_list(self) -> None:
        def pretty_label(key: str) -> str:
            """Convert internal record keys to human-friendly GUI labels."""
            k = str(key)
            # Common signals
            if k in {"anxiety_index", "anxiety"}:
                return "Anxiety index"
            # Rate signals like "amy_rate_hz" -> "Amy firing rate Hz"
            if k.endswith("_rate_hz"):
                base = k[:-len("_rate_hz")]
                base = base.replace("_", " ").strip()
                # Expand a few common abbreviations
                expand = {
                    "amy": "Amygdala",
                    "pfc": "Prefrontal cortex",
                    "dlpfc": "DLPFC",
                    "mpfc": "mPFC",
                    "vmpfc": "vmPFC",
                }
                base2 = expand.get(base.lower(), base.title())
                return f"{base2} firing rate Hz"
            # Generic: title-case with spaces
            return k.replace("_", " ").strip().title()

        self.list_signals.blockSignals(True)
        self.list_signals.clear()
        for k in self._available_signals:
            raw = str(k)
            it = QListWidgetItem(pretty_label(raw))
            it.setData(Qt.UserRole, raw)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if (raw in set(self._settings.selected_signals)) else Qt.Unchecked)
            self.list_signals.addItem(it)
        self.list_signals.blockSignals(False)

        self.combo_seed.blockSignals(True)
        self.combo_seed.clear()
        self.combo_seed.addItem("(none)")
        for k in self._available_signals:
            raw = str(k)
            self.combo_seed.addItem(pretty_label(raw), userData=raw)
        # restore
        if self._settings.seed_signal:
            idx = self.combo_seed.findData(self._settings.seed_signal)
            if idx >= 0:
                self.combo_seed.setCurrentIndex(idx)
        self.combo_seed.blockSignals(False)

        self._filter_signals()

    def _filter_signals(self) -> None:
        q = str(self.txt_search.text() or "").strip().lower()
        for i in range(self.list_signals.count()):
            it = self.list_signals.item(i)
            raw = it.data(Qt.UserRole)
            hay = (str(it.text()) + " " + ("" if raw is None else str(raw))).lower()
            it.setHidden(bool(q) and (q not in hay))

    def _select_bulk(self, mode: str) -> None:
        mode = str(mode)
        self.list_signals.blockSignals(True)
        for i in range(self.list_signals.count()):
            it = self.list_signals.item(i)
            if mode == "all":
                it.setCheckState(Qt.Checked)
            elif mode == "none":
                it.setCheckState(Qt.Unchecked)
            elif mode == "invert":
                it.setCheckState(Qt.Unchecked if it.checkState() == Qt.Checked else Qt.Checked)
        self.list_signals.blockSignals(False)
        self.request_refresh("selection")

    def _collect_selected(self) -> List[str]:
        sel: List[str] = []
        for i in range(self.list_signals.count()):
            it = self.list_signals.item(i)
            if it.checkState() == Qt.Checked:
                raw = it.data(Qt.UserRole)
                sel.append(str(raw) if raw is not None else str(it.text()))
        return sel

    def _current_focus_mode(self) -> str:
        idx = int(self.combo_focus.currentIndex())
        return "all" if idx == 0 else ("seed" if idx == 1 else "among_selected")

    # -------------------------
    # Worker handling
    # -------------------------

    def _cancel_worker(self) -> None:
        try:
            if self._worker is not None:
                self._worker.cancel()
        except Exception:
            pass

    # -------------------------
    # Compute + render
    # -------------------------

    def _refresh(self, reason: str) -> None:
        self._apply_settings_from_ui()
        # Selection-only changes should not recompute matrix: we resparsify from cache.
        # However, if no matrix computed yet, we compute now when user clicks Compute.
        if reason not in ("compute_click", "data", "context") and self._latest_cache_key is None:
            # Nothing computed yet — keep UI responsive.
            return

        # Decide compute needs
        compute_needed = (reason in ("compute_click", "data")) or self._cache_miss_for_current_key()

        if compute_needed:
            self._launch_compute(reason)
        else:
            self._render_from_cache(reason, resparsify_only=True)

    def _apply_settings_from_ui(self) -> None:
        self._settings.selected_signals = self._collect_selected()
        self._settings.focus_mode = self._current_focus_mode()
        seed = self.combo_seed.currentData()
        seed = "" if seed is None else str(seed)
        self._settings.seed_signal = None if seed.strip() in ("", "(none)") else seed.strip()
        self._settings.top_k_neighbors = int(self.spin_topk_neighbors.value())

        self._settings.zscore = bool(self.chk_z.isChecked())
        self._settings.detrend = bool(self.chk_detrend.isChecked())
        self._settings.remove_global = bool(self.chk_global.isChecked())
        self._settings.smoothing_win = int(self.spin_smooth.value())

        midx = int(self.combo_metric.currentIndex())
        self._settings.metric = ["pearson", "spearman", "partial_global", "lagged"][max(0, min(3, midx))]
        self._settings.ridge = float(self.spin_ridge.value())

        sidx = int(self.combo_sparse.currentIndex())
        self._settings.sparsify_mode = ["threshold", "topk", "density", "mst"][max(0, min(3, sidx))]
        self._settings.abs_threshold = float(self.slider_thr.value()) / 1000.0
        self._settings.top_k = int(self.spin_topk.value())
        self._settings.density = float(self.slider_density.value()) / 100.0
        self._settings.mst_extras = int(self.spin_mst_extras.value())
        self._settings.max_edges = int(self.spin_max_edges.value())

        self._settings.rolling_enabled = bool(self.chk_rolling.isChecked())
        self._settings.window_s = float(self.spin_win_s.value())
        self._settings.step_s = float(self.spin_step_s.value())
        self._settings.window_index = int(self.slider_window.value())

        ridx = int(self.combo_roll_display.currentIndex())
        self._settings.rolling_display = ["window", "mean", "std", "prevalence"][max(0, min(3, ridx))]
        self._settings.play_interval_ms = int(self.spin_play_ms.value())
        self._play_timer.setInterval(int(self._settings.play_interval_ms))
        if not self._settings.rolling_enabled and self._is_playing:
            self._stop_play()

        self._settings.lag_enabled = bool(self.chk_lag.isChecked())
        self._settings.max_lag_s = float(self.spin_lag_s.value())
        self._settings.lag_max_pairs = int(self.spin_lag_pairs.value())

        self._settings.prevalence_threshold = float(self.spin_prev.value())
        self._settings.delta_mode = bool(self.chk_delta.isChecked())
        self._settings.delta_eps = float(self.spin_delta_eps.value())

        self._settings.overlay_mechanistic = bool(self.chk_overlay_mech.isChecked())

        # If metric is "lagged", auto-enable lag.
        if self._settings.metric == "lagged":
            self._settings.lag_enabled = True

    def _build_cache_key(self) -> FCViewKey:
        run_id = str(getattr(self._data, "run_dir", None) or "live")
        preprocess = FCPreprocessSettings(
            zscore=self._settings.zscore,
            detrend=self._settings.detrend,
            remove_global=self._settings.remove_global,
            smoothing_win=self._settings.smoothing_win,
        )
        metric = FCMetricSettings(metric=self._settings.metric if self._settings.metric != "lagged" else "pearson", ridge=self._settings.ridge)
        rolling = FCRollingSettings(enabled=self._settings.rolling_enabled, window_s=self._settings.window_s, step_s=self._settings.step_s)
        lag = FCLagSettings(enabled=self._settings.lag_enabled, max_lag_s=self._settings.max_lag_s, max_pairs=self._settings.lag_max_pairs)
        return FCViewKey(run_id=run_id, preprocess=preprocess, metric=metric, rolling=rolling, lag=lag)

    def _cache_miss_for_current_key(self) -> bool:
        key = self._build_cache_key().stable_hash()
        return key not in self._matrix_cache

    def _launch_compute(self, reason: str) -> None:
        self.lbl_status.setText("Computing functional connectivity…")
        self.btn_compute.setEnabled(False)

        key_obj = self._build_cache_key()
        key = key_obj.stable_hash()

        selected = list(self._settings.selected_signals)
        rec = getattr(self._data, "records", None) if self._data is not None else None

        # Debug log 1 (required)
        log.debug(
            "FC compute: metric=%s preprocess=%s selected=%d rolling=%s lag=%s reason=%s",
            key_obj.metric.metric,
            asdict(key_obj.preprocess),
            len(selected),
            asdict(key_obj.rolling),
            asdict(key_obj.lag),
            reason,
        )

        def _work(ctx):
            ctx.log("FC: extracting signals", "INFO")
            t, X, labels = build_signal_matrix(rec, selected)
            if X.shape[1] < 2 or X.shape[0] < 3:
                return {"key": key, "labels": labels, "t": t, "X": X, "matrix": np.zeros((X.shape[1], X.shape[1])), "meta": {"error": "not enough signals"}}

            ctx.progress(20, "Computing base connectivity")
            mat, meta = compute_fc_matrix(t, X, key_obj.preprocess, key_obj.metric)

            roll = None
            if key_obj.rolling.enabled:
                ctx.progress(55, "Computing rolling connectivity")
                wins, wmeta = rolling_fc(t, X, key_obj.preprocess, key_obj.metric, window_s=key_obj.rolling.window_s, step_s=key_obj.rolling.step_s)
                m_mean, m_std = rolling_mean_std(wins)
                roll = {"wins": wins, "meta": wmeta, "mean": m_mean, "std": m_std}

            lag_pack = None
            if key_obj.lag.enabled:
                ctx.progress(75, "Computing lagged connectivity (bounded)")
                peak, lag_steps, lmeta = lagged_fc_peak(t, X, key_obj.preprocess, max_lag_s=key_obj.lag.max_lag_s, max_pairs=key_obj.lag.max_pairs)
                lag_pack = {"peak": peak, "lag": lag_steps, "meta": lmeta}

            ctx.progress(100, "Done")
            return {"key": key, "labels": labels, "t": t, "X": X, "matrix": mat, "meta": meta, "rolling": roll, "lag": lag_pack}

        w = FunctionWorker(_work, name="fc_compute")
        self._worker = w
        w.signals.log.connect(lambda m, lvl: log.info("%s", m) if lvl == "INFO" else log.debug("%s", m))
        w.signals.progress.connect(lambda pct, msg: self.lbl_status.setText(f"{msg} ({pct}%)"))
        w.signals.result.connect(lambda res: self._on_compute_done(res))
        w.signals.error.connect(lambda m, tb: self._on_compute_error(m, tb))
        w.signals.finished.connect(lambda: self.btn_compute.setEnabled(True))
        self._get_pool().start(w)

    def _get_pool(self):
        # Prefer the global pool; project already uses QThreadPool via FunctionWorker.
        from PyQt5.QtCore import QThreadPool
        return QThreadPool.globalInstance()

    def _on_compute_error(self, msg: str, tb: str) -> None:
        self.btn_compute.setEnabled(True)
        self.lbl_status.setText(f"FC compute failed: {msg}")
        log.error("FC compute failed: %s\n%s", msg, tb)

    def _on_compute_done(self, res: Dict[str, Any]) -> None:
        try:
            key = str(res.get("key", ""))
            self._matrix_cache[key] = res
            self._latest_cache_key = key

            # New compute invalidates rolling prevalence cache.
            self._rolling_prev_cache.clear()

            # Update rolling slider range
            roll = res.get("rolling")
            if roll and roll.get("wins"):
                n = int(len(roll["wins"]))
                self.slider_window.blockSignals(True)
                self.slider_window.setRange(0, max(0, n - 1))
                self.slider_window.setValue(min(self._settings.window_index, max(0, n - 1)))
                self.slider_window.blockSignals(False)
                self.lbl_window.setText(f"Window: {self.slider_window.value()+1}/{n}")
                self.btn_play.setEnabled(True)
            else:
                self.slider_window.blockSignals(True)
                self.slider_window.setRange(0, 0)
                self.slider_window.setValue(0)
                self.slider_window.blockSignals(False)
                self.lbl_window.setText("Window: –")
                self.btn_play.setEnabled(False)
                if self._is_playing:
                    self._stop_play()

            self.lbl_status.setText("Computed.")
            self._render_from_cache("compute_done", resparsify_only=False)
        finally:
            self.btn_compute.setEnabled(True)

    def _render_from_cache(self, reason: str, *, resparsify_only: bool) -> None:
        if self._latest_cache_key is None:
            return
        pack = self._matrix_cache.get(self._latest_cache_key)
        if not pack:
            return

        labels = list(pack.get("labels") or [])
        mat = np.asarray(pack.get("matrix"), dtype=float)
        t = np.asarray(pack.get("t", np.zeros((0,), dtype=float)), dtype=float)
        X = np.asarray(pack.get("X", np.zeros((0, len(labels)), dtype=float)), dtype=float)

        # Rolling view: allow window stepping *and* window-aggregated displays
        if self._settings.rolling_enabled and pack.get("rolling") and pack["rolling"].get("wins"):
            roll = pack["rolling"]
            wins = roll["wins"]
            idx = int(max(0, min(self._settings.window_index, len(wins) - 1)))
            self.lbl_window.setText(f"Window: {idx+1}/{len(wins)}")

            mode = str(self._settings.rolling_display or "window")
            if mode == "mean" and roll.get("mean") is not None:
                mat = np.asarray(roll["mean"], dtype=float)
            elif mode == "std" and roll.get("std") is not None:
                mat = np.asarray(roll["std"], dtype=float)
            elif mode == "prevalence":
                # Prevalence depends on |r| threshold; compute lazily and cache
                thr = float(self._settings.abs_threshold)
                ck = (str(self._latest_cache_key), float(thr))
                prev = self._rolling_prev_cache.get(ck)
                if prev is None:
                    # Treat windows as "runs" for prevalence; bounded by current wins stack
                    _mean, _std, prev = fc_mean_std_prevalence([np.asarray(w, dtype=float) for w in wins], abs_threshold=thr)
                    self._rolling_prev_cache[ck] = prev
                mat = np.asarray(prev, dtype=float)
            else:
                # default: selected window
                mat = np.asarray(wins[idx], dtype=float)

        # Lagged: swap to peak matrix and store lag for inspector
        lag_pack = pack.get("lag") if self._settings.lag_enabled else None
        lag_mat = None
        if lag_pack and lag_pack.get("peak") is not None:
            mat = np.asarray(lag_pack["peak"], dtype=float)
            lag_mat = np.asarray(lag_pack.get("lag"), dtype=int)

        # Robustness / delta (optional): best-effort, no new deps.
        # We keep this bounded: if multi_run_dirs are provided, compute mean/prevalence.
        if self._settings.delta_mode and self._settings.run_a and self._settings.run_b:
            try:
                a = self._load_or_compute_for_run(self._settings.run_a)
                b = self._load_or_compute_for_run(self._settings.run_b)
                if a is not None and b is not None:
                    mat = fc_delta(b["matrix"], a["matrix"])
            except Exception:
                pass

        elif self._settings.multi_run_dirs:
            # include current run plus selected run dirs
            mats = []
            for rd in [str(getattr(self._data, "run_dir", "") or "")] + list(self._settings.multi_run_dirs):
                try:
                    p = self._load_or_compute_for_run(rd)
                    if p is not None:
                        mats.append(np.asarray(p["matrix"], dtype=float))
                except Exception:
                    continue
            if len(mats) >= 2:
                mean, std, prev = fc_mean_std_prevalence(mats, abs_threshold=float(self._settings.abs_threshold))
                # Use mean for render, but mask by prevalence
                mat = mean
                pack["prev"] = prev
                # Apply prevalence threshold by zeroing low-prevalence edges
                mat = np.where(prev >= float(self._settings.prevalence_threshold), mat, 0.0)
                self.lbl_runs.setText(f"Runs: {len(mats)} (incl. current)")
            else:
                self.lbl_runs.setText("Runs: 1 (current)")
        else:
            self.lbl_runs.setText("Runs: 1 (current)")

        # Now sparsify
        mask = np.ones((len(labels),), dtype=bool)
        seed_idx = None
        if self._settings.seed_signal and self._settings.seed_signal in labels:
            seed_idx = labels.index(self._settings.seed_signal)

        # If we are *displaying prevalence*, the natural threshold lives in [0,1]
        # and should use the prevalence threshold UI.
        display_mode = str(getattr(self._settings, "rolling_display", "window") or "window")
        abs_thr = float(self._settings.abs_threshold)
        if self._settings.rolling_enabled and display_mode == "prevalence":
            abs_thr = float(self._settings.prevalence_threshold)

        sset = FCSparsifySettings(
            mode=self._settings.sparsify_mode,
            abs_threshold=float(abs_thr),
            top_k=self._settings.top_k,
            density=self._settings.density,
            mst_extras=self._settings.mst_extras,
        )

        edges = sparsify_edges(
            mat,
            sset,
            mask=mask,
            seed_index=seed_idx,
            focus_mode=self._settings.focus_mode,
            top_k_neighbors=(self._settings.top_k_neighbors if self._settings.focus_mode == "seed" else None),
            max_edges=int(self._settings.max_edges),
        )

        # Delta mode filter
        if self._settings.delta_mode and self._settings.run_a and self._settings.run_b:
            eps = float(self._settings.delta_eps)
            edges = [e for e in edges if abs(float(e[2])) > eps]

        # Debug log 2 (required)
        log.debug(
            "FC render: edges=%d threshold=%.3f top_k=%d mode=%s display=%s reason=%s",
            len(edges),
            float(abs_thr),
            int(self._settings.top_k),
            str(self._settings.sparsify_mode),
            display_mode,
            reason,
        )

        # Render in 3D
        self._render_scene(labels, mat, edges, lag_mat=lag_mat, t=t, X=X)

    def _load_or_compute_for_run(self, run_dir: str) -> Optional[Dict[str, Any]]:
        """Best-effort: load records.npz from another run dir and compute matrix with current settings.

        This is kept synchronous but bounded and used only for small N; for large use cases,
        users should precompute/export matrices.
        """
        run_dir = str(run_dir or "").strip()
        if not run_dir:
            return None
        # Cache by (run_dir + current key settings excluding selection)
        key_obj = self._build_cache_key()
        run_key = FCViewKey(run_id=str(run_dir), preprocess=key_obj.preprocess, metric=key_obj.metric, rolling=FCRollingSettings(False, 0, 0), lag=FCLagSettings(False, 0, 0)).stable_hash()
        if run_key in self._matrix_cache:
            return self._matrix_cache[run_key]
        try:
            from brain_sim.analytics_core import SimulationData
            data = SimulationData.from_run_dir(Path(run_dir))
            rec = data.records
            t, X, labels = build_signal_matrix(rec, list(self._settings.selected_signals))
            mat, meta = compute_fc_matrix(t, X, key_obj.preprocess, key_obj.metric)
            pack = {"key": run_key, "labels": labels, "t": t, "X": X, "matrix": mat, "meta": {"source": "other_run", **(meta or {})}}
            self._matrix_cache[run_key] = pack
            return pack
        except Exception:
            return None

    # -------------------------
    # PyVista rendering
    # -------------------------

    def _ensure_plotter(self) -> None:
        if self._plotter is not None:
            return
        try:
            from pyvistaqt import QtInteractor
            import pyvista as pv  # noqa: F401
        except Exception:
            self._set_error(
                "3D view is unavailable because PyVista/pyvistaqt is not installed.\n\n"
                "Install: conda install -c conda-forge pyvista pyvistaqt vtk"
            )
            return

        self._clear_view()
        self._interactor = QtInteractor(self.view_container)  # type: ignore
        self._interactor.setSizePolicy(self._interactor.sizePolicy().Expanding, self._interactor.sizePolicy().Expanding)
        self.view_container.layout().addWidget(self._interactor)
        self._plotter = self._interactor
        try:
            self._plotter.set_background("white")
        except Exception:
            pass

        # Enable cell picking for edge drill-down
        try:
            self._plotter.enable_cell_picking(callback=self._on_pick, through=False)
        except Exception:
            pass

    def _clear_view(self) -> None:
        lay = self.view_container.layout()
        while lay.count():
            it = lay.takeAt(0)
            w = it.widget()
            if w is not None:
                w.setParent(None)

    def _set_error(self, msg: str) -> None:
        self._clear_view()
        lbl = QLabel(str(msg))
        lbl.setWordWrap(True)
        self.view_container.layout().addWidget(lbl)

    def _layout_points(self, labels: List[str]) -> np.ndarray:
        # Atlas layout if possible
        if self._vdata is not None:
            cent = getattr(self._vdata, "region_centroids", None)
            names = getattr(self._vdata, "region_names", None)
            try:
                if cent is not None and names is not None:
                    cent = np.asarray(cent, dtype=float)
                    names = [str(x) for x in list(names)]
                    if cent.ndim == 2 and cent.shape[1] == 3 and len(names) == cent.shape[0]:
                        mapping = {names[i]: cent[i] for i in range(len(names))}
                        pts = []
                        missing = []
                        for lab in labels:
                            if lab in mapping:
                                pts.append(mapping[lab])
                            else:
                                missing.append(lab)
                        if pts and not missing:
                            pts = np.asarray(pts, dtype=float)
                            return pts
            except Exception:
                pass

        # Deterministic sphere fallback
        n = len(labels)
        pts = np.zeros((n, 3), dtype=float)
        phi = math.pi * (3.0 - math.sqrt(5.0))
        for i in range(n):
            y = 1 - (i / float(max(n - 1, 1))) * 2
            r = math.sqrt(max(0.0, 1 - y * y))
            theta = phi * i
            pts[i] = (math.cos(theta) * r, y, math.sin(theta) * r)
        return pts

    def _render_scene(
        self,
        labels: List[str],
        mat: np.ndarray,
        edges: List[Tuple[int, int, float]],
        *,
        lag_mat: Optional[np.ndarray],
        t: np.ndarray,
        X: np.ndarray,
    ) -> None:
        self._ensure_plotter()
        if self._plotter is None:
            return

        import pyvista as pv

        def pretty_node_label(key: str) -> str:
            """Convert internal signal keys to professional display labels for the graph."""
            k = str(key)
            if k in {"anxiety", "anxiety_index"}:
                return "Anxiety index"
            # Rate signals like "pfc_rate_hz" -> "mPFC firing rate (Hz)"
            if k.endswith("_rate_hz"):
                base = k[: -len("_rate_hz")].replace("_", " ").strip().lower()
                expand = {
                    "amy": "Amygdala",
                    "amyg": "Amygdala",
                    "pfc": "mPFC",
                    "mpfc": "mPFC",
                    "vmpfc": "vmPFC",
                    "dlpfc": "DLPFC",
                    "bnst": "BNST",
                    "hpc": "Hippocampus",
                }
                name = expand.get(base, base.title())
                return f"{name} firing rate (Hz)"
            return k.replace("_", " ").strip().title()

        # Keep raw internal labels for indexing/alignment, but show pretty labels in the rendered view.
        raw_labels = [str(x) for x in (labels or [])]
        disp_labels = [pretty_node_label(x) for x in raw_labels]

        p = self._plotter
        pts = self._layout_points(raw_labels)

        # Normalize coords for stable camera
        ptsn = np.asarray(pts, dtype=float).copy()
        if ptsn.size:
            ctr = ptsn.mean(axis=0)
            ptsn -= ctr
            scale = float(np.max(np.linalg.norm(ptsn, axis=1))) if ptsn.shape[0] else 1.0
            if scale > 0:
                ptsn /= scale

        # Determine whether topology changed (labels or edge pairs)
        edge_pairs = [(int(i), int(j)) for (i, j, _v) in edges]
        topo_sig = (tuple(raw_labels), tuple(edge_pairs), bool(self._settings.overlay_mechanistic))
        rebuild = (self._last_topology_sig != topo_sig) or self._nodes_actor is None

        if rebuild:
            try:
                p.clear()
            except Exception:
                pass
            self._nodes_actor = None
            self._pos_actor = None
            self._neg_actor = None
            self._mech_actor = None
            self._edge_cells = []
            self._last_topology_sig = topo_sig

            # Nodes
            nodes = pv.PolyData(ptsn)
            # Do NOT attach an integer scalar array that would trigger an unwanted scalar bar.
            # We only need stable point ordering for picking; store indices separately.
            nodes["_node_index"] = np.arange(len(raw_labels), dtype=np.int32)
            self._nodes_actor = p.add_mesh(
                nodes,
                render_points_as_spheres=True,
                point_size=12,
                opacity=1.0,
                scalars=None,
                show_scalar_bar=False,
            )

            # Labels (bounded, always-visible, with background for legibility)
            if len(disp_labels) <= 80:
                try:
                    # Prefer rich styling (matches Brain Network view); fall back gracefully for older PyVista versions.
                    try:
                        p.add_point_labels(
                            ptsn,
                            disp_labels,
                            font_size=14,
                            point_size=10,
                            always_visible=True,
                            text_color="black",
                            shape="rounded_rect",
                            shape_color="white",
                            fill_shape=True,
                            margin=6,
                        )
                    except Exception:
                        try:
                            p.add_point_labels(
                                ptsn,
                                disp_labels,
                                font_size=14,
                                point_size=10,
                                always_visible=True,
                                text_color="black",
                            )
                        except Exception:
                            p.add_point_labels(ptsn, disp_labels)
                except Exception:
                    pass

            # Mechanistic overlay (thin gray, optional)
            if self._settings.overlay_mechanistic and self._vdata is not None:
                try:
                    adj = getattr(self._vdata, "region_adj_weight_mean", None)
                    vnames = getattr(self._vdata, "region_names", None)
                    if adj is not None and vnames is not None:
                        adj = np.asarray(adj, dtype=float)
                        vnames = [str(x) for x in list(vnames)]
                        if adj.ndim == 2 and adj.shape[0] == adj.shape[1]:
                            # Align indices by name
                            idx = {vnames[i]: i for i in range(len(vnames))}
                            pairs = []
                            for i in range(len(raw_labels)):
                                for j in range(i + 1, len(raw_labels)):
                                    ia = idx.get(raw_labels[i], None)
                                    ja = idx.get(raw_labels[j], None)
                                    if ia is None or ja is None:
                                        continue
                                    v = float(adj[ia, ja])
                                    if abs(v) > 1e-6:
                                        pairs.append((i, j))
                            # Render a bounded subset
                            pairs = pairs[:5000]
                            if pairs:
                                pts2 = np.zeros((len(pairs) * 2, 3), dtype=float)
                                lines = np.zeros((len(pairs), 3), dtype=np.int64)
                                for k, (i, j) in enumerate(pairs):
                                    pts2[2 * k] = ptsn[i]
                                    pts2[2 * k + 1] = ptsn[j]
                                    lines[k] = (2, 2 * k, 2 * k + 1)
                                poly = pv.PolyData()
                                poly.points = pts2
                                # Avoid implicit vertex cells on some PyVista versions
                                try:
                                    poly.verts = np.empty((0,), dtype=np.int64)
                                except Exception:
                                    pass
                                poly.lines = lines.reshape(-1)
                                self._mech_actor = p.add_mesh(poly, color="#888888", opacity=0.15, line_width=1)
                except Exception:
                    pass

            # Functional edges (positive/negative)
            self._pos_actor, self._neg_actor, self._edge_cells = self._add_edges(p, ptsn, edges, lag_mat=lag_mat)

            try:
                p.reset_camera()
            except Exception:
                pass
        else:
            # Incremental update: update edge scalars (we still rebuild edges only if pairs changed).
            # Here, pairs are part of topology signature, so if we are here, only values changed:
            # we update nothing (line colors are constant), but we keep for future extension.
            pass

        # Keep the data for inspector
        self._last_labels = labels
        self._last_t = t
        self._last_X = X
        self._last_lag = lag_mat

    def _add_edges(self, p, ptsn: np.ndarray, edges: List[Tuple[int, int, float]], *, lag_mat: Optional[np.ndarray]):
        import pyvista as pv

        pos = [(i, j, v) for (i, j, v) in edges if float(v) >= 0.0]
        neg = [(i, j, v) for (i, j, v) in edges if float(v) < 0.0]

        def _poly(sub: List[Tuple[int, int, float]]) -> Tuple[Optional[pv.PolyData], List[Tuple[int, int]]]:
            if not sub:
                return None, []
            pts2 = np.zeros((len(sub) * 2, 3), dtype=float)
            lines = np.zeros((len(sub), 3), dtype=np.int64)
            pairs: List[Tuple[int, int]] = []
            vals = np.zeros((len(sub),), dtype=float)
            lags = np.zeros((len(sub),), dtype=int)
            for k, (i, j, v) in enumerate(sub):
                pts2[2 * k] = ptsn[i]
                pts2[2 * k + 1] = ptsn[j]
                lines[k] = (2, 2 * k, 2 * k + 1)
                pairs.append((int(i), int(j)))
                vals[k] = float(v)
                if lag_mat is not None:
                    try:
                        lags[k] = int(lag_mat[int(i), int(j)])
                    except Exception:
                        lags[k] = 0
            poly = pv.PolyData()
            poly.points = pts2
            # Avoid implicit vertex cells on some PyVista versions
            try:
                poly.verts = np.empty((0,), dtype=np.int64)
            except Exception:
                pass
            poly.lines = lines.reshape(-1)
            poly.cell_data["r"] = vals
            poly.cell_data["i"] = np.asarray([a for a, _b in pairs], dtype=np.int32)
            poly.cell_data["j"] = np.asarray([b for _a, b in pairs], dtype=np.int32)
            poly.cell_data["lag_steps"] = lags
            return poly, pairs

        poly_pos, pairs_pos = _poly(pos)
        poly_neg, pairs_neg = _poly(neg)

        a_pos = None
        a_neg = None
        if poly_pos is not None:
            a_pos = p.add_mesh(poly_pos, color="#2ca02c", opacity=0.35, line_width=2, pickable=True)
        if poly_neg is not None:
            a_neg = p.add_mesh(poly_neg, color="#d62728", opacity=0.35, line_width=2, pickable=True)

        return a_pos, a_neg, (pairs_pos + pairs_neg)

    def _on_pick(self, picked) -> None:
        # PyVista returns a dataset (cell picked); best-effort extraction.
        try:
            # prefer cell data i/j
            if hasattr(picked, "cell_data") and "i" in picked.cell_data and "j" in picked.cell_data:
                i = int(np.asarray(picked.cell_data["i"]).ravel()[0])
                j = int(np.asarray(picked.cell_data["j"]).ravel()[0])
                self._open_inspector(i, j)
        except Exception:
            pass

    def _open_inspector(self, i: int, j: int) -> None:
        try:
            labels = list(getattr(self, "_last_labels", []))
            if not labels or i < 0 or j < 0 or i >= len(labels) or j >= len(labels):
                return
            t = np.asarray(getattr(self, "_last_t", np.zeros((0,), dtype=float)), dtype=float)
            X = np.asarray(getattr(self, "_last_X", np.zeros((0, 0), dtype=float)), dtype=float)
            if t.size < 2 or X.size == 0:
                return

            a = X[:, i]
            b = X[:, j]
            r = float(np.corrcoef(a, b)[0, 1]) if a.size > 2 else 0.0
            lag = None
            if getattr(self, "_last_lag", None) is not None:
                try:
                    lag = int(self._last_lag[i, j])
                except Exception:
                    lag = None

            title = f"{labels[i]} ↔ {labels[j]}"
            dlg = _EdgeInspector(self, title=title)
            msg = f"Pair: {labels[i]} vs {labels[j]}\nPearson r={r:.3f}"
            if lag is not None:
                msg += f"\nBest lag (steps)={lag:+d}"
            dlg.set_text(msg)

            # Time series
            if dlg.plot_ts.enabled():
                dlg.plot_ts.clear()
                _fig, ax = dlg.plot_ts.fig_ax()
                if ax is not None:
                    ax.plot(t, a, label=labels[i])
                    ax.plot(t, b, label=labels[j])
                    ax.legend(loc="best", fontsize=8)
                    ax.set_xlabel("t (s)")
                    ax.set_ylabel("signal (a.u.)")
                dlg.plot_ts.draw()

            # Scatter
            if dlg.plot_scatter.enabled():
                dlg.plot_scatter.clear()
                _fig, ax = dlg.plot_scatter.fig_ax()
                if ax is not None:
                    ax.scatter(a, b, s=6)
                    ax.set_xlabel(labels[i])
                    ax.set_ylabel(labels[j])
                dlg.plot_scatter.draw()

            # Rolling corr (cheap, bounded)
            if dlg.plot_roll.enabled():
                dlg.plot_roll.clear()
                _fig, ax = dlg.plot_roll.fig_ax()
                if ax is not None:
                    w = max(10, min(300, int(0.10 * len(t))))
                    rc = []
                    tt = []
                    for k in range(0, len(t) - w, max(1, w // 10)):
                        aa = a[k:k+w]
                        bb = b[k:k+w]
                        rr = float(np.corrcoef(aa, bb)[0, 1]) if aa.size > 2 else 0.0
                        rc.append(rr)
                        tt.append(float(t[k + w // 2]))
                    ax.plot(tt, rc)
                    ax.set_ylim(-1.05, 1.05)
                    ax.set_xlabel("t (s)")
                    ax.set_ylabel("rolling r")
                dlg.plot_roll.draw()

            dlg.exec_()
        except Exception:
            return

    # -------------------------
    # Export bundle
    # -------------------------

    def _export_bundle(self) -> None:
        if self._latest_cache_key is None:
            self.lbl_status.setText("Nothing to export: compute a matrix first.")
            return
        pack = self._matrix_cache.get(self._latest_cache_key, {})
        labels = list(pack.get("labels") or [])
        mat = np.asarray(pack.get("matrix"), dtype=float)

        # Choose folder (default: current run dir)
        default_dir = str(getattr(self._data, "run_dir", "") or "")
        out_dir = QFileDialog.getExistingDirectory(self, "Export FC figure bundle", default_dir or str(Path.cwd()))
        if not out_dir:
            return
        outp = Path(out_dir)

        # Files
        np.save(outp / "fc_matrix.npy", mat)
        try:
            np.savetxt(outp / "fc_matrix.csv", mat, delimiter=",")
        except Exception:
            pass

        # Build edge list as currently visualized
        seed_idx = labels.index(self._settings.seed_signal) if (self._settings.seed_signal in labels) else None
        sset = FCSparsifySettings(
            mode=self._settings.sparsify_mode,
            abs_threshold=self._settings.abs_threshold,
            top_k=self._settings.top_k,
            density=self._settings.density,
            mst_extras=self._settings.mst_extras,
        )
        edges = sparsify_edges(mat, sset, seed_index=seed_idx, focus_mode=self._settings.focus_mode, top_k_neighbors=(self._settings.top_k_neighbors if self._settings.focus_mode == "seed" else None), max_edges=int(self._settings.max_edges))

        net = {
            "schema_version": 1,
            "type": "functional_connectivity",
            "labels": labels,
            "edges": [{"i": int(i), "j": int(j), "value": float(v)} for (i, j, v) in edges],
            "compute": {
                "selected_signals": list(self._settings.selected_signals),
                "focus_mode": str(self._settings.focus_mode),
                "seed_signal": self._settings.seed_signal,
                "top_k_neighbors": int(self._settings.top_k_neighbors),
                "preprocess": {
                    "zscore": bool(self._settings.zscore),
                    "detrend": bool(self._settings.detrend),
                    "remove_global": bool(self._settings.remove_global),
                    "smoothing_win": int(self._settings.smoothing_win),
                },
                "metric": {"metric": str(self._settings.metric), "ridge": float(self._settings.ridge)},
                "sparsify": asdict(sset),
                "rolling": {"enabled": bool(self._settings.rolling_enabled), "window_s": float(self._settings.window_s), "step_s": float(self._settings.step_s), "window_index": int(self._settings.window_index)},
                "lagged": {"enabled": bool(self._settings.lag_enabled), "max_lag_s": float(self._settings.max_lag_s), "max_pairs": int(self._settings.lag_max_pairs)},
                "robustness": {"multi_run_dirs": list(self._settings.multi_run_dirs), "prevalence_threshold": float(self._settings.prevalence_threshold)},
                "delta": {"enabled": bool(self._settings.delta_mode), "run_a": self._settings.run_a, "run_b": self._settings.run_b, "eps": float(self._settings.delta_eps)},
            },
        }
        (outp / "fc_network.json").write_text(json.dumps(net, indent=2, sort_keys=True), encoding="utf-8")

        # Summary (simple, deterministic)
        abs_m = np.abs(mat)
        np.fill_diagonal(abs_m, 0.0)
        flat = []
        for i in range(abs_m.shape[0]):
            for j in range(i + 1, abs_m.shape[1]):
                flat.append((i, j, float(abs_m[i, j]), float(mat[i, j])))
        flat.sort(key=lambda t: t[2], reverse=True)
        top = flat[: min(50, len(flat))]
        deg = abs_m.sum(axis=0)
        hubs = sorted([(labels[i], float(deg[i])) for i in range(len(labels))], key=lambda t: t[1], reverse=True)[:10]
        summ = {
            "schema_version": 1,
            "top_edges": [{"a": labels[i], "b": labels[j], "abs": float(a), "value": float(v)} for (i, j, a, v) in top],
            "top_hubs": [{"label": n, "strength": float(s)} for (n, s) in hubs],
        }
        (outp / "fc_summary.json").write_text(json.dumps(summ, indent=2, sort_keys=True), encoding="utf-8")

        (outp / "view_settings.json").write_text(json.dumps(asdict(self._settings), indent=2, sort_keys=True, default=str), encoding="utf-8")

        # Screenshot (best effort; must not crash)
        try:
            if self._plotter is not None:
                img = self._plotter.screenshot(return_img=True)
                if img is not None:
                    import imageio.v2 as iio  # imageio is a dependency of pyvista in many installs; if missing, skip
                    iio.imwrite(str(outp / "fc_view.png"), img)
        except Exception:
            # Non-fatal: skip screenshot
            pass

        self.lbl_status.setText(f"Exported FC bundle to: {outp}")
        self.exported.emit(str(outp))

    # -------------------------
    # Rolling playback helpers
    # -------------------------

    def _toggle_play(self) -> None:
        # Only meaningful when rolling is enabled and windows exist.
        if not self.chk_rolling.isChecked():
            self.lbl_status.setText("Enable rolling/windowed connectivity to play.")
            return
        if self._is_playing:
            self._stop_play()
        else:
            # Need computed windows available
            if self._latest_cache_key is None:
                self.lbl_status.setText("Compute rolling connectivity first.")
                return
            pack = self._matrix_cache.get(self._latest_cache_key) or {}
            roll = pack.get("rolling") or {}
            wins = roll.get("wins")
            if not wins:
                self.lbl_status.setText("Compute rolling connectivity first.")
                return
            self._is_playing = True
            self.btn_play.setText("Pause")
            self._play_timer.start()

    def _stop_play(self) -> None:
        self._is_playing = False
        self.btn_play.setText("Play")
        self._play_timer.stop()

    def _play_step(self) -> None:
        if not self._is_playing:
            return
        if self._latest_cache_key is None:
            self._stop_play()
            return
        pack = self._matrix_cache.get(self._latest_cache_key) or {}
        roll = pack.get("rolling") or {}
        wins = roll.get("wins")
        if not wins:
            self._stop_play()
            return
        n = int(len(wins))
        if n <= 1:
            return
        cur = int(self.slider_window.value())
        nxt = (cur + 1) % n
        # This triggers request_refresh via connected valueChanged.
        self.slider_window.setValue(nxt)

    # -------------------------
    # Run selection helpers (robustness / delta)
    # -------------------------

    def _add_runs(self) -> None:
        dirs = QFileDialog.getExistingDirectory(self, "Select run directory (repeat to add more)", str(Path.cwd()))
        if not dirs:
            return
        # Single selection dialog; user can click multiple times to add.
        d = str(dirs)
        if d and d not in self._settings.multi_run_dirs:
            self._settings.multi_run_dirs.append(d)
        self.request_refresh("runs")

    def _clear_runs(self) -> None:
        self._settings.multi_run_dirs = []
        self.request_refresh("runs")

    def _pick_run(self, which: str) -> None:
        d = QFileDialog.getExistingDirectory(self, f"Pick Run {which}", str(Path.cwd()))
        if not d:
            return
        if which.upper() == "A":
            self._settings.run_a = str(d)
        else:
            self._settings.run_b = str(d)
        self.request_refresh("delta")