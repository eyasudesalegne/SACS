
"""Qt-embedded 3D brain network viewer (optional PyVista/VTK).

This widget renders:
- a transparent *real* brain mesh (MNI152-derived),
- neural populations and all neurons (no sampling),
- structural connectivity (region adjacency and optional sampled neuron edges),
- activity (binned firing rates) over time with scrub/play controls.

Dependencies are optional:
- If `pyvista` + `pyvistaqt` are available, the view is interactive.
- Otherwise, the widget displays installation instructions and remains non-fatal.

The GUI never blocks: heavy preprocessing is expected to be done outside this widget.
This widget performs bounded computations only (binning rates within caps).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List
from datetime import datetime, timezone

import numpy as np

from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtCore import QThreadPool
from PyQt5.QtWidgets import (
    QComboBox,
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QDoubleSpinBox,
    QVBoxLayout,
    QWidget,
    QGroupBox,
    QScrollArea,
    QSizePolicy,
)

from brain_sim.network_viz import (
    ActivityConfig,
    BrainMeshConfig,
    NetworkVizData,
    VizCaps,
    compute_region_activity,
    compute_neuron_activity_for_gids,
    load_brain_mesh,
    NetworkVizUnavailable,
)

from .workers import FunctionWorker


def _try_import_pyvistaqt():
    try:
        from pyvistaqt import QtInteractor  # type: ignore
        import pyvista as pv  # type: ignore
        return QtInteractor, pv
    except Exception:
        return None, None


def _json_default(o: Any):
    """JSON encoder for numpy/scalars."""
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    return str(o)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=_json_default), encoding="utf-8")


@dataclass
class _SceneHandles:
    points_mesh: object | None = None
    points_actor: object | None = None
    neuron_mesh: object | None = None
    neuron_actor: object | None = None
    neuron_points_actor: object | None = None
    # Connectivity is rendered in two layers:
    # 1) region-to-region bundles (truthful full network)
    # 2) optional neuron-to-neuron edges (detail mode)
    region_edges_mesh: object | None = None
    region_edges_actor: object | None = None
    region_edges_exc_mesh: object | None = None
    region_edges_inh_mesh: object | None = None
    region_edges_exc_actor: object | None = None
    region_edges_inh_actor: object | None = None
    region_arrows_exc_mesh: object | None = None
    region_arrows_inh_mesh: object | None = None
    region_arrows_exc_actor: object | None = None
    region_arrows_inh_actor: object | None = None
    neuron_edges_mesh: object | None = None
    neuron_edges_actor: object | None = None
    neuron_edges_exc_mesh: object | None = None
    neuron_edges_inh_mesh: object | None = None
    neuron_edges_exc_actor: object | None = None
    neuron_edges_inh_actor: object | None = None
    neuron_arrows_exc_mesh: object | None = None
    neuron_arrows_inh_mesh: object | None = None
    neuron_arrows_exc_actor: object | None = None
    neuron_arrows_inh_actor: object | None = None
    mesh_actor: object | None = None
    labels_actor: object | None = None
    guardrail_text_actor: object | None = None
    # Group D: highlighted paths overlay
    path_mesh: object | None = None
    path_actor: object | None = None


class BrainNetwork3DView(QWidget):
    """Interactive 3D brain network viewer (optional)."""

    # Selection signals: payloads are JSON-serializable dicts.
    nodeSelected = pyqtSignal(dict)
    edgeSelected = pyqtSignal(dict)
    selectionCleared = pyqtSignal()


    _sig_request_refresh = pyqtSignal(str)

    @dataclass
    class SelectionState:
        """Current selection (UI-independent)."""

        kind: str = "none"  # none|node|edge
        node_kind: Optional[str] = None  # region|population|neuron
        node_index: Optional[int] = None
        node_gid: Optional[int] = None
        edge_kind: Optional[str] = None  # region|neuron
        edge_index: Optional[int] = None

    # ---------------- Graph tools integration (Group D) ----------------

    def get_region_graph_snapshot(self) -> Optional[Dict[str, Any]]:
        """Return a small deterministic snapshot of the current region graph.

        This is intentionally UI-agnostic so external panels can compute metrics
        and paths without poking rendering internals.
        """
        v = self._vdata
        if v is None:
            return None
        try:
            names = tuple(str(x) for x in (v.region_names or []))
            r = len(names)

            w0 = (
                np.asarray(getattr(v, "region_adj_weight_mean", None), dtype=np.float64)
                if getattr(v, "region_adj_weight_mean", None) is not None
                else None
            )
            d0 = (
                np.asarray(getattr(v, "region_adj_delta_mean", None), dtype=np.float64)
                if getattr(v, "region_adj_delta_mean", None) is not None
                else None
            )
            if w0 is None or w0.shape != (r, r):
                w0 = np.zeros((r, r), dtype=np.float64)
            if d0 is None or d0.shape != (r, r):
                d0 = np.zeros((r, r), dtype=np.float64)

            mode = str(getattr(self._settings, "edge_color_mode", "effective") or "effective").lower().strip()
            if "delta" in mode and "ref" not in mode:
                w = d0
            elif "weight" in mode and "effective" not in mode:
                w = w0
            else:
                w = w0 + d0
            w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
            # Cheap hash: stable enough for caching in UI tools.
            h = hash((w.shape, float(np.sum(w)), float(np.sum(np.abs(w)))))
            return {"region_names": names, "w": w, "hash": int(h)}
        except Exception:
            return None

    def set_highlight_region_paths(self, paths: List[List[int]]) -> None:
        """Highlight one or more region paths in 3D.

        ``paths`` is a list of node-index sequences.
        """
        self._highlight_region_paths = [list(map(int, p)) for p in (paths or []) if p]
        self.request_refresh("highlight_paths")

    def focus_region(self, region_index: int) -> None:
        """Best-effort camera focus on a region centroid."""
        try:
            if self._plotter is None or self._vdata is None:
                return
            idx = int(region_index)
            if idx < 0 or idx >= len(self._vdata.region_centroids):
                return
            c = np.asarray(self._vdata.region_centroids[idx], dtype=float).ravel().tolist()
            try:
                self._plotter.camera.focal_point = c
            except Exception:
                pass
            try:
                self._plotter.reset_camera()
            except Exception:
                pass
            try:
                self._plotter.render()
            except Exception:
                pass
        except Exception:
            return

    @dataclass
    class ViewSettings:
        """Renderer state (UI-independent)."""
        mode: str = "regions"  # regions|neurons|hybrid
        show_labels: bool = True
        connectivity: str = "none"  # none|structural_w|structural_dw|neuron_w|neuron_dw
        edge_threshold: float = 0.0
        max_edges: int = 20000
        time_bin_index: int = 0
        fps: int = 12

        # Group A — semantics & visual encoding
        show_direction: bool = False
        color_by_sign: bool = True
        show_edge_type_structural: bool = True
        show_edge_type_delta: bool = True

        # Group C — activity overlays
        node_color_mode: str = "rate"  # rate|zscore|delta_vs_ref
        edge_color_mode: str = "effective"  # weight|delta|effective|delta_vs_ref
        show_only_changed_edges: bool = False
        delta_eps: float = 1e-6

        # Group C — reference run
        reference_run_dir: str = ""

    def __init__(self, parent: Optional[QWidget] = None, *, build_ui: bool = True):
        super().__init__(parent)

        self._log = logging.getLogger(__name__)
        self._settings = BrainNetwork3DView.ViewSettings()
        self._has_ui = bool(build_ui)
        self._ui_signals_connected = False
        self._refresh_pending = False

        # Refresh requests are always queued onto the Qt thread and coalesced.
        self._sig_request_refresh.connect(self._on_refresh_requested, type=Qt.QueuedConnection)


        self._QtInteractor, self._pv = _try_import_pyvistaqt()
        self._plotter = None
        self._handles = _SceneHandles()

        # Group D: highlighted region paths overlay (metrics/path tool)
        self._highlight_region_paths: List[List[int]] = []

        # Run directory is optional but enables richer provenance plumbing.
        self._run_dir: Optional[Path] = None
        self._prov_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._selection = BrainNetwork3DView.SelectionState()

        # Hover UI (region summary follows cursor)
        self._hover_label = None
        self._hover_picker = None
        self._hover_map_points_to_region = None
        self._hover_map_neurons_to_region = None
        self._hover_pop_names = None
        self._hover_pop_to_region = None

        # Click selection pickers
        self._click_point_picker = None
        self._click_cell_picker = None

        self._vdata: Optional[NetworkVizData] = None
        self._t_bins: Optional[np.ndarray] = None
        self._region_rates: Optional[np.ndarray] = None

        self._neuron_bins: Optional[np.ndarray] = None
        self._neuron_gids: Optional[np.ndarray] = None
        self._neuron_rates: Optional[np.ndarray] = None

        # Neuron-edge flashing support (set when neuron-level edges are rendered)
        self._disp_neuron_gids: Optional[np.ndarray] = None
        self._edge_src_idx: Optional[np.ndarray] = None
        self._edge_dst_idx: Optional[np.ndarray] = None
        self._edge_base_scalar: Optional[np.ndarray] = None
        self._edge_boost: float = 0.0


        # Optional time-varying plasticity scaling (from records mean_weight)
        self._weight_scale: Optional[np.ndarray] = None
        self._edge_is_region: bool = False
        # Mesh that receives edge scalar updates during playback.
        # Prefer neuron edges when available; otherwise use region bundles.
        self._active_edges_mesh: object | None = None
        # Display-space coordinates (centered for stable mesh fitting)
        self._disp_region_centroids: Optional[np.ndarray] = None
        self._disp_population_centroids: Optional[np.ndarray] = None
        self._disp_neuron_coords: Optional[np.ndarray] = None
        self._disp_center: Optional[np.ndarray] = None

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)

        # Animation update error throttling (prevents log spam and avoids full scene rebuild loops).
        self._last_anim_error_ts: float = 0.0

        if self._has_ui:
            self._build_ui()
            self._connect_ui_signals_once()
            self._sync_ui_from_settings()
            self._set_enabled(False)

    def _anim_warn(self, msg: str) -> None:
        """Rate-limited warnings for per-frame animation update issues."""
        try:
            now = time.time()
            if (now - float(getattr(self, "_last_anim_error_ts", 0.0))) >= 1.0:
                self._last_anim_error_ts = now
                self._log.warning(msg)
        except Exception:
            pass

    # ---------------- Provenance plumbing ----------------

    def set_run_dir(self, run_dir: Optional[str | Path]) -> None:
        """Provide the run directory for provenance lookup.

        This is UI-layer only; it does not modify simulation core APIs.
        """
        try:
            self._run_dir = Path(run_dir).resolve() if run_dir else None
        except Exception:
            self._run_dir = None
        self._prov_map = self._load_provenance_map(self._run_dir)

    def _load_provenance_map(self, run_dir: Optional[Path]) -> Dict[Tuple[str, str], Dict[str, Any]]:
        """Best-effort: load connectome_provenance.json into a lookup map.

        Never raises; returns empty map if unavailable.
        """
        if run_dir is None:
            return {}
        p = Path(run_dir) / "connectome_provenance.json"
        if not p.exists():
            return {}
        try:
            import json

            payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}

        out: Dict[Tuple[str, str], Dict[str, Any]] = {}
        try:
            edges = payload.get("edges", []) if isinstance(payload, dict) else []
            for e in edges or []:
                if not isinstance(e, dict):
                    continue
                pre = str(e.get("pre", ""))
                post = str(e.get("post", ""))
                if not pre or not post:
                    continue
                out[(pre, post)] = dict(e)
        except Exception:
            return {}
        return out

    # ---------------- UI ----------------

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)

        # Left controls
        controls = QVBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)

        self.lbl_status = QLabel("3D viewer idle.")
        self.lbl_status.setWordWrap(True)

        # Mode
        box_mode = QGroupBox("Display")
        fm = QFormLayout(box_mode)
        self.combo_mode = QComboBox()
        # Display modes:
        # - Regions only: region centroids only (fast, uncluttered)
        # - All neurons: region centroids + neuron cloud
        # - Hybrid: population markers + neuron cloud
        self.combo_mode.addItems(["Regions only", "All neurons", "Hybrid"])
        fm.addRow("Mode", self.combo_mode)

        self.chk_show_labels = QCheckBox("Show labels")
        self.chk_show_labels.setChecked(True)
        fm.addRow("", self.chk_show_labels)

        info = QLabel(
            "Neuron points are synthetic within-region scatter unless mask/mesh sampling is enabled."
        )
        info.setWordWrap(True)
        info.setStyleSheet("color: rgba(255,255,255,191);")
        fm.addRow("", info)

        self.combo_connectivity = QComboBox()
        self.combo_connectivity.addItems([
            "None",
            "Structural (weights)",
            "Structural (Δw)",
            # Neuron-level edges may be sampled for performance; user must explicitly select.
            "Neuron (weights, detail mode)",
            "Neuron (Δw, detail mode)",
        ])
        fm.addRow("Connectivity", self.combo_connectivity)

        # Group A: semantics & encoding
        self.chk_show_direction = QCheckBox("Show direction")
        self.chk_show_direction.setChecked(False)
        fm.addRow("", self.chk_show_direction)

        self.chk_color_by_sign = QCheckBox("Color by sign (exc/inh)")
        self.chk_color_by_sign.setChecked(True)
        fm.addRow("", self.chk_color_by_sign)

        edge_type_box = QHBoxLayout()
        self.chk_edge_type_structural = QCheckBox("Structural")
        self.chk_edge_type_structural.setChecked(True)
        self.chk_edge_type_delta = QCheckBox("Δ / induced")
        self.chk_edge_type_delta.setChecked(True)
        edge_type_box.addWidget(self.chk_edge_type_structural)
        edge_type_box.addWidget(self.chk_edge_type_delta)
        edge_type_w = QWidget()
        edge_type_w.setLayout(edge_type_box)
        fm.addRow("Edge types", edge_type_w)

        self.lbl_guardrail = QLabel(
            "<b>Mechanistic graph</b> (model-defined), not measured connectivity.<br/>"
            "Weights/metrics are unitless; missing provenance is shown as <i>Unknown</i>."
        )
        self.lbl_guardrail.setWordWrap(True)
        self.lbl_guardrail.setStyleSheet(
            "QLabel{color: rgba(0,0,0,200); background: rgba(255, 235, 140, 190);"
            "border-radius: 6px; padding: 6px;}"
        )
        fm.addRow("", self.lbl_guardrail)

        self.spin_edge_thresh = QDoubleSpinBox()
        self.spin_edge_thresh.setDecimals(4)
        self.spin_edge_thresh.setRange(0.0, 1e9)
        self.spin_edge_thresh.setSingleStep(0.01)
        self.spin_edge_thresh.setValue(0.0)
        fm.addRow("Edge threshold", self.spin_edge_thresh)

        self.spin_max_neurons = QSpinBox()
        self.spin_max_neurons.setRange(0, 10000000)
        self.spin_max_neurons.setValue(0)
        self.spin_max_neurons.setEnabled(False)  # non-negotiable: show all neurons
        fm.addRow("Neurons displayed", self.spin_max_neurons)

        self.spin_max_edges = QSpinBox()
        self.spin_max_edges.setRange(100, 5000000)
        self.spin_max_edges.setValue(20000)
        fm.addRow("Max edges", self.spin_max_edges)

        controls.addWidget(box_mode)

        # Non-fatal banner (e.g., missing provenance) shown below the main controls.
        self.lbl_banner = QLabel("")
        self.lbl_banner.setWordWrap(True)
        self.lbl_banner.setVisible(False)
        self.lbl_banner.setStyleSheet(
            "QLabel{color: rgba(0,0,0,220); background: rgba(255, 210, 210, 210);"
            "border-radius: 6px; padding: 6px;}"
        )
        controls.addWidget(self.lbl_banner)

        # Activity/time
        box_act = QGroupBox("Activity")
        fa = QFormLayout(box_act)

        self.spin_bin_ms = QSpinBox()
        self.spin_bin_ms.setRange(1, 5000)
        self.spin_bin_ms.setValue(50)
        fa.addRow("Bin (ms)", self.spin_bin_ms)

        self.spin_tau_ms = QSpinBox()
        self.spin_tau_ms.setRange(0, 60000)
        self.spin_tau_ms.setValue(0)
        fa.addRow("EMA τ (ms)", self.spin_tau_ms)

        self.btn_recompute = QPushButton("Recompute activity")
        self.btn_recompute.setProperty("primary", True)
        fa.addRow(self.btn_recompute)

        controls.addWidget(box_act)

        # Time scrub
        box_time = QGroupBox("Time")
        ft = QFormLayout(box_time)
        self.slider_t = QSlider(Qt.Horizontal)
        self.slider_t.setMinimum(0)
        self.slider_t.setMaximum(0)
        self.slider_t.setValue(0)
        ft.addRow("t", self.slider_t)

        self.lbl_t = QLabel("t = 0.000 s")
        ft.addRow("Current", self.lbl_t)

        self.spin_fps = QSpinBox()
        self.spin_fps.setRange(1, 60)
        self.spin_fps.setValue(12)
        ft.addRow("Playback FPS", self.spin_fps)

        hb = QHBoxLayout()
        self.btn_play = QPushButton("Play ▶")
        self.btn_play.setProperty("success", True)
        self.btn_stop = QPushButton("Stop ■")
        self.btn_stop.setProperty("danger", True)
        for b in (self.btn_play, self.btn_stop):
            b.setMinimumHeight(36)
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        hb.addWidget(self.btn_play)
        hb.addWidget(self.btn_stop)
        ft.addRow(hb)

        controls.addWidget(box_time)

        # Export
        box_ex = QGroupBox("Export")
        fe = QFormLayout(box_ex)
        self.btn_screenshot = QPushButton("Save screenshot…")
        self.btn_export_bundle = QPushButton("Export figure bundle…")
        self.btn_export_bundle.setProperty("primary", True)
        fe.addRow(self.btn_screenshot)
        fe.addRow(self.btn_export_bundle)
        controls.addWidget(box_ex)

        controls.addStretch(1)
        controls.addWidget(self.lbl_status)

        left_inner = QWidget()
        left_inner.setLayout(controls)

        # Wrap controls in a scroll area so resizing/minimize/maximize never clips text.
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QScrollArea.NoFrame)
        left_scroll.setWidget(left_inner)
        left_scroll.setMinimumWidth(340)

        # Right viewport
        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)

        if self._QtInteractor is None:
            self._disabled_label = QLabel(
                "3D Brain Network view is disabled.\n\n"
                "To enable it, install PyVista, VTK, and pyvistaqt:\n"
                "  conda install -c conda-forge pyvista vtk pyvistaqt\n"
                "or\n"
                "  pip install pyvista vtk pyvistaqt\n"
            )
            self._disabled_label.setAlignment(Qt.AlignCenter)
            self._disabled_label.setWordWrap(True)
            right.addWidget(self._disabled_label, 1)
            self._viewport = self._disabled_label
        else:
            self._plotter = self._QtInteractor(self)
            self._install_hover()
            # Light UI theme: use a subtle gray background so the transparent mesh is visible.
            try:
                self._plotter.set_background("#f6f7fb")
            except Exception:
                pass
            right.addWidget(self._plotter.interactor, 1)
            self._viewport = self._plotter.interactor

        right_w = QWidget()
        right_w.setLayout(right)

        root.addWidget(left_scroll, 0)
        root.addWidget(right_w, 1)

        # Signals



    def _set_enabled(self, enabled: bool) -> None:
        for w in [
            self.combo_mode,
            self.combo_connectivity,
            self.chk_show_direction,
            self.chk_color_by_sign,
            self.chk_edge_type_structural,
            self.chk_edge_type_delta,
            self.spin_edge_thresh,
            self.spin_bin_ms,
            self.spin_tau_ms,
            self.btn_recompute,
            self.slider_t,
            self.lbl_t,
            self.spin_fps,
            self.btn_play,
            self.btn_stop,
            self.btn_screenshot,
            getattr(self, "btn_export_bundle", None),
            self.spin_max_neurons,
            self.spin_max_edges,
        ]:
            if w is None:
                continue
            w.setEnabled(enabled)

    # ------------- Public API -------------



    def settings(self) -> "BrainNetwork3DView.ViewSettings":
        """Current renderer settings (UI-independent)."""
        return self._settings

    def request_refresh(self, reason: str = "state") -> None:
        """Queue a refresh on the Qt thread; coalesce repeated requests."""
        self._sig_request_refresh.emit(reason)

    def _on_refresh_requested(self, reason: str) -> None:
        if self._refresh_pending:
            return
        self._refresh_pending = True

        def _do():
            self._refresh_pending = False
            self._log.debug(
                "3D refresh (%s): mode=%s labels=%s conn=%s dir=%s sign=%s types=(S:%s D:%s) thresh=%g max_edges=%d",
                reason,
                self._settings.mode,
                self._settings.show_labels,
                self._settings.connectivity,
                self._settings.show_direction,
                self._settings.color_by_sign,
                self._settings.show_edge_type_structural,
                self._settings.show_edge_type_delta,
                self._settings.edge_threshold,
                self._settings.max_edges,
            )
            # Performance-critical: time scrub/playback must NOT rebuild the entire scene.
            # Only update scalar arrays / visibility incrementally.
            if str(reason) == "time_bin":
                self._update_time()
            else:
                self._refresh_scene()

        QTimer.singleShot(0, _do)

    def set_show_labels(self, value: bool) -> None:
        self._settings.show_labels = bool(value)
        self.request_refresh("show_labels")

    # ---- Group A public setters (UI-independent) ----

    def set_show_direction(self, value: bool) -> None:
        self._settings.show_direction = bool(value)
        self._sync_ui_from_settings()
        self._update_edge_visibility_and_styles()

    def set_color_by_sign(self, value: bool) -> None:
        self._settings.color_by_sign = bool(value)
        self._sync_ui_from_settings()
        self._update_edge_visibility_and_styles()

    def set_edge_type_filters(self, *, structural: bool | None = None, delta: bool | None = None) -> None:
        if structural is not None:
            self._settings.show_edge_type_structural = bool(structural)
        if delta is not None:
            self._settings.show_edge_type_delta = bool(delta)
        self._sync_ui_from_settings()
        self._update_edge_visibility_and_styles()

    def set_mode(self, mode: str) -> None:
        m = (mode or "").strip().lower()
        if m in ("regions", "regions only", "region"):
            self._settings.mode = "regions"
        elif m in ("neurons", "all neurons", "neuron"):
            self._settings.mode = "neurons"
        elif m in ("hybrid",):
            self._settings.mode = "hybrid"
        else:
            return
        self._sync_ui_from_settings()
        self.request_refresh("mode")

    def set_connectivity(self, key: str) -> None:
        k = (key or "").strip().lower()
        allowed = {"none", "structural_w", "structural_dw", "neuron_w", "neuron_dw"}
        if k not in allowed:
            return
        self._settings.connectivity = k
        self._sync_ui_from_settings()
        self.request_refresh("connectivity")

    def set_edge_threshold(self, value: float) -> None:
        self._settings.edge_threshold = float(value)
        self._sync_ui_from_settings()
        self.request_refresh("edge_threshold")

    def set_max_edges(self, value: int) -> None:
        self._settings.max_edges = int(value)
        self._sync_ui_from_settings()
        self.request_refresh("max_edges")

    def set_time_bin_index(self, value: int) -> None:
        self._settings.time_bin_index = max(0, int(value))
        self._update_time_label()
        # IMPORTANT: Do not call _sync_ui_from_settings() here.
        # Syncing UI widgets (especially the time slider itself) can trigger
        # valueChanged recursion and cause visible "blinking" during playback.
        self.request_refresh("time_bin")

    def set_fps(self, value: int) -> None:
        self._settings.fps = max(1, int(value))
        if getattr(self, "_timer", None) is not None:
            try:
                self._timer.setInterval(int(1000 / self._settings.fps))
            except Exception:
                pass
        self._sync_ui_from_settings()

    def _sync_ui_from_settings(self) -> None:
        if not getattr(self, "_has_ui", True):
            return
        mode_map = {"regions": "Regions only", "neurons": "All neurons", "hybrid": "Hybrid"}
        try:
            self.combo_mode.setCurrentText(mode_map.get(self._settings.mode, "Regions only"))
        except Exception:
            pass
        if hasattr(self, "chk_show_labels"):
            try:
                self.chk_show_labels.setChecked(bool(self._settings.show_labels))
            except Exception:
                pass
        conn_map = {
            "none": "None",
            "structural_w": "Structural (weights)",
            "structural_dw": "Structural (Δw)",
            "neuron_w": "Neuron (weights, detail mode)",
            "neuron_dw": "Neuron (Δw, detail mode)",
        }
        try:
            self.combo_connectivity.setCurrentText(conn_map.get(self._settings.connectivity, "None"))
        except Exception:
            pass
        try:
            self.spin_edge_thresh.setValue(float(self._settings.edge_threshold))
        except Exception:
            pass
        try:
            self.spin_max_edges.setValue(int(self._settings.max_edges))
        except Exception:
            pass
        try:
            self.spin_fps.setValue(int(self._settings.fps))
        except Exception:
            pass
        try:
            # Avoid recursion: only set if different, and block signals.
            v = int(self._settings.time_bin_index)
            if int(self.slider_t.value()) != v:
                self.slider_t.blockSignals(True)
                self.slider_t.setValue(v)
                self.slider_t.blockSignals(False)
        except Exception:
            pass

        for attr, widget_name in [
            ("show_direction", "chk_show_direction"),
            ("color_by_sign", "chk_color_by_sign"),
            ("show_edge_type_structural", "chk_edge_type_structural"),
            ("show_edge_type_delta", "chk_edge_type_delta"),
        ]:
            if hasattr(self, widget_name):
                try:
                    getattr(self, widget_name).setChecked(bool(getattr(self._settings, attr)))
                except Exception:
                    pass

    def _connect_ui_signals_once(self) -> None:
        if not getattr(self, "_has_ui", True) or getattr(self, "_ui_signals_connected", False):
            return
        self._ui_signals_connected = True
        self.combo_mode.currentTextChanged.connect(self._on_mode_changed)
        if hasattr(self, "chk_show_labels"):
            self.chk_show_labels.toggled.connect(self.set_show_labels)
        self.combo_connectivity.currentTextChanged.connect(self._on_connectivity_changed)
        if hasattr(self, "chk_show_direction"):
            self.chk_show_direction.toggled.connect(self._on_show_direction_changed)
        if hasattr(self, "chk_color_by_sign"):
            self.chk_color_by_sign.toggled.connect(self._on_color_by_sign_changed)
        if hasattr(self, "chk_edge_type_structural") and hasattr(self, "chk_edge_type_delta"):
            self.chk_edge_type_structural.toggled.connect(self._on_edge_type_filters_changed)
            self.chk_edge_type_delta.toggled.connect(self._on_edge_type_filters_changed)
        self.spin_edge_thresh.valueChanged.connect(lambda v: self.set_edge_threshold(float(v)))
        self.spin_max_edges.valueChanged.connect(lambda v: self.set_max_edges(int(v)))
        self.slider_t.valueChanged.connect(lambda v: self.set_time_bin_index(int(v)))
        self.spin_fps.valueChanged.connect(lambda v: self.set_fps(int(v)))
        # Buttons
        if hasattr(self, "btn_recompute"):
            self.btn_recompute.clicked.connect(self._on_recompute_clicked)
        if hasattr(self, "btn_play"):
            self.btn_play.clicked.connect(self._toggle_play)
        if hasattr(self, "btn_stop"):
            self.btn_stop.clicked.connect(self._stop)
        if hasattr(self, "btn_screenshot"):
            self.btn_screenshot.clicked.connect(self._save_screenshot)
        if hasattr(self, "btn_export_bundle"):
            self.btn_export_bundle.clicked.connect(self._export_figure_bundle)

    def _on_recompute_clicked(self) -> None:
        try:
            self._recompute_activity()
        finally:
            self.request_refresh("recompute_activity")

    def _on_mode_changed(self, text: str) -> None:
        t = (text or "").strip().lower()
        if t.startswith("regions"):
            self.set_mode("regions")
        elif t.startswith("all neurons"):
            self.set_mode("neurons")
        elif t.startswith("hybrid"):
            self.set_mode("hybrid")

    def _on_connectivity_changed(self, text: str) -> None:
        t = (text or "").strip().lower()
        if t.startswith("none"):
            self.set_connectivity("none")
        elif "structural" in t and "Δ" in text:
            self.set_connectivity("structural_dw")
        elif "structural" in t:
            self.set_connectivity("structural_w")
        elif "neuron" in t and "Δ" in text:
            self.set_connectivity("neuron_dw")
        elif "neuron" in t:
            self.set_connectivity("neuron_w")

    def _on_show_direction_changed(self, checked: bool) -> None:
        self.set_show_direction(bool(checked))

    def _on_color_by_sign_changed(self, checked: bool) -> None:
        self.set_color_by_sign(bool(checked))

    def _on_edge_type_filters_changed(self, _checked: bool) -> None:
        # Sync from widgets if they exist; otherwise this is a no-op.
        structural = bool(getattr(self, "chk_edge_type_structural", None).isChecked()) if hasattr(self, "chk_edge_type_structural") else True
        delta = bool(getattr(self, "chk_edge_type_delta", None).isChecked()) if hasattr(self, "chk_edge_type_delta") else True
        self.set_edge_type_filters(structural=structural, delta=delta)

    def _set_status(self, text: str) -> None:
        if getattr(self, "_has_ui", False) and hasattr(self, "lbl_status"):
            try:
                self.lbl_status.setText(text)
                return
            except Exception:
                pass
        self._log.debug("3D status: %s", text)

    def _set_banner(self, text: str) -> None:
        """Show a non-fatal banner message in the control panel (best effort)."""
        if not getattr(self, "_has_ui", False) or not hasattr(self, "lbl_banner"):
            if text:
                self._log.warning("3D banner: %s", text)
            return
        try:
            self.lbl_banner.setText(text or "")
            self.lbl_banner.setVisible(bool(text))
        except Exception:
            if text:
                self._log.warning("3D banner: %s", text)

    def _check_provenance_guardrails(self) -> None:
        """Non-fatal guardrails: warn if provenance/confidence is missing."""
        v = self._vdata
        meta = getattr(v, "metadata", None) if v is not None else None
        keys = []
        try:
            keys = list(meta.keys()) if isinstance(meta, dict) else []
        except Exception:
            keys = []
        has_prov = any("proven" in str(k).lower() or "citation" in str(k).lower() for k in keys)
        has_file = False
        try:
            has_file = bool(self._prov_map) or (self._run_dir is not None and (Path(self._run_dir) / "connectome_provenance.json").exists())
        except Exception:
            has_file = bool(self._prov_map)
        if not has_prov and not has_file:
            self._set_banner("Connectome provenance/confidence not found for this run. Showing edges with provenance = Unknown (non-fatal).")
            self._log.warning("3D view: provenance missing (metadata keys=%s, run_dir=%s)", keys, self._run_dir)
        else:
            self._set_banner("")

    def set_context(self, vdata: Optional[NetworkVizData]) -> None:
        """Provide visualization data (from SimulationData/run dir or live sim snapshot)."""
        self._vdata = vdata
        self._t_bins = None
        self._region_rates = None
        self._neuron_bins = None
        self._neuron_gids = None
        self._neuron_rates = None
        self._disp_neuron_gids = None
        self._edge_src_idx = None
        self._edge_dst_idx = None
        self._edge_base_scalar = None
        self._edge_boost = 0.0
        self._stop()

        if self._vdata is None:
            self._set_status("No run loaded.")
            if getattr(self, "_has_ui", False):
                self._set_enabled(False)
            self._clear_scene()
            return

        if getattr(self, "_has_ui", False):
            self._set_enabled(True)
        self._set_status("Loaded 3D data. Computing activity…")

        # Group A2 guardrails (non-fatal)
        self._check_provenance_guardrails()

        # Default to a richer view when possible
        try:
            self.combo_mode.setCurrentText("Hybrid")
        except Exception:
            pass
        try:
            # Default to truthful full-network view: region bundles.
            # Neuron-level edges are allowed only when the user explicitly enables "detail mode".
            if vdata is not None and getattr(vdata, "region_adj_weight_mean", None) is not None:
                self.combo_connectivity.setCurrentText("Structural (weights)")
            else:
                self.combo_connectivity.setCurrentText("None")
        except Exception:
            pass

        # Non-negotiable: show ALL neurons (no sampling). Keep a disabled readout.
        try:
            if vdata is not None and getattr(vdata, "neuron_gids", None) is not None:
                self.spin_max_neurons.setValue(int(np.asarray(vdata.neuron_gids).size))
        except Exception:
            pass
        self._recompute_activity()
        self._refresh_scene()

    def set_error(self, message: str) -> None:
        """Fail loudly (no fallback): show why truthful 3D viz is unavailable."""
        self._vdata = None
        self._t_bins = None
        self._region_rates = None
        self._neuron_bins = None
        self._neuron_gids = None
        self._neuron_rates = None
        self._disp_neuron_gids = None
        self._edge_src_idx = None
        self._edge_dst_idx = None
        self._edge_base_scalar = None
        self._edge_boost = 0.0
        self._stop()
        self._clear_scene()
        self._set_enabled(False)
        self._set_status(f"3D viz unavailable: {message}")

    # ------------- Activity -------------

    def _activity_cfg(self) -> ActivityConfig:
        bin_s = max(0.001, float(self.spin_bin_ms.value()) / 1000.0)
        tau_ms = int(self.spin_tau_ms.value())
        tau_s = float(tau_ms) / 1000.0 if tau_ms > 0 else None
        return ActivityConfig(bin_s=bin_s, ema_tau_s=tau_s, zscore=False)

    def _recompute_activity(self) -> None:
        if self._vdata is None:
            return
        cfg = self._activity_cfg()

        # Region activity always available
        try:
            t_bins, rates = compute_region_activity(self._vdata, cfg)
        except Exception as e:  # noqa: BLE001
            self._set_status(f"Failed to compute region activity: {e}")
            return
        self._t_bins = t_bins
        self._region_rates = rates

        # Neuron activity for all neurons (truthful).
        if self._vdata.neuron_gids is not None and getattr(self._vdata.neuron_gids, "size", 0):
            try:
                nb, ng, nr = compute_neuron_activity_for_gids(
                    self._vdata,
                    cfg,
                    gids=np.asarray(self._vdata.neuron_gids, dtype=np.int64),
                )
                self._neuron_bins, self._neuron_gids, self._neuron_rates = nb, ng, nr
            except Exception:
                # Not fatal: region activity still works.
                self._neuron_bins = self._neuron_gids = self._neuron_rates = None

        # Update slider
        if self._t_bins is not None:
            self.slider_t.blockSignals(True)
            self.slider_t.setMinimum(0)
            self.slider_t.setMaximum(max(0, int(self._t_bins.size - 1)))
            self.slider_t.setValue(0)
            self.slider_t.blockSignals(False)

        # Optional: derive a per-time-bin scaling for synaptic weights from run records.
        self._compute_weight_scale()

        self._set_status("Activity ready. Use the time slider or Play.")

    def _compute_weight_scale(self) -> None:
        """Compute a global per-time-bin edge scaling from run records.

        This is *optional* and is used only to scale the visual intensity of
        connectivity (region bundles or neuron edges) over time.

        Truthfulness rules:
        - We never invent weight traces.
        - If the run has no weight summary records, we simply leave
          ``self._weight_scale`` unset and the renderer uses a scale of 1.0.
        """

        self._weight_scale = None
        if self._vdata is None or self._t_bins is None or self._t_bins.size == 0:
            return

        meta = getattr(self._vdata, "metadata", None) or {}
        t_rec = meta.get("records_t", None)
        w_rec = meta.get("records_mean_weight", None)
        if t_rec is None or w_rec is None:
            return

        try:
            t_rec = np.asarray(t_rec, dtype=float).ravel()
            w_rec = np.asarray(w_rec, dtype=float).ravel()
        except Exception:
            return

        if t_rec.size < 2 or w_rec.size < 2 or t_rec.size != w_rec.size:
            return

        # Interpolate run-level mean weight trace onto activity time bins.
        try:
            tb = np.asarray(self._t_bins, dtype=float).ravel()
            w_interp = np.interp(tb, t_rec, w_rec, left=w_rec[0], right=w_rec[-1])
        except Exception:
            return

        # Normalize relative to the first value for stable visualization.
        w0 = float(w_interp[0])
        if not np.isfinite(w0) or abs(w0) < 1e-12:
            return
        scale = w_interp / w0

        # Keep in a reasonable range to avoid exploding colors/widths.
        scale = np.clip(scale, 0.1, 10.0)
        self._weight_scale = scale.astype(np.float32)

    # ------------- Scene -------------

    def _clear_scene(self) -> None:
        if self._plotter is None:
            return
        try:
            self._plotter.clear()
            self._plotter.reset_camera()
            self._plotter.render()
        except Exception:
            pass

    # ------------- VTK glyph helpers -------------

    def _add_glyph_spheres(
        self,
        poly: object,
        *,
        scalar_name: str,
        radius_mm: float,
        cmap: str,
        opacity: float,
    ) -> object:
        """Add GPU-instanced sphere glyphs for a point cloud.

        This uses VTK's vtkGlyph3DMapper, which is typically much faster than
        per-point sphere geometry for large clouds.

        Notes
        -----
        - ``poly`` must be a ``pyvista.PolyData`` with a point-data array named
          ``scalar_name``.
        - Scalars can be updated in-place by overwriting ``poly[scalar_name]``;
          the mapper will pick up changes when the dataset is marked modified.
        """
        if self._pv is None or self._plotter is None:
            raise RuntimeError("PyVista/plotter not initialized")

        # Prefer direct vtkmodules imports for maximum compatibility on Windows/conda.
        # Some builds expose partial symbols via pyvista._vtk; vtkmodules is more reliable.
        try:
            from vtkmodules.vtkFiltersSources import vtkSphereSource
            from vtkmodules.vtkRenderingCore import vtkActor, vtkGlyph3DMapper
        except Exception as e:  # noqa: BLE001
            raise RuntimeError("VTK glyph mapper unavailable") from e

        # Build a low-poly sphere source (good enough visually, cheap for instancing)
        sphere = vtkSphereSource()
        sphere.SetRadius(float(radius_mm))
        sphere.SetThetaResolution(10)
        sphere.SetPhiResolution(10)
        sphere.Update()

        mapper = vtkGlyph3DMapper()
        mapper.SetSourceConnection(sphere.GetOutputPort())
        # `poly` is expected to be a pyvista.PolyData (vtkPolyData underneath).
        mapper.SetInputData(poly)
        mapper.ScalingOff()  # fixed radius
        mapper.SetScalarModeToUsePointFieldData()
        mapper.SelectColorArray(str(scalar_name))
        mapper.SetColorModeToMapScalars()

        # Lookup table via PyVista for consistent cmap handling
        lut = self._pv.LookupTable(cmap=str(cmap))
        try:
            mapper.SetLookupTable(lut)
        except Exception:
            pass

        # Scalar range: keep stable even if all zeros
        try:
            arr = np.asarray(poly.point_data[scalar_name])
            vmin = float(np.nanmin(arr)) if arr.size else 0.0
            vmax = float(np.nanmax(arr)) if arr.size else 1.0
            if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
                vmin, vmax = 0.0, 1.0
        except Exception:
            vmin, vmax = 0.0, 1.0
        mapper.SetScalarRange(vmin, vmax)

        actor = vtkActor()
        actor.SetMapper(mapper)
        try:
            actor.GetProperty().SetOpacity(float(opacity))
        except Exception:
            pass

        self._plotter.add_actor(actor)
        return actor

    def _refresh_scene(self) -> None:
        if self._plotter is None or self._pv is None or self._vdata is None:
            return

        # full rebuild (bounded actors)
        self._plotter.clear()
        self._handles = _SceneHandles()

        # Guardrail overlay (always visible in the viewport, non-fatal).
        self._ensure_guardrail_overlay()

        # Hover UI (region summary follows cursor)
        self._hover_label = None
        self._hover_picker = None
        self._hover_map_points_to_region = None
        self._hover_map_neurons_to_region = None
        self._hover_pop_names = None
        self._hover_pop_to_region = None

        # Base geometry from data (untransformed). We will transform (shift/scale)
        # for display depending on the mesh frame.
        self._disp_region_centroids = np.asarray(self._vdata.region_centroids, dtype=np.float32) if self._vdata.region_centroids is not None else None
        self._disp_population_centroids = (
            np.asarray(self._vdata.population_centroids, dtype=np.float32) if getattr(self._vdata, "population_centroids", None) is not None else None
        )



        # Neuron coords/gids are REQUIRED for truthful modes.
        all_neuron_coords = np.asarray(self._vdata.neuron_coords, dtype=np.float32) if self._vdata.neuron_coords is not None else None
        all_neuron_gids = np.asarray(self._vdata.neuron_gids, dtype=np.int64) if self._vdata.neuron_gids is not None else None

        if all_neuron_coords is None or all_neuron_gids is None or all_neuron_coords.size == 0 or all_neuron_gids.size == 0:
            self._set_status("3D neuron rendering requires full neuron geometry. The required coordinates artifact is missing, or the simulation did not export it.")
            self._plotter.render()
            return
        if all_neuron_coords.shape[0] != all_neuron_gids.size:
            self._set_status("Malformed neuron geometry: gids and coords length mismatch")
            self._plotter.render()
            return

        # Ensure deterministic ordering by gid.
        order = np.argsort(all_neuron_gids.reshape(-1))
        self._disp_neuron_gids = all_neuron_gids.reshape(-1)[order]
        self._disp_neuron_coords = all_neuron_coords.reshape((-1, 3))[order].astype(np.float32)

        # Brain mesh: REAL MNI152 outer surface only (Option B: marching cubes).
        # No procedural fallback.
        try:
            mesh = load_brain_mesh(kind="mni152")
        except Exception as e:  # noqa: BLE001
            self._set_status(
                "3D disabled (real brain mesh unavailable). Install extras: "
                "pip install -e .[gui,atlas,3d]\nThen restart.\n" + str(e)
            )
            return

        # Ensure our display points live in the same coordinate space as the mesh.
        # For this project, we treat region/population centroids as atlas-derived
        # MNI coordinates.
        self._disp_center = np.zeros((3,), dtype=float)

        # Hard containment guarantee (non-negotiable): we DO NOT "fix" points here.
        # If any neuron is outside the brain mesh, we must fail loudly.
        # IMPORTANT: do not call PyVista's `select_interior_points` here; on some
        # Windows VTK stacks it routes through vtkImplicitPolyDataDistance and can
        # spam "No polygons to evaluate function!". Reuse the project-level
        # containment helper which calls vtkSelectEnclosedPoints directly.
        try:
            from ..network_viz import _points_inside_mask  # local import

            mask = _points_inside_mask(mesh, self._disp_neuron_coords)
            if mask is None or mask.size != int(self._disp_neuron_coords.shape[0]):
                raise RuntimeError("Containment test did not return a valid mask")
            if not bool(np.all(mask)):
                self._set_status(
                    f"Aborting render: {int(np.sum(~mask))} neuron points are outside the brain mesh. "
                    "Truthful visualization forbids correcting or projecting points."
                )
                return
        except Exception as e:  # noqa: BLE001
            self._set_status(
                "Aborting render: could not validate neuron containment inside the brain mesh. "
                "Install or repair VTK and PyVista, or run with exported artifacts.\n" + str(e)
            )
            return
        try:
            self._handles.mesh_actor = self._plotter.add_mesh(
                mesh,
                opacity=0.18,
                color="#c7c9d1",
                smooth_shading=True,
                show_edges=True,
                edge_color="#9ca3af",
                line_width=1.0,
            )
        except Exception:
            self._handles.mesh_actor = self._plotter.add_mesh(mesh, opacity=0.18, color="#c7c9d1")

        mode = str(self._settings.mode or "regions").lower()
        conn = str(self._settings.connectivity or "none").lower()
        thresh = float(self._settings.edge_threshold)
        max_edges = int(self._settings.max_edges)

        def _scalar_bar_style(title: str, *, position_y: float) -> dict:
            # Improve legibility over a complex 3D scene (mesh + neuron clouds).
            # Keep it "screenshot-ready" by default.
            return {
                "title": title,
                # NOTE: some PyVista versions do not accept 'background' / 'background_color'
                # kwargs. We apply background via VTK actor methods after creation.
                "shadow": False,
                # Smaller fonts reduce title/label overlap in horizontal bars
                # across VTK/PyVista builds.
                "title_font_size": 12,
                "label_font_size": 10,
                "n_labels": 5,
                "fmt": "%.4g",
                # Nearly full width and stacked vertically.
                "width": 0.88,
                # A slightly taller bar leaves room for the title above labels.
                "height": 0.08,
                "position_x": 0.06,
                "position_y": float(position_y),
            }

        def _enable_scalar_bar_background(title: str, *, bg_rgb=(1.0, 1.0, 1.0), bg_opacity: float = 0.78) -> None:
            """Enable scalar bar background across PyVista versions.

            We avoid passing background kwargs (incompatible in some releases) and
            instead use VTK actor methods when available.
            """
            try:
                sbs = getattr(self._plotter, "scalar_bars", None)
                if sbs is None:
                    return
                actors = None
                for attr in ("_scalar_bars", "_scalar_bar_actors"):
                    d = getattr(sbs, attr, None)
                    if isinstance(d, dict) and d:
                        actors = d
                        break
                if not isinstance(actors, dict):
                    return
                for key, actor in actors.items():
                    try:
                        actor_title = actor.GetTitle() if hasattr(actor, "GetTitle") else str(key)
                        if actor_title != title and str(key) != title:
                            continue
                        if hasattr(actor, "SetDrawBackground"):
                            actor.SetDrawBackground(True)
                        if hasattr(actor, "SetBackgroundColor"):
                            actor.SetBackgroundColor(*bg_rgb)
                        if hasattr(actor, "SetBackgroundOpacity"):
                            actor.SetBackgroundOpacity(float(bg_opacity))
                        return
                    except Exception:
                        continue
            except Exception:
                return

        # Determine bin index
        b = int(self._settings.time_bin_index)
        region_vals = None
        if self._region_rates is not None:
            region_vals = self._region_rates[min(b, self._region_rates.shape[0] - 1)]

        # Render points: either population centroids or region centroids.
        if region_vals is None:
            region_vals = np.zeros((len(self._vdata.region_names),), dtype=np.float32)

        # In "Hybrid" mode we render population markers + neurons.
        show_pops = ("hybrid" in mode) and (self._disp_population_centroids is not None) and self._disp_population_centroids.size

        if show_pops:
            pop_cent = self._disp_population_centroids.astype(np.float32)
            pop_names = getattr(self._vdata, "population_names", None) or []
            pop_ridx = getattr(self._vdata, "population_region_index", None)
            if pop_ridx is None or len(pop_names) != int(pop_cent.shape[0]):
                # Defensive fallback
                pop_names = [str(x) for x in self._vdata.region_names]
                pop_ridx = np.arange(len(pop_names), dtype=np.int64)

            # Population value = activity of its parent region.
            pop_vals = np.asarray(region_vals, dtype=np.float32)[np.asarray(pop_ridx, dtype=np.int64)]
            pts = self._pv.PolyData(pop_cent)
            pts["activity"] = pop_vals
            self._handles.points_mesh = pts
            self._handles.points_actor = self._plotter.add_mesh(
                pts,
                render_points_as_spheres=True,
                point_size=14.0,
                scalars="activity",
                cmap="viridis",
                show_scalar_bar=True,
                scalar_bar_args=_scalar_bar_style("Activity (Hz)", position_y=0.03),
            )
            _enable_scalar_bar_background("Activity (Hz)")
            self._layout_scalar_bars()

            # Hover mapping: point id -> parent region index.
            # This allows identifying regions even when labels are occluded by the neuron cloud.
            try:
                self._hover_map_points_to_region = np.asarray(pop_ridx, dtype=np.int64)
                self._hover_pop_names = [str(x) for x in pop_names]
            except Exception:
                self._hover_map_points_to_region = None
                self._hover_pop_names = None

            # Avoid always-on labels for population markers (can become dense).
            # Instead, show region centroid labels (optional) for orientation.
            self._handles.labels_actor = None
            if bool(self._settings.show_labels):
                try:
                    # In hybrid mode, always label REGION centroids (not population points),
                    # and use the already-computed display centroids for robustness.
                    rcent = np.asarray(self._disp_region_centroids, dtype=np.float32)
                    rlabels = [self._pretty_region_name(x) for x in self._vdata.region_names]

                    # PyVista compatibility: kwargs vary a lot by version.
                    # Attempt richest styling first, then fall back to minimal call.
                    try:
                        self._handles.labels_actor = self._plotter.add_point_labels(
                            rcent,
                            rlabels,
                            font_size=18,
                            point_size=10,
                            always_visible=True,
                            text_color="black",
                            shadow=True,
                        )
                    except Exception:
                        try:
                            self._handles.labels_actor = self._plotter.add_point_labels(
                                rcent,
                                rlabels,
                                font_size=18,
                                point_size=10,
                                always_visible=True,
                            )
                        except Exception:
                            self._handles.labels_actor = self._plotter.add_point_labels(rcent, rlabels)
                except Exception as e:
                    self._log.debug("Hybrid labels failed: %s", e)
                    self._handles.labels_actor = None
        else:
            rcent = self._disp_region_centroids.astype(np.float32)
            pts = self._pv.PolyData(rcent)
            pts["activity"] = np.asarray(region_vals, dtype=np.float32)
            self._handles.points_mesh = pts
            self._handles.points_actor = self._plotter.add_mesh(
                pts,
                render_points_as_spheres=True,
                point_size=14.0,
                scalars="activity",
                cmap="viridis",
                show_scalar_bar=True,
                scalar_bar_args=_scalar_bar_style("Activity (Hz)", position_y=0.03),
            )

            # Hover mapping: region point id -> region index.
            try:
                self._hover_map_points_to_region = np.arange(int(rcent.shape[0]), dtype=np.int64)
                self._hover_pop_names = None
            except Exception:
                self._hover_map_points_to_region = None
                self._hover_pop_names = None

            # Region labels (centroids) with a light background for visibility.
            try:
                labels = [self._pretty_region_name(x) for x in self._vdata.region_names]
                # PyVista compatibility: some versions don't support shape_* kwargs.
                try:
                    self._handles.labels_actor = self._plotter.add_point_labels(
                        rcent,
                        labels,
                        font_size=18,
                        point_size=8,
                        always_visible=True,
                    )
                except Exception:
                    self._handles.labels_actor = self._plotter.add_point_labels(rcent, labels)
            except Exception:
                self._handles.labels_actor = None

        # Optional neuron cloud
        if ("neuron" in mode or "hybrid" in mode) and self._disp_neuron_coords is not None and self._disp_neuron_coords.size:
            coords = self._disp_neuron_coords.astype(np.float32)
            # Use neuron activity if available, else zeros
            if self._neuron_rates is not None and self._neuron_rates.size:
                b2 = min(b, self._neuron_rates.shape[0] - 1)
                nvals = self._neuron_rates[b2]
            else:
                nvals = np.zeros((coords.shape[0],), dtype=np.float32)
            cloud = self._pv.PolyData(coords)
            cloud["activity"] = np.asarray(nvals, dtype=np.float32)
            self._handles.neuron_mesh = cloud
            # Hover mapping: neuron point id -> region index
            try:
                self._hover_map_neurons_to_region = np.asarray(getattr(self._vdata, "neuron_region_index", None), dtype=np.int64)
                if self._hover_map_neurons_to_region is None or self._hover_map_neurons_to_region.size != int(coords.shape[0]):
                    self._hover_map_neurons_to_region = None
            except Exception:
                self._hover_map_neurons_to_region = None
            # Performance: large clouds use GPU glyphing (vtkGlyph3DMapper) for fast spheres.
            # Smaller clouds can use PyVista's built-in point spheres.
            try:
                if int(cloud.n_points) >= 2000:
                    self._handles.neuron_actor = self._add_glyph_spheres(
                        cloud,
                        scalar_name="activity",
                        # In MNI space (mm), sub-millimeter spheres become
                        # effectively invisible when the whole brain is framed.
                        # Use a larger default so region clouds are clearly visible.
                        radius_mm=2.0,
                        cmap="plasma",
                        opacity=0.85,
                    )
                else:
                    self._handles.neuron_points_actor = self._plotter.add_mesh(
                        cloud,
                        render_points_as_spheres=True,
                        point_size=10.0,
                        scalars="activity",
                        cmap="plasma",
                        opacity=0.85,
                        # Activity scalar bar is shown by the region/population marker layer.
                        show_scalar_bar=False,
                    )
            except Exception as e:  # noqa: BLE001
                # Rendering-backend fallback (NOT a data fallback):
                # Some Windows VTK builds fail on vtkGlyph3DMapper even though basic
                # PolyData rendering works. We must still render the *truthful* neuron
                # geometry, so we fall back to point-spheres.
                try:
                    self._handles.neuron_actor = self._plotter.add_mesh(
                        cloud,
                        render_points_as_spheres=True,
                        point_size=12.0,
                        scalars="activity",
                        cmap="plasma",
                        opacity=0.80,
                        show_scalar_bar=False,
                    )
                    self._set_status(
                        "Neuron glyph mapper failed; using point-sphere rendering (truthful)."
                    )
                except Exception:
                    # If even point rendering fails, then we truly cannot show neurons.
                    self._set_status(
                        "3D neuron rendering failed (glyph and point). Verify VTK and PyVista installation.\n" + str(e)
                    )
                    return
        else:
            self._handles.neuron_mesh = None
            self._handles.neuron_actor = None


        # Connectivity overlay
        self._handles.region_edges_mesh = None
        self._handles.region_edges_actor = None
        self._handles.region_edges_exc_mesh = None
        self._handles.region_edges_inh_mesh = None
        self._handles.region_edges_exc_actor = None
        self._handles.region_edges_inh_actor = None
        self._handles.region_arrows_exc_mesh = None
        self._handles.region_arrows_inh_mesh = None
        self._handles.region_arrows_exc_actor = None
        self._handles.region_arrows_inh_actor = None
        self._handles.neuron_edges_mesh = None
        self._handles.neuron_edges_actor = None
        self._handles.neuron_edges_exc_mesh = None
        self._handles.neuron_edges_inh_mesh = None
        self._handles.neuron_edges_exc_actor = None
        self._handles.neuron_edges_inh_actor = None
        self._handles.neuron_arrows_exc_mesh = None
        self._handles.neuron_arrows_inh_mesh = None
        self._handles.neuron_arrows_exc_actor = None
        self._handles.neuron_arrows_inh_actor = None
        self._handles.path_mesh = None
        self._handles.path_actor = None
        self._edge_src_idx = None
        self._edge_dst_idx = None
        self._edge_base_scalar = None
        self._edge_boost = 0.0
        self._active_edges_mesh = None
        self._edge_is_region = False

        # Truthful policy: region-to-region bundles represent the full network and
        # should be available regardless of whether neuron-detail edges exist.
        # If connectivity is enabled, we always render bundles when the run provides
        # the region adjacency artifacts.
        if "none" not in conn:
            use_delta = "Δw" in (self.combo_connectivity.currentText() or "")
            mat = self._vdata.region_adj_delta_mean if use_delta else self._vdata.region_adj_weight_mean
            if mat is not None:
                self._add_region_edges(mat, thresh, max_edges)
            else:
                # Keep running; neuron edges may still be available.
                pass

            if "neuron" in conn:
                # Neuron-level edges are optional and only shown in detail mode.
                # If the run doesn't provide them, we keep bundles visible and
                # surface a clear status message.
                ok = self._add_neuron_edges(use_delta=use_delta, thresh=thresh, max_edges=max_edges)
                if not ok:
                    self._set_status(
                        "Neuron-level edges not available for this run (detail mode). Showing region bundles only."
                    )
            elif "structural" in conn and mat is None:
                self._set_status("No structural connectivity artifacts found for this run.")

        # Group D: highlight paths (if any)
        self._update_highlight_paths()

        # Finalize
        try:
            self._plotter.reset_camera()
            self._plotter.render()
        except Exception:
            pass



    def _add_region_edges(self, mat: np.ndarray, thresh: float, max_edges: int) -> None:
        pv = self._pv
        if pv is None or self._plotter is None:
            return
        cent = self._disp_region_centroids
        if cent is None or cent.size == 0:
            return
    
        R = mat.shape[0]
        edges: list[tuple[int, int]] = []
        scalars: list[float] = []
        for i in range(R):
            for j in range(R):
                if i == j:
                    continue
                v = float(mat[i, j])
                if abs(v) < thresh:
                    continue
                edges.append((i, j))
                scalars.append(v)
        if not edges:
            return
        if len(edges) > max_edges:
            order = np.argsort(-np.abs(np.asarray(scalars)))
            sel = order[:max_edges]
            edges = [edges[k] for k in sel]
            scalars = [scalars[k] for k in sel]
    
        scal = np.asarray(scalars, dtype=np.float32).reshape(-1)
        src_idx = np.asarray([e[0] for e in edges], dtype=np.int64)
        dst_idx = np.asarray([e[1] for e in edges], dtype=np.int64)

        is_exc = scal >= 0.0
        is_inh = ~is_exc

        def _build_line_poly(sel: np.ndarray) -> object | None:
            if sel.size == 0:
                return None
            pts = np.zeros((sel.size * 2, 3), dtype=np.float32)
            lines = np.zeros((sel.size, 3), dtype=np.int64)
            for kk, k in enumerate(sel.tolist()):
                i = int(src_idx[k])
                j = int(dst_idx[k])
                pts[2 * kk] = cent[i]
                pts[2 * kk + 1] = cent[j]
                lines[kk] = np.array([2, 2 * kk, 2 * kk + 1], dtype=np.int64)
            poly = pv.PolyData(pts)
            poly.lines = lines
            poly["edge_metric"] = np.repeat(scal[sel].astype(np.float32), 2)
            # Cell-level mapping for picking/inspection.
            try:
                poly.cell_data["edge_index"] = sel.astype(np.int32)
            except Exception:
                pass
            return poly

        def _build_arrow_glyph(sel: np.ndarray) -> object | None:
            if sel.size == 0:
                return None
            p = np.zeros((sel.size, 3), dtype=np.float32)
            v = np.zeros((sel.size, 3), dtype=np.float32)
            s = np.zeros((sel.size,), dtype=np.float32)
            for kk, k in enumerate(sel.tolist()):
                i = int(src_idx[k])
                j = int(dst_idx[k])
                vec = cent[j] - cent[i]
                n = float(np.linalg.norm(vec) + 1e-12)
                u = (vec / n).astype(np.float32)
                # place arrow slightly before the target to avoid overlapping the node sphere
                p[kk] = (cent[j] - u * min(6.0, 0.08 * n)).astype(np.float32)
                v[kk] = u
                s[kk] = float(max(2.5, 0.06 * n))
            pp = pv.PolyData(p)
            pp["vec"] = v
            pp["scale"] = s
            try:
                cone = pv.Cone(direction=(1.0, 0.0, 0.0), height=1.0, radius=0.5, resolution=14)
                return pp.glyph(orient="vec", scale="scale", factor=1.0, geom=cone)
            except Exception:
                return None

        exc_sel = np.nonzero(is_exc)[0]
        inh_sel = np.nonzero(is_inh)[0]
        poly_exc = _build_line_poly(exc_sel)
        poly_inh = _build_line_poly(inh_sel)
        self._handles.region_edges_exc_mesh = poly_exc
        self._handles.region_edges_inh_mesh = poly_inh
        # Keep a backward-compatible pointer for older code paths.
        self._handles.region_edges_mesh = poly_exc or poly_inh

        # For playback flashing, region bundles can be the active edge layer when
        # neuron-detail edges are absent.
        if self._active_edges_mesh is None:
            self._active_edges_mesh = poly_exc or poly_inh
            self._edge_is_region = True

        self._edge_src_idx = src_idx
        self._edge_dst_idx = dst_idx
        self._edge_base_scalar = scal
        self._edge_boost = float(np.nanmax(np.abs(self._edge_base_scalar)) + 1e-6) * 0.50

        def _enable_sb_bg(title: str, *, bg_rgb=(1.0, 1.0, 1.0), bg_opacity: float = 0.78) -> None:
            """Best-effort scalar-bar background across PyVista versions."""
            try:
                sbs = getattr(self._plotter, "scalar_bars", None)
                if sbs is None:
                    return
                actors = None
                for attr in ("_scalar_bars", "_scalar_bar_actors"):
                    d = getattr(sbs, attr, None)
                    if isinstance(d, dict) and d:
                        actors = d
                        break
                if not isinstance(actors, dict):
                    return
                for key, actor in actors.items():
                    try:
                        actor_title = actor.GetTitle() if hasattr(actor, "GetTitle") else str(key)
                        if actor_title != title and str(key) != title:
                            continue
                        if hasattr(actor, "SetDrawBackground"):
                            actor.SetDrawBackground(True)
                        if hasattr(actor, "SetBackgroundColor"):
                            actor.SetBackgroundColor(*bg_rgb)
                        if hasattr(actor, "SetBackgroundOpacity"):
                            actor.SetBackgroundOpacity(float(bg_opacity))
                        return
                    except Exception:
                        continue
            except Exception:
                return

        # Build arrow glyph meshes (always computed once per topology refresh).
        self._handles.region_arrows_exc_mesh = _build_arrow_glyph(exc_sel)
        self._handles.region_arrows_inh_mesh = _build_arrow_glyph(inh_sel)

        # Actors: create both excitatory and inhibitory layers so we can apply dashed styling.
        # Their visibility and scalar/solid coloring is managed in `_update_edge_visibility_and_styles()`.
        def _add_layer(poly_layer: object | None, *, show_sb: bool) -> object | None:
            if poly_layer is None:
                return None
            try:
                return self._plotter.add_mesh(
                    poly_layer,
                    scalars="edge_metric",
                    cmap="coolwarm",
                    line_width=2.8,
                    opacity=0.75,
                    show_scalar_bar=bool(show_sb),
                    # Leave more vertical space so the edge scalar bar never overlaps
                    # with other on-viewport annotations on small windows.
                    scalar_bar_args=_scalar_bar_style("Edge metric (unitless)", position_y=0.20) if show_sb else None,
                )
            except Exception:
                return self._plotter.add_mesh(poly_layer, line_width=2.8, opacity=0.75)

        # Only one scalar bar (prefer excit layer if present).
        self._handles.region_edges_exc_actor = _add_layer(poly_exc, show_sb=poly_exc is not None)
        self._handles.region_edges_inh_actor = _add_layer(poly_inh, show_sb=(poly_exc is None and poly_inh is not None))
        self._handles.region_edges_actor = self._handles.region_edges_exc_actor or self._handles.region_edges_inh_actor

        # Make edge layers pickable for the inspector (best-effort).
        for a in (self._handles.region_edges_exc_actor, self._handles.region_edges_inh_actor):
            try:
                if a is not None and hasattr(a, "SetPickable"):
                    a.SetPickable(True)
            except Exception:
                pass

        # Arrow actors (created even if direction is currently off; toggled via visibility).
        def _add_arrows(mesh: object | None) -> object | None:
            if mesh is None:
                return None
            try:
                return self._plotter.add_mesh(mesh, opacity=0.85, show_scalar_bar=False)
            except Exception:
                return None

        self._handles.region_arrows_exc_actor = _add_arrows(self._handles.region_arrows_exc_mesh)
        self._handles.region_arrows_inh_actor = _add_arrows(self._handles.region_arrows_inh_mesh)

        for a in (self._handles.region_arrows_exc_actor, self._handles.region_arrows_inh_actor):
            try:
                if a is not None and hasattr(a, "SetPickable"):
                    a.SetPickable(False)
            except Exception:
                pass

        # Best-effort scalar bar background
        if (self._handles.region_edges_exc_actor is not None) or (self._handles.region_edges_inh_actor is not None):
            _enable_sb_bg("Edge metric (unitless)")
        self._layout_scalar_bars()

        # Inhibitory dashing is best-effort (depends on VTK build).
        self._apply_inhibitory_style(self._handles.region_edges_inh_actor)

        # Apply visibility and style preferences.
        self._update_edge_visibility_and_styles()
    
    def _add_neuron_edges(self, *, use_delta: bool, thresh: float, max_edges: int) -> bool:
        """Render sampled neuron-to-neuron edges if available.
    
        Requires:
        - self._disp_neuron_coords and self._disp_neuron_gids (displayed neuron subset)
        - vdata.edge_src_gid / edge_dst_gid and associated metric arrays
    
        Edges are colored by weight (or Δw) and *flash* (increase magnitude) when either endpoint fires.
        """
        if self._pv is None or self._plotter is None or self._vdata is None:
            return False
        if self._disp_neuron_coords is None or self._disp_neuron_gids is None:
            self._set_status("Neuron edges unavailable (no neuron cloud for this run).")
            return False
    
        esrc = getattr(self._vdata, "edge_src_gid", None)
        edst = getattr(self._vdata, "edge_dst_gid", None)
        if esrc is None or edst is None:
            self._set_status("No neuron-edge artifacts found for this run.")
            return False
    
        metric = getattr(self._vdata, "edge_delta", None) if use_delta else getattr(self._vdata, "edge_weight", None)
        if metric is None:
            self._set_status("No neuron-edge metric found for this run.")
            return False
    
        esrc = np.asarray(esrc, dtype=np.int64).reshape(-1)
        edst = np.asarray(edst, dtype=np.int64).reshape(-1)
        metric = np.asarray(metric, dtype=np.float32).reshape(-1)
        if esrc.size == 0 or edst.size == 0 or metric.size == 0:
            return False
    
        gids = np.asarray(self._disp_neuron_gids, dtype=np.int64).reshape(-1)
        coords = np.asarray(self._disp_neuron_coords, dtype=np.float32).reshape((-1, 3))
        if gids.size == 0 or coords.size == 0:
            return False
    
        # Ensure sorted gid order for searchsorted mapping
        if not np.all(gids[:-1] <= gids[1:]):
            order = np.argsort(gids)
            gids = gids[order]
            coords = coords[order]
            self._disp_neuron_gids = gids
            self._disp_neuron_coords = coords
    
        ps = np.searchsorted(gids, esrc)
        pd = np.searchsorted(gids, edst)
        ok = (ps >= 0) & (ps < gids.size) & (pd >= 0) & (pd < gids.size)
        ok = ok & (gids[ps] == esrc) & (gids[pd] == edst)
        if not np.any(ok):
            self._set_status("Neuron-edge endpoints not in sampled neuron set.")
            return False
    
        ps = ps[ok].astype(np.int64)
        pd = pd[ok].astype(np.int64)
        mval = metric[ok].astype(np.float32)
    
        if thresh > 0:
            keep = np.abs(mval) >= float(thresh)
            ps, pd, mval = ps[keep], pd[keep], mval[keep]
    
        if mval.size == 0:
            return False
    
        if mval.size > int(max_edges):
            order = np.argsort(-np.abs(mval))
            sel = order[: int(max_edges)]
            ps, pd, mval = ps[sel], pd[sel], mval[sel]
    
        E = int(mval.size)
        pts = np.empty((E * 2, 3), dtype=np.float32)
        pts[0::2, :] = coords[ps]
        pts[1::2, :] = coords[pd]
    
        lines = np.empty((E, 3), dtype=np.int64)
        lines[:, 0] = 2
        lines[:, 1] = np.arange(0, 2 * E, 2, dtype=np.int64)
        lines[:, 2] = np.arange(1, 2 * E, 2, dtype=np.int64)
    
        is_exc = mval >= 0.0
        is_inh = ~is_exc

        def _build_line_poly(sel: np.ndarray) -> object | None:
            if sel.size == 0:
                return None
            pts2 = np.empty((sel.size * 2, 3), dtype=np.float32)
            pts2[0::2, :] = coords[ps[sel]]
            pts2[1::2, :] = coords[pd[sel]]
            lines2 = np.empty((sel.size, 3), dtype=np.int64)
            lines2[:, 0] = 2
            lines2[:, 1] = np.arange(0, 2 * sel.size, 2, dtype=np.int64)
            lines2[:, 2] = np.arange(1, 2 * sel.size, 2, dtype=np.int64)
            poly2 = self._pv.PolyData(pts2)
            poly2.lines = lines2
            poly2["edge_metric"] = np.repeat(mval[sel].astype(np.float32), 2)
            # Cell-level mapping for picking/inspection.
            try:
                poly2.cell_data["edge_index"] = sel.astype(np.int32)
            except Exception:
                pass
            return poly2

        def _build_arrow_glyph(sel: np.ndarray) -> object | None:
            if sel.size == 0:
                return None
            p = np.zeros((sel.size, 3), dtype=np.float32)
            v = np.zeros((sel.size, 3), dtype=np.float32)
            s = np.zeros((sel.size,), dtype=np.float32)
            for kk, k in enumerate(sel.tolist()):
                a = coords[ps[k]]
                b = coords[pd[k]]
                vec = b - a
                n = float(np.linalg.norm(vec) + 1e-12)
                u = (vec / n).astype(np.float32)
                p[kk] = (b - u * min(3.5, 0.10 * n)).astype(np.float32)
                v[kk] = u
                s[kk] = float(max(1.8, 0.08 * n))
            pp = self._pv.PolyData(p)
            pp["vec"] = v
            pp["scale"] = s
            try:
                cone = self._pv.Cone(direction=(1.0, 0.0, 0.0), height=1.0, radius=0.45, resolution=12)
                return pp.glyph(orient="vec", scale="scale", factor=1.0, geom=cone)
            except Exception:
                return None

        exc_sel = np.nonzero(is_exc)[0]
        inh_sel = np.nonzero(is_inh)[0]
        poly_exc = _build_line_poly(exc_sel)
        poly_inh = _build_line_poly(inh_sel)

        self._handles.neuron_edges_exc_mesh = poly_exc
        self._handles.neuron_edges_inh_mesh = poly_inh
        self._handles.neuron_edges_mesh = poly_exc or poly_inh
        self._active_edges_mesh = self._handles.neuron_edges_mesh
        self._edge_is_region = False
        self._edge_src_idx = ps
        self._edge_dst_idx = pd
        self._edge_base_scalar = mval
        self._edge_boost = float(np.nanmax(np.abs(mval)) + 1e-6) * 0.75
    
        def _add_layer(poly_layer: object | None) -> object | None:
            if poly_layer is None:
                return None
            try:
                return self._plotter.add_mesh(
                    poly_layer,
                    scalars="edge_metric",
                    cmap="coolwarm",
                    line_width=1.8,
                    opacity=0.65,
                    show_scalar_bar=False,
                )
            except Exception:
                return self._plotter.add_mesh(poly_layer, line_width=1.8, opacity=0.65)

        self._handles.neuron_edges_exc_actor = _add_layer(poly_exc)
        self._handles.neuron_edges_inh_actor = _add_layer(poly_inh)
        self._handles.neuron_edges_actor = self._handles.neuron_edges_exc_actor or self._handles.neuron_edges_inh_actor

        for a in (self._handles.neuron_edges_exc_actor, self._handles.neuron_edges_inh_actor):
            try:
                if a is not None and hasattr(a, "SetPickable"):
                    a.SetPickable(True)
            except Exception:
                pass

        self._handles.neuron_arrows_exc_mesh = _build_arrow_glyph(exc_sel)
        self._handles.neuron_arrows_inh_mesh = _build_arrow_glyph(inh_sel)

        def _add_arrows(mesh: object | None) -> object | None:
            if mesh is None:
                return None
            try:
                return self._plotter.add_mesh(mesh, opacity=0.85, show_scalar_bar=False)
            except Exception:
                return None

        self._handles.neuron_arrows_exc_actor = _add_arrows(self._handles.neuron_arrows_exc_mesh)
        self._handles.neuron_arrows_inh_actor = _add_arrows(self._handles.neuron_arrows_inh_mesh)

        for a in (self._handles.neuron_arrows_exc_actor, self._handles.neuron_arrows_inh_actor):
            try:
                if a is not None and hasattr(a, "SetPickable"):
                    a.SetPickable(False)
            except Exception:
                pass

        self._apply_inhibitory_style(self._handles.neuron_edges_inh_actor)

        self._update_edge_visibility_and_styles()

        return True

    # ------------- Group D: path highlighting overlay -------------

    def _update_highlight_paths(self) -> None:
        """Render highlighted region paths as a thin overlay."""
        if self._pv is None or self._plotter is None or self._vdata is None:
            return
        paths = getattr(self, "_highlight_region_paths", None) or []
        cent = self._disp_region_centroids
        if cent is None or cent.size == 0:
            return

        # Clear if empty
        if not paths:
            try:
                if self._handles.path_actor is not None:
                    self._handles.path_actor.SetVisibility(False)
            except Exception:
                pass
            return

        # Build a polyline set. Keep it simple: concatenate path segments.
        pts: List[List[float]] = []
        lines: List[int] = []
        pid = 0
        r = int(cent.shape[0])
        for p in paths:
            p = [int(x) for x in p if x is not None]
            p = [x for x in p if 0 <= x < r]
            if len(p) < 2:
                continue
            # Add points
            local_ids = []
            for idx in p:
                pts.append([float(cent[idx, 0]), float(cent[idx, 1]), float(cent[idx, 2])])
                local_ids.append(pid)
                pid += 1
            # Polyline connectivity
            lines.append(len(local_ids))
            lines.extend(local_ids)

        if pid < 2:
            return

        try:
            mesh = self._pv.PolyData(np.asarray(pts, dtype=np.float32))
            mesh.lines = np.asarray(lines, dtype=np.int64)
        except Exception:
            return

        # Replace actor (paths change infrequently)
        try:
            if self._handles.path_actor is not None:
                try:
                    self._plotter.remove_actor(self._handles.path_actor)
                except Exception:
                    pass
        except Exception:
            pass

        self._handles.path_mesh = mesh
        try:
            self._handles.path_actor = self._plotter.add_mesh(
                mesh,
                line_width=6,
                opacity=0.95,
                render_lines_as_tubes=True,
                color="#ffd54a",
                pickable=False,
            )
        except Exception:
            # non-fatal
            self._handles.path_actor = None

    # ------------- Group A: semantics & style updates -------------

    def _current_edge_type(self) -> str:
        """Return the active edge "type" for filtering.

        Today we support a minimal classification without touching simulation APIs:
        - structural_* => "structural"
        - *_dw (delta) => "delta" (plasticity/treatment-induced)
        """
        conn = (self._settings.connectivity or "none").lower().strip()
        if "dw" in conn or "delta" in conn:
            return "delta"
        if "none" in conn:
            return "none"
        return "structural"

    def _apply_inhibitory_style(self, actor: object | None) -> None:
        """Best-effort dashed styling for inhibitory edges (non-fatal).

        VTK support varies across builds; we try several APIs and fall back silently.
        """
        if actor is None:
            return
        try:
            prop = actor.GetProperty() if hasattr(actor, "GetProperty") else None
            if prop is None:
                return
            # VTK 9+ (best effort)
            for name, args in [
                ("SetLineStipplePattern", (0xF0F0,)),
                ("SetLineStippleRepeatFactor", (1,)),
                ("SetLineStipple", (1,)),
            ]:
                fn = getattr(prop, name, None)
                if callable(fn):
                    try:
                        fn(*args)
                    except Exception:
                        pass
        except Exception:
            return

    def _set_actor_scalar_mode(self, actor: object | None, *, use_scalars: bool, fixed_color: Tuple[float, float, float]) -> None:
        if actor is None:
            return
        try:
            mapper = actor.GetMapper() if hasattr(actor, "GetMapper") else None
            prop = actor.GetProperty() if hasattr(actor, "GetProperty") else None
            if mapper is None or prop is None:
                return
            if use_scalars:
                try:
                    mapper.ScalarVisibilityOn()
                except Exception:
                    pass
                try:
                    mapper.SelectColorArray("edge_metric")
                except Exception:
                    pass
                try:
                    mapper.SetScalarModeToUsePointFieldData()
                except Exception:
                    pass
                # Prefer a coolwarm-like LUT when available.
                try:
                    if self._pv is not None:
                        mapper.SetLookupTable(self._pv.LookupTable(cmap="coolwarm"))
                except Exception:
                    pass
            else:
                try:
                    mapper.ScalarVisibilityOff()
                except Exception:
                    pass
                try:
                    prop.SetColor(float(fixed_color[0]), float(fixed_color[1]), float(fixed_color[2]))
                except Exception:
                    pass
        except Exception:
            return

    def _update_edge_visibility_and_styles(self) -> None:
        """Update edge actor visibility and styling without rebuilding geometry."""
        if self._plotter is None:
            return

        conn = (self._settings.connectivity or "none").lower().strip()
        edge_type = self._current_edge_type()

        type_ok = True
        if edge_type == "structural":
            type_ok = bool(self._settings.show_edge_type_structural)
        elif edge_type == "delta":
            type_ok = bool(self._settings.show_edge_type_delta)
        elif edge_type == "none":
            type_ok = False

        show_region = ("none" not in conn) and type_ok
        show_neuron = ("neuron" in conn) and type_ok
        show_arrows = bool(self._settings.show_direction) and type_ok

        # Color-by-sign means fixed colors; otherwise use scalar mapping.
        use_scalars = not bool(self._settings.color_by_sign)
        exc_color = (0.85, 0.25, 0.25)
        inh_color = (0.20, 0.35, 0.80)

        # Region edges
        for act, color in [
            (self._handles.region_edges_exc_actor, exc_color),
            (self._handles.region_edges_inh_actor, inh_color),
        ]:
            self._set_actor_scalar_mode(act, use_scalars=use_scalars, fixed_color=color)
            try:
                if act is not None:
                    act.SetVisibility(int(show_region))
            except Exception:
                pass

        # Neuron edges
        for act, color in [
            (self._handles.neuron_edges_exc_actor, exc_color),
            (self._handles.neuron_edges_inh_actor, inh_color),
        ]:
            self._set_actor_scalar_mode(act, use_scalars=use_scalars, fixed_color=color)
            try:
                if act is not None:
                    act.SetVisibility(int(show_neuron))
            except Exception:
                pass

        # Arrow actors
        for act in [
            self._handles.region_arrows_exc_actor,
            self._handles.region_arrows_inh_actor,
        ]:
            try:
                if act is not None:
                    act.SetVisibility(int(show_region and show_arrows))
            except Exception:
                pass
        for act in [
            self._handles.neuron_arrows_exc_actor,
            self._handles.neuron_arrows_inh_actor,
        ]:
            try:
                if act is not None:
                    act.SetVisibility(int(show_neuron and show_arrows))
            except Exception:
                pass

        # Make sure arrow colors match current sign style (fixed).
        if not use_scalars:
            for act, color in [
                (self._handles.region_arrows_exc_actor, exc_color),
                (self._handles.region_arrows_inh_actor, inh_color),
                (self._handles.neuron_arrows_exc_actor, exc_color),
                (self._handles.neuron_arrows_inh_actor, inh_color),
            ]:
                try:
                    if act is not None and hasattr(act, "GetProperty"):
                        act.GetProperty().SetColor(*color)
                except Exception:
                    pass

        self._ensure_guardrail_overlay()
        try:
            self._plotter.render()
        except Exception:
            pass

    
    def _layout_scalar_bars(self) -> None:
        """Force scalar bar layout so Activity/Edge bars never overlap.

        Some PyVista/VTK builds ignore scalar_bar_args positioning; this uses VTK
        actor methods when available.
        """
        if self._plotter is None:
            return
        try:
            sbs = getattr(self._plotter, "scalar_bars", None)
            if sbs is None:
                return

            # Store VTK 2D text actors for scalar-bar title overlays.
            if not hasattr(self, "_sb_title_overlays"):
                self._sb_title_overlays = {}
            # Store "A"/"B" markers and a compact legend box.
            if not hasattr(self, "_sb_ab_overlays"):
                self._sb_ab_overlays = {}
            if not hasattr(self, "_sb_legend_overlay"):
                self._sb_legend_overlay = None
            actors = None
            for attr in ("_scalar_bars", "_scalar_bar_actors"):
                d = getattr(sbs, attr, None)
                if isinstance(d, dict) and d:
                    actors = d
                    break
            if not isinstance(actors, dict):
                return

            # Desired stacked layout at bottom of viewport.
            # Title keys differ across PyVista/VTK versions:
            # some use the scalar array name (e.g. 'activity', 'edge_metric')
            # rather than the provided title. Support both.
            layout = {
                "Activity (Hz)": dict(x=0.06, y=0.02, w=0.88, h=0.08),
                "activity": dict(x=0.06, y=0.02, w=0.88, h=0.08),
                "Edge metric (unitless)": dict(x=0.06, y=0.12, w=0.88, h=0.08),
                "edge_metric": dict(x=0.06, y=0.12, w=0.88, h=0.08),
            }

            for _key, actor in actors.items():
                try:
                    title = actor.GetTitle() if hasattr(actor, "GetTitle") else str(_key)
                    key = str(_key)
                    if title not in layout and key not in layout:
                        continue
                    cfg = layout[title] if title in layout else layout[key]
                    if hasattr(actor, "SetPosition"):
                        actor.SetPosition(float(cfg["x"]), float(cfg["y"]))
                    if hasattr(actor, "SetPosition2"):
                        actor.SetPosition2(float(cfg["w"]), float(cfg["h"]))

                    # Reduce internal title/label overlap (VTK scalar bar ratios).
                    # These methods are not available on all builds, so best-effort.
                    if hasattr(actor, "SetTitleRatio"):
                        try:
                            actor.SetTitleRatio(0.25)
                        except Exception:
                            pass
                    if hasattr(actor, "SetBarRatio"):
                        try:
                            actor.SetBarRatio(0.6)
                        except Exception:
                            pass
                    if hasattr(actor, "SetTextPad"):
                        try:
                            actor.SetTextPad(4)
                        except Exception:
                            pass
                    if hasattr(actor, "SetNumberOfLabels"):
                        try:
                            actor.SetNumberOfLabels(5)
                        except Exception:
                            pass
                    # Background for legibility (best effort).
                    if hasattr(actor, "SetDrawBackground"):
                        actor.SetDrawBackground(True)
                    if hasattr(actor, "SetBackgroundColor"):
                        actor.SetBackgroundColor(1.0, 1.0, 1.0)
                    if hasattr(actor, "SetBackgroundOpacity"):
                        actor.SetBackgroundOpacity(0.82)

                    # --- Critical fix: prevent title/label overlap (VTK behavior varies) ---
                    # Some VTK versions draw the scalar-bar title on top of tick labels.
                    # We hide the scalar-bar title and draw our own 2D overlay text above.
                    try:
                        if hasattr(actor, "SetTitle"):
                            actor.SetTitle("")
                    except Exception:
                        pass

                    try:
                        # We intentionally do NOT draw per-bar titles because the compact legend (A/B)
                        # already explains the meaning. Leaving titles on some VTK builds can overlap
                        # ticks or appear redundant (e.g. 'edge_metric').
                        txt = self._sb_title_overlays.get(key)
                        if txt is not None:
                            try:
                                txt.SetInput("")
                            except Exception:
                                pass
                            try:
                                txt.SetVisibility(0)
                            except Exception:
                                pass
                    except Exception:
                        # Best-effort; never crash UI.
                        pass
                except Exception:
                    continue

            # --- Add compact legend + A/B labels near the stacked scalar bars ---
            # Implemented as 2D overlays for consistent placement across VTK builds.
            try:
                # VTK import compatibility: prefer vtkmodules, fall back to vtk.
                try:
                    from vtkmodules.vtkRenderingCore import vtkTextActor  # type: ignore
                except Exception:  # pragma: no cover
                    import vtk  # type: ignore
                    vtkTextActor = vtk.vtkTextActor  # type: ignore

                def _set_norm_pos(act, x: float, y: float) -> None:
                    if hasattr(act, "SetPositionNormalizedViewport"):
                        act.SetPositionNormalizedViewport(float(x), float(y))
                        return
                    pc = act.GetPositionCoordinate() if hasattr(act, "GetPositionCoordinate") else None
                    if pc is not None and hasattr(pc, "SetCoordinateSystemToNormalizedViewport"):
                        pc.SetCoordinateSystemToNormalizedViewport()
                        pc.SetValue(float(x), float(y))
                    else:
                        act.SetPosition(10, 10)

                def _ensure_text_actor(name: str) -> "vtkTextActor":
                    act = self._sb_ab_overlays.get(name)
                    if act is None:
                        act = vtkTextActor()
                        self._sb_ab_overlays[name] = act
                    # Ensure attached (renderer may recreate / drop props on some events)
                    try:
                        if hasattr(self._plotter.renderer, "HasViewProp") and not self._plotter.renderer.HasViewProp(act):
                            self._plotter.renderer.AddActor2D(act)
                        elif not hasattr(self._plotter.renderer, "HasViewProp"):
                            self._plotter.renderer.AddActor2D(act)
                    except Exception:
                        try:
                            self._plotter.renderer.AddActor2D(act)
                        except Exception:
                            pass
                    try:
                        act.SetVisibility(1)
                    except Exception:
                        pass
                    return act

                # Normalized positions aligned with the layout above.
                # Place the "A" and "B" labels at the left, vertically centered.
                # A little inset so the label is never clipped by the viewport edge.
                x_label = 0.03
                # A -> Edge metric bar (y=0.12, h=0.08)
                a = _ensure_text_actor("sb_label_A")
                a.SetInput("A")
                _set_norm_pos(a, x_label, 0.12 + 0.08 * 0.35)
                ap = a.GetTextProperty()
                ap.SetFontSize(14)
                ap.SetBold(1)
                ap.SetJustificationToLeft()
                ap.SetVerticalJustificationToBottom()
                try:
                    ap.SetColor(1.0, 1.0, 1.0)
                    ap.SetBackgroundColor(0.0, 0.0, 0.0)
                    ap.SetBackgroundOpacity(0.55)
                    ap.SetBackground(1)
                except Exception:
                    pass

                # B -> Activity bar (y=0.02, h=0.08)
                b = _ensure_text_actor("sb_label_B")
                b.SetInput("B")
                _set_norm_pos(b, x_label, 0.02 + 0.08 * 0.35)
                bp = b.GetTextProperty()
                bp.SetFontSize(14)
                bp.SetBold(1)
                bp.SetJustificationToLeft()
                bp.SetVerticalJustificationToBottom()
                try:
                    bp.SetColor(1.0, 1.0, 1.0)
                    bp.SetBackgroundColor(0.0, 0.0, 0.0)
                    bp.SetBackgroundOpacity(0.55)
                    bp.SetBackground(1)
                except Exception:
                    pass

                # Compact legend box (above the bars).
                if self._sb_legend_overlay is None:
                    self._sb_legend_overlay = vtkTextActor()
                # Ensure legend actor is attached.
                try:
                    if hasattr(self._plotter.renderer, "HasViewProp") and not self._plotter.renderer.HasViewProp(self._sb_legend_overlay):
                        self._plotter.renderer.AddActor2D(self._sb_legend_overlay)
                    elif not hasattr(self._plotter.renderer, "HasViewProp"):
                        self._plotter.renderer.AddActor2D(self._sb_legend_overlay)
                except Exception:
                    try:
                        self._plotter.renderer.AddActor2D(self._sb_legend_overlay)
                    except Exception:
                        pass
                legend = self._sb_legend_overlay
                legend.SetInput("A — Edge metric (unitless)\nB — Activity (Hz)")
                # Put legend in the top-left of the viewport so it never
                # overlaps the scalar-bar tick labels.
                _set_norm_pos(legend, 0.02, 0.98)
                try:
                    legend.SetVisibility(1)
                except Exception:
                    pass
                lp = legend.GetTextProperty()
                lp.SetFontSize(12)
                lp.SetBold(1)
                lp.SetJustificationToLeft()
                # y-position is near the top of the viewport.
                try:
                    lp.SetVerticalJustificationToTop()
                except Exception:
                    lp.SetVerticalJustificationToBottom()
                # Background + color for legibility on dark UI.
                try:
                    lp.SetColor(1.0, 1.0, 1.0)
                    lp.SetBackgroundColor(0.0, 0.0, 0.0)
                    lp.SetBackgroundOpacity(0.75)
                    lp.SetBackground(1)
                    # Optional framed box if supported by the VTK build.
                    if hasattr(lp, "SetFrame"):
                        lp.SetFrame(1)
                    if hasattr(lp, "SetFrameColor"):
                        lp.SetFrameColor(1.0, 1.0, 1.0)
                except Exception:
                    pass
            except Exception:
                # Best-effort only.
                pass

            # Make sure overlays appear immediately.
            try:
                self._plotter.render()
            except Exception:
                pass
        except Exception:
            return

    def _update_actor_scalar_range(self, actor, *, vmin: float, vmax: float) -> None:
        """Update scalar range so scalar-bar labels reflect current data.

        Some VTK/PyVista builds keep the lookup-table range fixed after initial
        mesh creation, which makes scalar bar numbers appear "stuck" even though
        the scalars change. We update the mapper/LUT ranges in a version-tolerant
        way.
        """
        if actor is None:
            return
        if not np.isfinite(vmin) or not np.isfinite(vmax):
            return
        if vmax <= vmin:
            vmax = vmin + 1e-9
        try:
            mapper = getattr(actor, "mapper", None)
            if mapper is not None:
                try:
                    mapper.SetScalarRange(float(vmin), float(vmax))
                except Exception:
                    try:
                        mapper.scalar_range = (float(vmin), float(vmax))
                    except Exception:
                        pass
                try:
                    lut = getattr(mapper, "lookup_table", None)
                    if lut is not None and hasattr(lut, "SetRange"):
                        lut.SetRange(float(vmin), float(vmax))
                except Exception:
                    pass
                return
        except Exception:
            pass
        try:
            m = actor.GetMapper() if hasattr(actor, "GetMapper") else None
            if m is not None and hasattr(m, "SetScalarRange"):
                m.SetScalarRange(float(vmin), float(vmax))
        except Exception:
            pass

    def _ensure_guardrail_overlay(self) -> None:
        """Ensure the always-visible guardrail note exists in the 3D viewport."""
        if self._plotter is None:
            return
        if getattr(self._handles, "guardrail_text_actor", None) is not None:
            return
        try:
            self._handles.guardrail_text_actor = self._plotter.add_text(
                "Mechanistic graph (model-defined), not measured connectivity. Weights are unitless.",
                position="lower_left",
                font_size=9,
                color="black",
                shadow=False,
            )
        except Exception:
            self._handles.guardrail_text_actor = None

    def _update_time_label(self, *_args) -> None:
        """Qt slot for slider updates.

        We keep the heavy lifting in `_update_time()`; this wrapper exists so
        signal/slot wiring never breaks if Qt passes an int value.
        """
        self._update_time()
        
    def _update_time(self) -> None:
        if self._plotter is None or self._handles.points_mesh is None or self._vdata is None:
            return
        b = int(self._settings.time_bin_index)

        # We will batch all scalar updates and render once at the end to avoid flicker.
        needs_render = False

        # Update time label (best effort)
        try:
            if self._t_bins is not None and self._t_bins.size:
                t = float(self._t_bins[min(b, self._t_bins.size - 1)])
            else:
                cfg = self._activity_cfg()
                t = float(b) * float(cfg.bin_s)
            self.lbl_t.setText(f"t = {t:.3f} s")
        except Exception:
            pass
    
        # Update region activity scalars (mapped to rendered point layer)
        if self._region_rates is not None and self._region_rates.size:
            region_vals = self._region_rates[min(b, self._region_rates.shape[0] - 1)].astype(np.float32)
            try:
                # In hybrid mode, the rendered point layer may be *populations* (not regions).
                # Map region activity onto points via the hover map if available.
                pts = self._handles.points_mesh
                n_pts = int(getattr(pts, "n_points", 0) or 0) if pts is not None else 0

                mapped = None
                idx = getattr(self, "_hover_map_points_to_region", None)
                if idx is not None:
                    try:
                        idx = np.asarray(idx, dtype=np.int64).ravel()
                        if n_pts and idx.size == n_pts:
                            mapped = region_vals[np.clip(idx, 0, max(0, region_vals.size - 1))]
                    except Exception:
                        mapped = None

                if mapped is None:
                    # Fallback: direct assignment when shapes match.
                    if n_pts and int(region_vals.size) != n_pts:
                        # Do not rebuild the scene every frame; just skip this update.
                        # A mismatch here typically indicates that the point layer is not "regions".
                        mapped = None
                    else:
                        mapped = region_vals

                if mapped is not None:
                    self._handles.points_mesh["activity"] = np.asarray(mapped, dtype=np.float32)
                    try:
                        arr = self._handles.points_mesh.point_data.get("activity")
                        if hasattr(arr, "Modified"):
                            arr.Modified()
                    except Exception:
                        pass
                    # Keep scalar-bar labels in sync with current data range.
                    try:
                        vmin = float(np.nanmin(mapped))
                        vmax = float(np.nanmax(mapped))
                        self._update_actor_scalar_range(self._handles.points_actor, vmin=vmin, vmax=vmax)
                    except Exception:
                        pass
                    needs_render = True
            except Exception:
                # Do NOT rebuild the scene every frame; that causes "blinking".
                # Skip this frame's region scalar update instead.
                self._anim_warn("3D update: failed to update region activity scalars; skipping frame update.")
    
        # Update neuron cloud scalars (if present)
        if self._handles.neuron_mesh is not None and self._neuron_rates is not None and self._neuron_rates.size:
            try:
                b2 = min(b, self._neuron_rates.shape[0] - 1)
                nvals = np.asarray(self._neuron_rates[b2], dtype=np.float32)
                mesh = self._handles.neuron_mesh
                n_pts = int(getattr(mesh, "n_points", 0) or 0)
                updated = False
                if n_pts and int(nvals.size) != n_pts:
                    # Shape mismatch: do not trigger a full rebuild (causes blinking).
                    self._anim_warn(
                        f"3D update: neuron scalar mismatch (vals={int(nvals.size)} pts={n_pts}); skipping neuron update."
                    )
                else:
                    mesh["activity"] = nvals
                    updated = True
                # Ensure VTK pipeline sees the update (important for glyph mapper)
                try:
                    arr = mesh.point_data.get("activity")
                    if hasattr(arr, "Modified"):
                        arr.Modified()
                except Exception:
                    pass
                if updated:
                    try:
                        vmin = float(np.nanmin(nvals))
                        vmax = float(np.nanmax(nvals))
                        # Neuron cloud typically has no scalar bar, but the mapper range
                        # still affects color mapping consistency.
                        self._update_actor_scalar_range(self._handles.neuron_actor, vmin=vmin, vmax=vmax)
                    except Exception:
                        pass
                    needs_render = True
            except Exception:
                self._anim_warn("3D update: failed to update neuron cloud scalars; skipping frame update.")
    
        # Connectivity update (global plasticity scaling + optional edge flashing)
        # We update whichever edge layer is active (prefer neuron edges). The full
        # region bundles remain rendered but are not necessarily re-colored every frame.
        if self._active_edges_mesh is not None and self._edge_base_scalar is not None:
            try:
                scale = 1.0
                if self._weight_scale is not None and self._weight_scale.size:
                    scale = float(self._weight_scale[min(b, self._weight_scale.size - 1)])
    
                base = np.asarray(self._edge_base_scalar, dtype=np.float32)
    
                # Flash edges when endpoints fire. For region bundles, we use region activity.
                active = None
                if self._edge_src_idx is not None and self._edge_dst_idx is not None:
                    src = np.asarray(self._edge_src_idx, dtype=np.int64)
                    dst = np.asarray(self._edge_dst_idx, dtype=np.int64)
                    if self._edge_is_region and self._region_rates is not None and self._region_rates.size:
                        rv = np.asarray(self._region_rates[min(b, self._region_rates.shape[0] - 1)], dtype=np.float32)
                        fired = rv > 0.0
                        active = fired[src] | fired[dst]
                    elif (not self._edge_is_region) and self._neuron_rates is not None and self._neuron_rates.size:
                        b2 = min(b, self._neuron_rates.shape[0] - 1)
                        nvals = np.asarray(self._neuron_rates[b2], dtype=np.float32)
                        fired = nvals > 0.0
                        active = fired[src] | fired[dst]

                if active is not None:
                    sign = np.sign(base)
                    sign = np.where(sign == 0, 1.0, sign).astype(np.float32)
                    boost = float(self._edge_boost) * scale
                    val = (base * scale) + (boost * sign * active.astype(np.float32))
                else:
                    val = base * scale
    
                # IMPORTANT: the active mesh may be a *subset* (e.g., excit-only) while
                # `_edge_base_scalar` contains metrics for all edges. If we blindly assign
                # `repeat(val, 2)` we can trigger a VTK scalar-length mismatch which then
                # caused the old code to rebuild the scene every frame ("blinking").
                mesh = self._active_edges_mesh
                n_pts = int(getattr(mesh, "n_points", 0) or 0)

                sel = None
                try:
                    cd = getattr(mesh, "cell_data", None)
                    if cd is not None and hasattr(cd, "get"):
                        sel = cd.get("edge_index")
                    elif cd is not None and "edge_index" in cd:
                        sel = cd["edge_index"]
                except Exception:
                    sel = None

                val_use = val
                if sel is not None:
                    try:
                        sel = np.asarray(sel, dtype=np.int64).ravel()
                        if sel.size:
                            val_use = np.asarray(val, dtype=np.float32)[np.clip(sel, 0, max(0, val.size - 1))]
                    except Exception:
                        val_use = val

                # Prefer point-level scalars for polyline meshes (2 points per edge)
                arr = np.repeat(np.asarray(val_use, dtype=np.float32), 2)
                if n_pts and arr.size != n_pts:
                    # Some meshes may already be point-aligned (rare). Try without repeat.
                    arr2 = np.asarray(val_use, dtype=np.float32)
                    if arr2.size == n_pts:
                        arr = arr2
                    else:
                        # Do NOT rebuild the scene; just skip this frame's edge update.
                        arr = None

                if arr is not None:
                    mesh["edge_metric"] = arr
                    try:
                        parr = mesh.point_data.get("edge_metric")
                        if hasattr(parr, "Modified"):
                            parr.Modified()
                    except Exception:
                        pass
                    # Update edge scalar range for the scalar bar.
                    try:
                        vmin = float(np.nanmin(arr))
                        vmax = float(np.nanmax(arr))
                        # Edge actor can be one of several; update all that exist.
                        for act in (
                            getattr(self._handles, "edges_actor", None),
                            getattr(self._handles, "edges_exc_actor", None),
                            getattr(self._handles, "edges_inh_actor", None),
                            getattr(self._handles, "region_edges_actor", None),
                            getattr(self._handles, "region_edges_exc_actor", None),
                            getattr(self._handles, "region_edges_inh_actor", None),
                        ):
                            self._update_actor_scalar_range(act, vmin=vmin, vmax=vmax)
                    except Exception:
                        pass
                    needs_render = True
            except Exception:
                self._anim_warn("3D update: failed to update edge scalars; skipping frame update.")

        if needs_render:
            try:
                self._plotter.render()
            except Exception:
                # Rendering errors should not cause a rebuild loop. Stop playback and warn.
                self._anim_warn("3D render failed during playback; stopping animation to avoid blinking.")
                try:
                    self._stop()
                except Exception:
                    pass
    
    # ------------- Playback -------------
    
    def _toggle_play(self) -> None:
        if self._timer.isActive():
            self._timer.stop()
            self.btn_play.setText("Play ▶")
        else:
            fps = 12
            try:
                fps = int(self.spin_fps.value())
            except Exception:
                pass
            fps = max(1, min(60, fps))
            interval_ms = int(round(1000.0 / float(fps)))
            self._timer.start(max(1, interval_ms))
            self.btn_play.setText("Pause ❚❚")
    
    def _stop(self) -> None:
        self._timer.stop()
        self.btn_play.setText("Play ▶")
    
    def _tick(self) -> None:
        mx = int(self.slider_t.maximum())
        v = int(self.slider_t.value())
        if v >= mx:
            self._stop()
            return
        self.slider_t.setValue(v + 1)
    
    # ------------- Export -------------
    
    def _save_screenshot(self) -> None:
        if self._plotter is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save screenshot", "brain_network.png", "PNG (*.png)")
        if not path:
            return
        try:
            self._plotter.screenshot(path)
            self._set_status(f"Saved screenshot: {path}")
        except Exception as e:  # noqa: BLE001
            self._set_status(f"Screenshot failed: {e}")

    def _export_figure_bundle(self) -> None:
        """Export a publishable bundle next to the run artifacts.

        Exports (deterministic schema):
        - network_view.png
        - network_view.json
        - legend.json
        - view_settings.json

        Heavy JSON serialization and file IO are done in a worker.
        Screenshot capture is done on the UI thread (VTK-safe).
        """
        if self._vdata is None:
            self._set_status("Nothing to export: no network loaded.")
            return

        default_dir = str(self._run_dir) if getattr(self, "_run_dir", None) else str(Path.cwd())
        out_dir = QFileDialog.getExistingDirectory(self, "Select export folder", default_dir)
        if not out_dir:
            return
        out_path = Path(out_dir)
        try:
            out_path.mkdir(parents=True, exist_ok=True)
        except Exception as e:  # noqa: BLE001
            self._set_status(f"Export folder not writable: {e}")
            return

        # Capture screenshot quickly on UI thread.
        png_path = out_path / "network_view.png"
        try:
            self._capture_png(png_path)
        except Exception as e:  # noqa: BLE001
            self._set_status(f"Export screenshot failed: {e}")
            return

        payload = self._build_export_payload(png_path.name)

        def _worker(ctx, out_dir_s: str, data: Dict[str, Any]):
            ctx.progress(5, "Writing JSON artifacts")
            od = Path(out_dir_s)
            _write_json(od / "network_view.json", data["network_view"])
            ctx.progress(40, "Writing legend")
            _write_json(od / "legend.json", data["legend"])
            ctx.progress(70, "Writing view settings")
            _write_json(od / "view_settings.json", data["view_settings"])
            ctx.progress(100, "Done")
            return str(od)

        worker = FunctionWorker(_worker, name="export_bundle", args=(str(out_path), payload))

        def _on_progress(p: int, msg: str):
            if msg:
                self._set_status(f"Export: {msg} ({p}%)")

        worker.signals.progress.connect(_on_progress)
        worker.signals.error.connect(lambda m, tb: self._set_status(m))
        worker.signals.result.connect(lambda od: self._set_status(f"Exported figure bundle: {od}"))
        QThreadPool.globalInstance().start(worker)

    def _capture_png(self, path: Path) -> None:
        """Capture the current viewport into a PNG.

        This is a small, UI-thread operation (VTK render->image).
        """
        if self._plotter is None:
            raise RuntimeError("3D plotter unavailable")
        try:
            self._plotter.screenshot(str(path))
        except Exception as e:
            raise RuntimeError(str(e))

    def _build_export_payload(self, png_filename: str) -> Dict[str, Any]:
        """Build deterministic JSON payloads for the export bundle."""
        v = self._vdata
        assert v is not None

        run_id = ""
        if getattr(self, "_run_dir", None) is not None:
            try:
                run_id = Path(self._run_dir).name
            except Exception:
                run_id = ""

        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")

        region_names = [str(x) for x in (v.region_names or [])]
        centroids = np.asarray(v.region_centroids, dtype=float) if v.region_centroids is not None else np.zeros((len(region_names), 3))
        if centroids.ndim != 2 or centroids.shape[1] != 3:
            centroids = np.zeros((len(region_names), 3), dtype=float)

        # Scalars at current time bin.
        t_idx = int(max(0, self._settings.time_bin_index))
        node_scalar = None
        if self._region_rates is not None and self._region_rates.size:
            rr = np.asarray(self._region_rates)
            t_idx = min(t_idx, rr.shape[0] - 1)
            node_scalar = rr[t_idx, :].astype(float).tolist()
        else:
            node_scalar = [0.0 for _ in region_names]

        # Region adjacency weights
        r = len(region_names)
        w0 = np.asarray(getattr(v, "region_adj_weight_mean", None), dtype=float) if getattr(v, "region_adj_weight_mean", None) is not None else np.zeros((r, r), dtype=float)
        d0 = np.asarray(getattr(v, "region_adj_delta_mean", None), dtype=float) if getattr(v, "region_adj_delta_mean", None) is not None else np.zeros((r, r), dtype=float)
        if w0.shape != (r, r):
            w0 = np.zeros((r, r), dtype=float)
        if d0.shape != (r, r):
            d0 = np.zeros((r, r), dtype=float)
        eff = w0 + d0

        edges: List[Dict[str, Any]] = []
        for i in range(r):
            for j in range(r):
                if i == j:
                    continue
                w = float(w0[i, j])
                dw = float(d0[i, j])
                e = float(eff[i, j])
                if w == 0.0 and dw == 0.0:
                    continue
                sign = "exc" if e >= 0.0 else "inh"
                edge_type = "structural" if abs(dw) <= 0.0 else "delta"
                prov = self._prov_map.get((region_names[i], region_names[j]), {}) if hasattr(self, "_prov_map") else {}
                edges.append(
                    {
                        "src": i,
                        "dst": j,
                        "src_name": region_names[i],
                        "dst_name": region_names[j],
                        "w": w,
                        "dw": dw,
                        "effective": e,
                        "sign": sign,
                        "type": edge_type,
                        "provenance": {
                            "citation": prov.get("citation") or prov.get("citation_tag") or "Unknown",
                            "confidence": prov.get("confidence") if prov.get("confidence") is not None else "Unknown",
                            "notes": prov.get("notes") or prov.get("rationale") or "",
                        },
                    }
                )

        network_view = {
            "schema_version": "1.0",
            "generated_utc": ts,
            "package": "brain_sim",
            "run_id": run_id,
            "reference_run_dir": str(getattr(self._settings, "reference_run_dir", "") or ""),
            "png": str(png_filename),
            "nodes": [
                {
                    "id": i,
                    "name": region_names[i],
                    "pos_mm": [float(x) for x in centroids[i, :].tolist()],
                    "scalar": float(node_scalar[i]) if i < len(node_scalar) else 0.0,
                }
                for i in range(r)
            ],
            "edges": edges,
            "notes": {
                "guardrail": "Mechanistic graph (model-defined), not measured connectivity.",
                "weights": "unitless",
            },
        }

        legend = {
            "schema_version": "1.0",
            "encoding": {
                "sign": {
                    "exc": {"style": "solid", "meaning": "excitatory / positive effective weight"},
                    "inh": {"style": "dashed", "meaning": "inhibitory / negative effective weight"},
                },
                "type": {
                    "structural": {"meaning": "baseline structural weight"},
                    "delta": {"meaning": "Δ / induced weight (plasticity/treatment)"},
                },
                "node_scalar": {
                    "rate_hz": "Region binned firing rate (Hz), if available",
                },
            },
        }

        view_settings = {
            "schema_version": "1.0",
            "generated_utc": ts,
            "run_id": run_id,
            "view": asdict(self._settings),
        }

        return {"network_view": network_view, "legend": legend, "view_settings": view_settings}


    # ------------- Hover (region summary) -------------

    def _install_hover(self) -> None:
        """Install a lightweight hover overlay that follows the cursor."""
        if self._plotter is None:
            return
        # With PyVistaQt the interactor widget can differ across platforms/versions.
        # Attach the label to the interactor *and* install event filters on both the
        # plotter interactor and the Qt widget for robustness.
        try:
            viewport = self._plotter.interactor
        except Exception:
            viewport = None
        if viewport is None and getattr(self, "_vtk_widget", None) is None:
            return

        parent = viewport if viewport is not None else self._vtk_widget

        try:
            lbl = QLabel(parent)
            lbl.setObjectName("HoverInfo")
            lbl.setAttribute(Qt.WA_TransparentForMouseEvents)
            lbl.setWordWrap(True)
            lbl.setText("")
            lbl.hide()
            lbl.setStyleSheet(
                "QLabel#HoverInfo {"
                "background: rgba(17,24,39,220);"
                "color: white;"
                "border-radius: 8px;"
                "padding: 8px 10px;"
                "font-size: 11pt;"
                "}"
            )
            self._hover_label = lbl
            targets = []
            if viewport is not None:
                targets.append(viewport)
            if getattr(self, "_vtk_widget", None) is not None:
                targets.append(self._vtk_widget)
            self._hover_targets = tuple(targets)

            for t in self._hover_targets:
                try:
                    t.setMouseTracking(True)
                except Exception:
                    pass
                try:
                    t.installEventFilter(self)
                except Exception:
                    pass
        except Exception:
            self._hover_label = None

    @staticmethod
    def _pretty_region_name(raw: Any) -> str:
        """Normalize internal region/population identifiers into a short label."""
        s = str(raw)
        # Common internal formats: "vmPFC_E", "vmPFC/vmPFC_E".
        if "/" in s:
            s = s.split("/", 1)[0]
        for suf in ("_E", "_I"):
            if s.endswith(suf):
                s = s[: -len(suf)]
        return s

    def eventFilter(self, obj, event):  # noqa: N802
        if obj in getattr(self, "_hover_targets", (getattr(self._plotter, "interactor", None),)):
            et = int(event.type())
            # QEvent.MouseMove == 5, QEvent.Leave == 11
            # QEvent.MouseButtonDblClick == 4
            # QEvent.MouseButtonPress == 2
            if et == 5:
                # Hover is best-effort; selection must work even if hover label is disabled.
                if self._hover_label is not None:
                    try:
                        self._update_hover(event.pos())
                    except Exception:
                        pass
            elif et == 4:
                # Double-click selects without interfering too much with camera controls.
                try:
                    self._handle_click(event.pos())
                except Exception:
                    pass
            elif et == 2:
                # Right-click selects (convenient on Windows).
                try:
                    if hasattr(event, "button") and int(event.button()) == int(Qt.RightButton):
                        self._handle_click(event.pos())
                except Exception:
                    pass
            elif et == 11:
                try:
                    self._hover_label.hide()
                except Exception:
                    pass
        return super().eventFilter(obj, event)

    def _ensure_click_point_picker(self):
        if self._click_point_picker is not None:
            return self._click_point_picker
        if self._pv is None:
            return None
        vtk = getattr(self._pv, "_vtk", None)
        if vtk is None:
            return None
        try:
            picker = vtk.vtkPointPicker()
            picker.SetTolerance(0.018)
            self._click_point_picker = picker
            return picker
        except Exception:
            return None

    def _ensure_click_cell_picker(self):
        if self._click_cell_picker is not None:
            return self._click_cell_picker
        if self._pv is None:
            return None
        vtk = getattr(self._pv, "_vtk", None)
        if vtk is None:
            return None
        try:
            picker = vtk.vtkCellPicker()
            picker.SetTolerance(0.0025)
            self._click_cell_picker = picker
            return picker
        except Exception:
            return None

    def _handle_click(self, pos) -> None:
        """Select a node or edge under cursor and emit inspector signals.

        Selection never raises and never blocks.
        """
        if self._plotter is None or self._vdata is None:
            return
        try:
            ren = self._plotter.renderer
            viewport = self._plotter.interactor
            x = int(pos.x())
            y = int(viewport.height() - pos.y())
        except Exception:
            return

        # 1) Try node selection (points then neurons)
        pp = self._ensure_click_point_picker()
        if pp is not None:
            actor = None
            pid = -1
            try:
                pts_actor = getattr(self._handles, "points_actor", None)
            except Exception:
                pts_actor = None
            if pts_actor is not None:
                try:
                    pp.InitializePickList()
                    pp.AddPickList(pts_actor)
                    pp.SetPickFromList(1)
                    pp.Pick(x, y, 0.0, ren)
                    actor = pp.GetActor()
                    pid = int(pp.GetPointId())
                except Exception:
                    actor, pid = None, -1

            if actor is None or pid < 0:
                # fallback: allow picking neurons
                try:
                    pp.SetPickFromList(0)
                    pp.Pick(x, y, 0.0, ren)
                    actor = pp.GetActor()
                    pid = int(pp.GetPointId())
                except Exception:
                    actor, pid = None, -1

            if actor is not None and pid >= 0:
                info = self._node_info_from_pick(actor, pid)
                if info is not None:
                    self._selection = BrainNetwork3DView.SelectionState(
                        kind="node",
                        node_kind=info.get("node_kind"),
                        node_index=info.get("region_index"),
                        node_gid=info.get("neuron_gid"),
                    )
                    self.nodeSelected.emit(info)
                    return

        # 2) Try edge selection
        cp = self._ensure_click_cell_picker()
        if cp is None:
            return
        try:
            cp.Pick(x, y, 0.0, ren)
            actor = cp.GetActor()
            cid = int(cp.GetCellId())
        except Exception:
            actor, cid = None, -1

        if actor is None or cid < 0:
            self._selection = BrainNetwork3DView.SelectionState()
            self.selectionCleared.emit()
            return

        info = self._edge_info_from_pick(actor, cid)
        if info is None:
            self._selection = BrainNetwork3DView.SelectionState()
            self.selectionCleared.emit()
            return

        self._selection = BrainNetwork3DView.SelectionState(
            kind="edge",
            edge_kind=info.get("edge_kind"),
            edge_index=info.get("edge_index"),
        )
        self.edgeSelected.emit(info)

    def _node_info_from_pick(self, actor, pid: int) -> Optional[Dict[str, Any]]:
        v = self._vdata
        if v is None:
            return None
        # Region or population markers
        if actor == getattr(self._handles, "points_actor", None) and self._hover_map_points_to_region is not None:
            if 0 <= pid < len(self._hover_map_points_to_region):
                region_idx = int(self._hover_map_points_to_region[pid])
            else:
                return None
            node_kind = "population" if self._hover_pop_names is not None else "region"
            pop_name = None
            if self._hover_pop_names is not None and 0 <= pid < len(self._hover_pop_names):
                pop_name = str(self._hover_pop_names[pid])
            return self._build_node_info(region_idx=region_idx, node_kind=node_kind, pop_name=pop_name, neuron_gid=None)

        # Neuron cloud
        if actor in (getattr(self._handles, "neuron_actor", None), getattr(self._handles, "neuron_points_actor", None)):
            gid = None
            try:
                if self._disp_neuron_gids is not None and 0 <= pid < int(self._disp_neuron_gids.size):
                    gid = int(np.asarray(self._disp_neuron_gids, dtype=np.int64)[pid])
            except Exception:
                gid = None
            region_idx = None
            try:
                if self._hover_map_neurons_to_region is not None and 0 <= pid < len(self._hover_map_neurons_to_region):
                    region_idx = int(self._hover_map_neurons_to_region[pid])
            except Exception:
                region_idx = None
            if region_idx is None:
                return None
            return self._build_node_info(region_idx=region_idx, node_kind="neuron", pop_name=None, neuron_gid=gid)

        return None

    def _build_node_info(self, *, region_idx: int, node_kind: str, pop_name: Optional[str], neuron_gid: Optional[int]) -> Dict[str, Any]:
        v = self._vdata
        assert v is not None
        rname = self._pretty_region_name(v.region_names[region_idx]) if 0 <= region_idx < len(v.region_names) else "Unknown"

        # Coordinates source
        coord = None
        try:
            if node_kind == "population" and self._disp_population_centroids is not None and self._hover_pop_names is not None:
                # Find the same pid-mapped row if possible
                pass
        except Exception:
            pass
        try:
            if self._disp_region_centroids is not None and 0 <= region_idx < int(self._disp_region_centroids.shape[0]):
                coord = [float(x) for x in np.asarray(self._disp_region_centroids[region_idx], dtype=float).reshape(3).tolist()]
        except Exception:
            coord = None

        # Activity stats
        cur_hz = None
        mean_hz = None
        std_hz = None
        try:
            if self._region_rates is not None and self._region_rates.ndim == 2:
                rr = np.asarray(self._region_rates[:, region_idx], dtype=float)
                if rr.size:
                    b = int(np.clip(self._settings.time_bin_index, 0, rr.size - 1))
                    cur_hz = float(rr[b])
                    mean_hz = float(np.nanmean(rr))
                    std_hz = float(np.nanstd(rr))
        except Exception:
            pass

        n_total = None
        try:
            n_total = int(np.asarray(v.region_neuron_count, dtype=np.int64)[region_idx])
        except Exception:
            n_total = None

        out: Dict[str, Any] = {
            "node_kind": str(node_kind),
            "region_index": int(region_idx),
            "region_name": rname,
            "population_name": self._pretty_region_name(pop_name) if pop_name else None,
            "neuron_gid": int(neuron_gid) if neuron_gid is not None else None,
            "coord_mm": coord,
            "region_neurons_total": n_total,
            "activity_hz_current": cur_hz,
            "activity_hz_mean": mean_hz,
            "activity_hz_std": std_hz,
        }
        return out

    def _edge_info_from_pick(self, actor, cell_id: int) -> Optional[Dict[str, Any]]:
        """Build an edge info dict from a picked cell on an edge actor."""
        if self._vdata is None:
            return None

        # Identify which mesh layer was clicked.
        mesh = None
        edge_kind = None
        # Region layers
        if actor in (getattr(self._handles, "region_edges_exc_actor", None), getattr(self._handles, "region_edges_inh_actor", None)):
            edge_kind = "region"
            mesh = self._handles.region_edges_exc_mesh if actor == self._handles.region_edges_exc_actor else self._handles.region_edges_inh_mesh
        # Neuron layers
        if actor in (getattr(self._handles, "neuron_edges_exc_actor", None), getattr(self._handles, "neuron_edges_inh_actor", None)):
            edge_kind = "neuron"
            mesh = self._handles.neuron_edges_exc_mesh if actor == self._handles.neuron_edges_exc_actor else self._handles.neuron_edges_inh_mesh

        if mesh is None or edge_kind is None:
            return None

        # Resolve edge index
        eidx = None
        try:
            arr = getattr(mesh, "cell_data", {}).get("edge_index")
            if arr is not None and 0 <= cell_id < int(np.asarray(arr).size):
                eidx = int(np.asarray(arr, dtype=np.int64).reshape(-1)[cell_id])
        except Exception:
            eidx = None
        if eidx is None:
            return None

        if edge_kind == "region":
            return self._build_region_edge_info(edge_index=eidx)
        return self._build_neuron_edge_info(edge_index=eidx)

    def _build_region_edge_info(self, *, edge_index: int) -> Optional[Dict[str, Any]]:
        v = self._vdata
        if v is None or self._edge_src_idx is None or self._edge_dst_idx is None or self._edge_base_scalar is None:
            return None
        if not (0 <= edge_index < int(self._edge_src_idx.size)):
            return None
        si = int(np.asarray(self._edge_src_idx, dtype=np.int64)[edge_index])
        ti = int(np.asarray(self._edge_dst_idx, dtype=np.int64)[edge_index])
        w = float(np.asarray(self._edge_base_scalar, dtype=float)[edge_index])
        src = self._pretty_region_name(v.region_names[si]) if 0 <= si < len(v.region_names) else "Unknown"
        dst = self._pretty_region_name(v.region_names[ti]) if 0 <= ti < len(v.region_names) else "Unknown"

        prov = self._prov_map.get((v.region_names[si], v.region_names[ti])) or self._prov_map.get((src, dst))
        return {
            "edge_kind": "region",
            "edge_index": int(edge_index),
            "source_region": src,
            "target_region": dst,
            "weight": float(w),
            "sign": "excitatory" if w >= 0 else "inhibitory",
            "edge_type": "delta" if "delta" in str(self._settings.connectivity).lower() else "structural",
            "provenance": self._format_provenance(prov),
        }

    def _build_neuron_edge_info(self, *, edge_index: int) -> Optional[Dict[str, Any]]:
        v = self._vdata
        if v is None or self._edge_src_idx is None or self._edge_dst_idx is None or self._edge_base_scalar is None:
            return None
        if not (0 <= edge_index < int(self._edge_src_idx.size)):
            return None
        si = int(np.asarray(self._edge_src_idx, dtype=np.int64)[edge_index])
        ti = int(np.asarray(self._edge_dst_idx, dtype=np.int64)[edge_index])
        w = float(np.asarray(self._edge_base_scalar, dtype=float)[edge_index])
        gid_s = None
        gid_t = None
        try:
            if self._disp_neuron_gids is not None:
                g = np.asarray(self._disp_neuron_gids, dtype=np.int64)
                if 0 <= si < g.size:
                    gid_s = int(g[si])
                if 0 <= ti < g.size:
                    gid_t = int(g[ti])
        except Exception:
            pass
        rsi = None
        rti = None
        try:
            if self._hover_map_neurons_to_region is not None:
                rr = np.asarray(self._hover_map_neurons_to_region, dtype=np.int64)
                if 0 <= si < rr.size:
                    rsi = int(rr[si])
                if 0 <= ti < rr.size:
                    rti = int(rr[ti])
        except Exception:
            pass

        src_r = self._pretty_region_name(v.region_names[rsi]) if rsi is not None and 0 <= rsi < len(v.region_names) else None
        dst_r = self._pretty_region_name(v.region_names[rti]) if rti is not None and 0 <= rti < len(v.region_names) else None

        # Provenance is edge-level (region→region). Best-effort lookup when region indices are known.
        prov = None
        try:
            if rsi is not None and rti is not None:
                prov = self._prov_map.get((v.region_names[rsi], v.region_names[rti]))
        except Exception:
            prov = None

        return {
            "edge_kind": "neuron",
            "edge_index": int(edge_index),
            "source_neuron_gid": gid_s,
            "target_neuron_gid": gid_t,
            "source_region": src_r,
            "target_region": dst_r,
            "weight": float(w),
            "sign": "excitatory" if w >= 0 else "inhibitory",
            "edge_type": "delta" if "delta" in str(self._settings.connectivity).lower() else "structural",
            "provenance": self._format_provenance(prov),
        }

    def _format_provenance(self, prov: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if not isinstance(prov, dict):
            return {
                "group": None,
                "confidence": None,
                "citation_tags": [],
                "rationale": None,
            }
        out: Dict[str, Any] = {
            "group": prov.get("group"),
            "confidence": prov.get("confidence"),
            "citation_tags": list(prov.get("citation_tags") or []),
            "rationale": prov.get("rationale"),
        }
        # Also surface expanded citations if present.
        if "citations_expanded" in prov:
            try:
                out["citations_expanded"] = dict(prov.get("citations_expanded") or {})
            except Exception:
                pass
        return out

    def _ensure_hover_picker(self):
        if self._hover_picker is not None:
            return self._hover_picker
        if self._pv is None:
            return None
        vtk = getattr(self._pv, "_vtk", None)
        if vtk is None:
            return None
        try:
            picker = vtk.vtkPointPicker()
            picker.SetTolerance(0.015)
            self._hover_picker = picker
            return picker
        except Exception:
            return None

    def _update_hover(self, pos) -> None:
        if self._plotter is None or self._vdata is None or self._hover_label is None:
            return
        picker = self._ensure_hover_picker()
        if picker is None:
            return

        try:
            ren = self._plotter.renderer
        except Exception:
            return

        try:
            viewport = self._plotter.interactor
            x = int(pos.x())
            y = int(viewport.height() - pos.y())
        except Exception:
            return

        # Picking priority: try region/population markers first, then neuron cloud.
        # Dense neuron glyphs can occlude labels and intercept the pick otherwise.
        picked_ok = False
        try:
            pts_actor = getattr(self._handles, "points_actor", None)
        except Exception:
            pts_actor = None

        if pts_actor is not None:
            try:
                picker.InitializePickList()
                picker.AddPickList(pts_actor)
                picker.SetPickFromList(1)
                picker.Pick(x, y, 0.0, ren)
                picked_ok = True
            except Exception:
                picked_ok = False

        if not picked_ok:
            try:
                picker.SetPickFromList(0)
            except Exception:
                pass
            try:
                picker.Pick(x, y, 0.0, ren)
            except Exception:
                return

        try:
            actor = picker.GetActor()
        except Exception:
            actor = None

        try:
            pid = int(picker.GetPointId())
        except Exception:
            pid = -1

        if actor is None or pid < 0:
            self._hover_label.hide()
            return

        region_idx = None
        title = None

        if actor == self._handles.points_actor and self._hover_map_points_to_region is not None:
            if 0 <= pid < len(self._hover_map_points_to_region):
                region_idx = int(self._hover_map_points_to_region[pid])
                if self._hover_pop_names is not None and 0 <= pid < len(self._hover_pop_names):
                    title = str(self._hover_pop_names[pid])

        if region_idx is None:
            if actor in (self._handles.neuron_actor, self._handles.neuron_points_actor) and self._hover_map_neurons_to_region is not None:
                if 0 <= pid < len(self._hover_map_neurons_to_region):
                    region_idx = int(self._hover_map_neurons_to_region[pid])

        if region_idx is None or not (0 <= region_idx < len(self._vdata.region_names)):
            self._hover_label.hide()
            return

        region_name = self._pretty_region_name(self._vdata.region_names[region_idx])

        model_n = None
        try:
            model_n = int(np.asarray(self._vdata.region_neuron_count, dtype=np.int64)[region_idx])
        except Exception:
            model_n = None

        rendered_n = None
        if self._hover_map_neurons_to_region is not None:
            try:
                rendered_n = int(np.sum(np.asarray(self._hover_map_neurons_to_region) == region_idx))
            except Exception:
                rendered_n = None

        act = None
        if self._region_rates is not None and self._region_rates.size:
            try:
                b = int(self._settings.time_bin_index)
                b = min(b, int(self._region_rates.shape[0] - 1))
                act = float(self._region_rates[b, region_idx])
            except Exception:
                act = None

        degree = None
        try:
            conn = str(self._settings.connectivity or "none").lower()
            if ("structural" in conn) and (self._vdata.region_adj_weight_mean is not None):
                thresh = float(self._settings.edge_threshold)
                if "Δw" in (self.combo_connectivity.currentText() or "") or "delta" in conn:
                    mat = np.asarray(self._vdata.region_adj_delta_mean)
                else:
                    mat = np.asarray(self._vdata.region_adj_weight_mean)
                row = np.asarray(mat[region_idx], dtype=float)
                mask = np.isfinite(row) & (np.abs(row) >= thresh)
                if mask.size:
                    mask[region_idx] = False
                degree = int(np.sum(mask))
        except Exception:
            degree = None

        lines = []
        if title:
            title = self._pretty_region_name(title)

        if title and title != region_name:
            lines.append(title)
            lines.append(f"Region: {region_name}")
        else:
            lines.append(region_name)

        if model_n is not None:
            if rendered_n is not None and rendered_n != model_n:
                lines.append(f"Neurons: {rendered_n} shown ({model_n} total)")
            else:
                lines.append(f"Neurons: {model_n}")

        if act is not None and np.isfinite(act):
            lines.append(f"Activity: {act:.2f} Hz")

        if degree is not None:
            lines.append(f"Connections: {degree}")

        self._hover_label.setText("\n".join(lines))

        try:
            viewport = self._plotter.interactor
            self._hover_label.adjustSize()
            w = self._hover_label.width()
            h = self._hover_label.height()
            px = int(pos.x()) + 14
            py = int(pos.y()) + 14
            if px + w > viewport.width():
                px = max(0, viewport.width() - w - 6)
            if py + h > viewport.height():
                py = max(0, viewport.height() - h - 6)
            self._hover_label.move(px, py)
            self._hover_label.show()
            self._hover_label.raise_()
        except Exception:
            pass
