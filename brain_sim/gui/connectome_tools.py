from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
)

from brain_sim.connectome_data import (
    CONNECTOME_CITATIONS,
    build_connectome_provenance_for_edges,
    get_builtin_typed_connectome,
)
from brain_sim.science.targets import build_calibration_targets_from_run, save_calibration_targets
from brain_sim.science.weight_fit import FitBounds, FitConfig, fit_scales_to_targets, save_weight_fit_report
from brain_sim.science.sensitivity import SensitivityConfig, save_sensitivity_report, screen_edges_tornado

from .widgets.message_details import MessageWithDetails


class ConnectomeProvenanceDialog(QDialog):
    def __init__(self, parent=None, *, run_dir: Optional[Path] = None):
        super().__init__(parent)
        self.setWindowTitle("Connectome provenance")
        self.resize(900, 720)

        lay = QVBoxLayout()
        self.setLayout(lay)

        self.lbl_note = QLabel("Schematic model. Not biological inference.")
        self.lbl_note.setWordWrap(True)
        self.lbl_note.setProperty("kind", "hint")
        self.lbl_note.setToolTip("Connectome and provenance are schematic annotations to support transparent modeling, not biological ground truth.")
        lay.addWidget(self.lbl_note)

        self.msg = MessageWithDetails()
        lay.addWidget(self.msg, 1)

        btns = QHBoxLayout()
        lay.addLayout(btns)
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        btns.addStretch(1)
        btns.addWidget(btn_close)

        payload: Dict[str, Any]
        if run_dir is not None:
            p = Path(run_dir) / "connectome_provenance.json"
            if p.exists():
                try:
                    payload = json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    payload = build_connectome_provenance_for_edges(get_builtin_typed_connectome())
            else:
                payload = build_connectome_provenance_for_edges(get_builtin_typed_connectome())
        else:
            payload = build_connectome_provenance_for_edges(get_builtin_typed_connectome())

        # Add citation expansion header
        payload = dict(payload)
        payload["citations_library"] = dict(CONNECTOME_CITATIONS)

        if "error" in payload:
            self.msg.set_summary(payload.get("error", "Unable to load the connectome provenance report."))
            self.msg.set_details(None)
        else:
            self.msg.set_summary("Loaded connectome provenance for the selected run.")
            self.msg.set_details(json.dumps(payload, indent=2, sort_keys=True, default=str))


class PlasticityModelDialog(QDialog):
    def __init__(self, parent=None, *, run_dir: Optional[Path] = None):
        super().__init__(parent)
        self.setWindowTitle("Plasticity model")
        self.resize(900, 700)

        lay = QVBoxLayout()
        self.setLayout(lay)

        warn = QLabel(
            "Connectome and plasticity learning are schematic. Learning mode controls whether weights can change."
        )
        warn.setWordWrap(True)
        warn.setStyleSheet("font-weight: bold;")
        lay.addWidget(warn)

        self.lbl_note = QLabel("Schematic model. Not biological inference.")
        self.lbl_note.setWordWrap(True)
        self.lbl_note.setProperty("kind", "hint")
        self.lbl_note.setToolTip("Connectome and provenance are schematic annotations to support transparent modeling, not biological ground truth.")
        lay.addWidget(self.lbl_note)

        self.msg = MessageWithDetails()
        lay.addWidget(self.msg, 1)

        btns = QHBoxLayout()
        lay.addLayout(btns)
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        btns.addStretch(1)
        btns.addWidget(btn_close)

        payload: Dict[str, Any] = {}
        if run_dir is not None:
            p = Path(run_dir) / "plasticity_model.json"
            if p.exists():
                try:
                    payload = json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    payload = {"error": "Could not read the plasticity model report."}
            else:
                payload = {"error": "No plasticity model report was found for this run."}
        else:
            payload = {"error": "No run is selected. Select a run in the Runs tab, then open this view again."}

        if "error" in payload:
            self.msg.set_summary(payload.get("error", "Unable to load the connectome provenance report."))
            self.msg.set_details(None)
        else:
            self.msg.set_summary("Loaded plasticity model for the selected run.")
            self.msg.set_details(json.dumps(payload, indent=2, sort_keys=True, default=str))


@dataclass
class FitUiConfig:
    n_iter: int = 40
    min_scale: float = 0.6
    max_scale: float = 1.4


class FitWeightsDialog(QDialog):
    """Lightweight front-end that runs bounded fitting + tornado screening.

    This dialog intentionally avoids claiming biological validity.
    It fits a user-chosen objective on a schematic model.
    """

    def __init__(self, parent=None, *, run_dir: Optional[Path] = None):
        super().__init__(parent)
        self.setWindowTitle("Fit connectome weights")
        self.resize(650, 360)
        self._run_dir = Path(run_dir).resolve() if run_dir is not None else None

        lay = QVBoxLayout()
        self.setLayout(lay)

        warn = QLabel(
            "Fitting adjusts weights within bounds to match a chosen objective; "
            "it is not a biological inference."
        )
        warn.setWordWrap(True)
        warn.setStyleSheet("font-weight: bold;")
        lay.addWidget(warn)

        form = QFormLayout()
        lay.addLayout(form)

        self.spin_iter = QSpinBox()
        self.spin_iter.setRange(10, 400)
        self.spin_iter.setValue(40)
        form.addRow("Iterations", self.spin_iter)

        self.edit_min = QLineEdit("0.6")
        self.edit_max = QLineEdit("1.4")
        form.addRow("Min scale", self.edit_min)
        form.addRow("Max scale", self.edit_max)

        self.edit_obj = QTextEdit()
        self.edit_obj.setFixedHeight(110)
        self.edit_obj.setPlaceholderText(
            "Objective JSON (optional). Example:\n"
            "{\n  \"target_mean_anxiety_index\": 0.45\n}"
        )
        form.addRow("Objective", self.edit_obj)

        btns = QHBoxLayout()
        lay.addLayout(btns)
        self.btn_run = QPushButton("Run fit")
        self.btn_run.clicked.connect(self._on_run)
        btns.addWidget(self.btn_run)
        btns.addStretch(1)
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        btns.addWidget(btn_close)

        self._result: Optional[Dict[str, Any]] = None

    def _on_run(self):
        # We keep this UI fast by fitting a simple surrogate objective derived from the
        # most recent run's recorded anxiety_index, if available.
        target_mean = None
        obj_txt = (self.edit_obj.toPlainText() or "").strip()
        if obj_txt:
            try:
                obj = json.loads(obj_txt)
                target_mean = obj.get("target_mean_anxiety_index", None)
            except Exception:
                show_warning(self, "Invalid objective", "Objective must be valid JSON.")
                return

        # Load baseline from run dir if possible
        if self._run_dir is None:
            show_warning(self, "No run selected", "Select a run in the Runs tab.")
            return

        import numpy as np

        rec_path = self._run_dir / "records.npz"
        if not rec_path.exists():
            show_warning(self, "Missing artifact", "A required recording artifact is missing.", details=str(rec_path))
            return

        with np.load(rec_path, allow_pickle=False) as z:
            if "anxiety_index" not in z.files:
                show_warning(self, "Missing series", "This run does not include the required time series.", details="Missing series: anxiety_index")
                return
            idx = np.asarray(z["anxiety_index"], dtype=float)

        baseline = float(np.nanmean(idx)) if np.isfinite(idx).any() else 0.5
        if target_mean is None:
            target_mean = float(max(0.05, baseline * 0.9))

        # Build targets registry and override the proxy target if user provided one.
        targets = build_calibration_targets_from_run(self._run_dir)
        for t in targets.get("targets", []) or []:
            if str(t.get("id", "")) == "target_mean_anxiety_proxy":
                t["value"] = float(target_mean)
                t["used_in_fit"] = True

        out_targets = self._run_dir / "calibration_targets.json"
        save_calibration_targets(out_targets, targets)

        edges = get_builtin_typed_connectome()
        keys = [(e.pre_region, e.post_region) for e in edges]

        try:
            n_iter = int(self.spin_iter.value())
            min_s = float(self.edit_min.text())
            max_s = float(self.edit_max.text())
        except Exception:
            show_warning(self, "Invalid bounds", "Bounds must be numeric.")
            return

        fit_cfg = FitConfig(n_iter=n_iter, step_sigma=0.18, elite_frac=0.15, seed=0, bounds=FitBounds(min_s, max_s))
        best, report = fit_scales_to_targets(keys, targets, cfg=fit_cfg)

        # Sensitivity report
        # Sensitivity is computed on the same targets-driven objective.
        # We screen which edge scalings most influence the surrogate targets loss.
        def _obj(scales: Dict[Tuple[str, str], float]) -> float:
            # reuse the objective embedded in the report by calling the targets-driven fit again is expensive;
            # instead rely on the objective definition in weight_fit.fit_scales_to_targets.
            # Here we approximate by using the loss from the report component residual.
            # (The tornado screen still provides a cheap first-pass ranking.)
            # Build a tiny wrapper that evaluates the same objective.
            # We call internal objective by fitting with n_iter=0 (no-op) is not supported,
            # so we directly recreate the objective via the targets payload.
            # Using `_tmp` only to access its inner objective is not possible here; therefore
            # we replicate the surrogate mapping used in weight_fit.
            limbic = {"LA", "BLA", "CeA", "aBNST", "pBNST"}
            pfc = {"vmPFC", "mPFC", "dACC", "rACC", "DLPFC", "OFC"}

            def _base(region: str) -> str:
                return str(region).split("_")[0]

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

        _, srep = screen_edges_tornado(keys, _obj, base_scales=best, cfg=SensitivityConfig(delta=0.15, seed=0))

        out_fit = self._run_dir / "weight_fit_report.json"
        out_sens = self._run_dir / "sensitivity_report.json"
        save_weight_fit_report(out_fit, report)
        save_sensitivity_report(out_sens, srep)

        QMessageBox.information(
            self,
            "Fit complete",
            "Wrote run artifacts:\n"
            f"- {out_targets.name}\n"
            f"- {out_fit.name}\n"
            f"- {out_sens.name}\n\n"
            "Note: this is a surrogate fit (no re-simulation) intended for UI workflow.",
        )
