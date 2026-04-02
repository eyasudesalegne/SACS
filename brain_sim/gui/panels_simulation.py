"""Simulation control panel.

This widget exposes the key simulation parameters and provides actions to run
single simulations or simple batch sweeps. It does not implement the core
simulation itself; instead, it emits signals and delegates to controller logic
in :mod:`brain_sim.gui.main_window`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


def _pretty_key(key: str) -> str:
    """Convert internal snake_case keys into human-friendly labels.

    Internal keys remain stable for reproducibility/config serialization; the GUI
    shows friendly labels.
    """

    overrides = {
        "default": "Default",
        "none": "None",
        "amygdala_bias": "Amygdala bias",
        "pfc_hypofunction": "mPFC hypofunction",
        "high_arousal": "High arousal",
        "phasic_threat": "Phasic threat",
        "sustained_threat": "Sustained threat",
    }
    if key in overrides:
        return overrides[key]
    return key.replace("_", " ").strip().title()


@dataclass(frozen=True)
class SimulationParams:
    duration: float
    dt: float
    seed: int
    neuron_scale: float
    physiology_time_scale: float
    record_weights_every_steps: int
    log_every_steps: int
    severity: float
    severity_profile: str
    treatment_name: str
    intensity: float
    dosage: float
    frequency: float

    # Set 8: safety toggle (default OFF)
    learning_mode: bool


    protocol_name: str

    # Run bundled demo dataset (fast). Normal runs keep this False.
    use_example: bool = False
class SimulationPanel(QWidget):
    run_clicked = pyqtSignal(object)  # SimulationParams
    batch_clicked = pyqtSignal(object)  # SimulationParams (base), with batch controls read by controller
    stop_clicked = pyqtSignal()

    analyze_now_clicked = pyqtSignal()
    plot_now_clicked = pyqtSignal()
    open_run_folder_clicked = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        # Used by the theme system to avoid applying global density overrides
        # that can cause QFormLayout row-height issues on some Windows Qt builds.
        self.setObjectName("simulation_panel")

        root = QVBoxLayout()
        self.setLayout(root)

        # Simulation parameters
        g_sim = QGroupBox("Simulation")
        f = QFormLayout()
        g_sim.setLayout(f)

        self.in_duration = QDoubleSpinBox()
        self.in_duration.setRange(0.1, 1e6)
        self.in_duration.setDecimals(3)
        self.in_duration.setValue(60.0)

        self.in_dt = QDoubleSpinBox()
        self.in_dt.setRange(1e-5, 1.0)
        self.in_dt.setDecimals(6)
        self.in_dt.setValue(0.001)

        self.in_seed = QSpinBox()
        self.in_seed.setRange(0, 2_000_000_000)
        self.in_seed.setValue(0)

        self.in_neuron_scale = QDoubleSpinBox()
        self.in_neuron_scale.setRange(0.01, 10.0)
        self.in_neuron_scale.setDecimals(3)
        self.in_neuron_scale.setValue(1.0)

        self.in_phys_scale = QDoubleSpinBox()
        self.in_phys_scale.setRange(0.1, 10.0)
        self.in_phys_scale.setDecimals(3)
        self.in_phys_scale.setValue(1.0)

        self.in_record_w = QSpinBox()
        self.in_record_w.setRange(0, 1_000_000)
        self.in_record_w.setValue(100)

        self.in_log_every = QSpinBox()
        self.in_log_every.setRange(1, 1_000_000)
        self.in_log_every.setValue(100)

        self.chk_learning = QCheckBox("Learning experiments mode")
        self.chk_learning.setChecked(False)
        self.chk_learning.setToolTip(
            "Enables synaptic plasticity updates (experimental).\n"
            "Default OFF to prevent unvalidated weight drift."
        )

        f.addRow("Duration (s)", self.in_duration)
        f.addRow("dt (s)", self.in_dt)
        f.addRow("Seed", self.in_seed)
        f.addRow("Neuron scale", self.in_neuron_scale)
        f.addRow("Physiology time scale", self.in_phys_scale)
        f.addRow("Record weights every (steps)", self.in_record_w)
        f.addRow("Log every (steps)", self.in_log_every)
        f.addRow("", self.chk_learning)

        root.addWidget(g_sim)

        # Severity
        g_sev = QGroupBox("Severity")
        f2 = QFormLayout()
        g_sev.setLayout(f2)

        self.combo_profile = QComboBox()
        # Keep stable internal keys, but show friendly labels.
        for key in ["default", "amygdala_bias", "pfc_hypofunction", "high_arousal"]:
            self.combo_profile.addItem(_pretty_key(key), key)
        self.combo_profile.setToolTip(
            "Severity profile selects which circuit parameters are perturbed.\n"
            "Keys are stable for reproducible configs."
        )

        self.in_severity = QDoubleSpinBox()
        self.in_severity.setRange(0.0, 1.0)
        self.in_severity.setDecimals(3)
        self.in_severity.setValue(0.5)

        f2.addRow("Profile", self.combo_profile)
        f2.addRow("Severity (0–1)", self.in_severity)
        root.addWidget(g_sev)

        # Treatment
        g_tr = QGroupBox("Treatment proxy knobs")
        f3 = QFormLayout()
        g_tr.setLayout(f3)

        self.combo_treatment = QComboBox()
        self.combo_treatment.addItems(["None", "SSRI", "SNRI", "Benzodiazepine", "CBT", "Exposure", "rTMS", "Mindfulness", "SleepTherapy"])

        self.in_intensity = QDoubleSpinBox()
        self.in_intensity.setRange(0.0, 1.0)
        self.in_intensity.setDecimals(3)
        self.in_intensity.setValue(0.5)

        self.in_dosage = QDoubleSpinBox()
        self.in_dosage.setRange(0.0, 1000.0)
        self.in_dosage.setDecimals(3)
        self.in_dosage.setValue(1.0)

        self.in_frequency = QDoubleSpinBox()
        self.in_frequency.setRange(0.0, 1000.0)
        self.in_frequency.setDecimals(3)
        self.in_frequency.setValue(1.0)

        tip = "PK/PD are schematic. These controls are unitless proxy knobs for hypothesis exploration."
        self.in_intensity.setToolTip(tip)
        self.in_dosage.setToolTip(tip)
        self.in_frequency.setToolTip(tip)

        f3.addRow("Type", self.combo_treatment)
        f3.addRow("Intensity proxy (unitless)", self.in_intensity)
        f3.addRow("Dose proxy (unitless)", self.in_dosage)
        f3.addRow("Frequency proxy (unitless)", self.in_frequency)

        # S6: Protocols (validation scenarios with expected directional outcomes)
        self.combo_protocol = QComboBox()
        for key in ["none", "phasic_threat", "sustained_threat"]:
            self.combo_protocol.addItem(_pretty_key(key), key)
        self.combo_protocol.setToolTip(
            "Protocols are validation scenarios with expected directional outcomes.\n"
            "Keys are stable for reproducible configs."
        )
        f3.addRow("Protocol", self.combo_protocol)


        root.addWidget(g_tr)

        # Actions
        actions = QHBoxLayout()
        self.btn_run = QPushButton("Run simulation")
        self.btn_run.setObjectName("btn_run_sim")
        # Primary action styling is controlled via app-wide QSS.
        self.btn_run.setProperty("primary", True)

        self.btn_example = QPushButton("Run Example (fast)")

        self.btn_batch = QPushButton("Batch sweep…")
        self.btn_stop = QPushButton("Cancel")
        self.btn_stop.setProperty("danger", True)
        self.btn_stop.setEnabled(False)
        actions.addWidget(self.btn_run)
        actions.addWidget(self.btn_example)
        actions.addWidget(self.btn_batch)
        actions.addWidget(self.btn_stop)
        root.addLayout(actions)

        # After-run quick actions
        quick = QHBoxLayout()
        self.btn_open = QPushButton("Open folder")
        self.btn_analyze = QPushButton("Run analytics")
        self.btn_analyze.setObjectName("btn_run_analytics")
        self.btn_analyze.setProperty("primary", True)
        self.btn_plot = QPushButton("Open plots")
        for b in (self.btn_open, self.btn_analyze, self.btn_plot):
            b.setEnabled(False)
        quick.addWidget(self.btn_open)
        quick.addWidget(self.btn_analyze)
        quick.addWidget(self.btn_plot)
        root.addLayout(quick)

        self.chk_auto_analyze = QCheckBox("Auto-run analytics after simulation")
        self.chk_auto_analyze.setChecked(True)
        root.addWidget(self.chk_auto_analyze)

        root.addStretch(1)

        # Wiring
        self.btn_run.clicked.connect(self._emit_run)
        self.btn_example.clicked.connect(self._emit_example)
        self.btn_batch.clicked.connect(self._emit_batch)
        self.btn_stop.clicked.connect(self.stop_clicked.emit)

        self.btn_open.clicked.connect(self.open_run_folder_clicked.emit)
        self.btn_analyze.clicked.connect(self.analyze_now_clicked.emit)
        self.btn_plot.clicked.connect(self.plot_now_clicked.emit)

    def set_run_artifacts_available(self, available: bool) -> None:
        for b in (self.btn_open, self.btn_analyze, self.btn_plot):
            b.setEnabled(bool(available))

    def set_running(self, running: bool) -> None:
        self.btn_run.setEnabled(not running)
        self.btn_example.setEnabled(not running)
        self.btn_batch.setEnabled(not running)
        self.btn_stop.setEnabled(running)

    def params(self) -> SimulationParams:
        sev_key = self.combo_profile.currentData()
        if sev_key is None:
            sev_key = str(self.combo_profile.currentText())
        prot_key = self.combo_protocol.currentData()
        if prot_key is None:
            prot_key = str(self.combo_protocol.currentText())
        return SimulationParams(
            duration=float(self.in_duration.value()),
            dt=float(self.in_dt.value()),
            seed=int(self.in_seed.value()),
            neuron_scale=float(self.in_neuron_scale.value()),
            physiology_time_scale=float(self.in_phys_scale.value()),
            record_weights_every_steps=int(self.in_record_w.value()),
            log_every_steps=int(self.in_log_every.value()),
            severity=float(self.in_severity.value()),
            severity_profile=str(sev_key),
            treatment_name=str(self.combo_treatment.currentText()),
            intensity=float(self.in_intensity.value()),
            dosage=float(self.in_dosage.value()),
            frequency=float(self.in_frequency.value()),
            learning_mode=bool(self.chk_learning.isChecked()),
            protocol_name=str(prot_key),
        )

    def auto_analyze(self) -> bool:
        return bool(self.chk_auto_analyze.isChecked())

    def _emit_run(self) -> None:
        self.run_clicked.emit(self.params())

    def _emit_example(self) -> None:
        # Fast deterministic defaults.
        self.in_duration.setValue(5.0)
        self.in_dt.setValue(0.001)
        self.in_neuron_scale.setValue(0.08)
        self.in_seed.setValue(0)
        p = self.params()
        self.run_clicked.emit(
            SimulationParams(
                **{**p.__dict__, "use_example": True},  # type: ignore[arg-type]
            )
        )

    def _emit_batch(self) -> None:
        self.batch_clicked.emit(self.params())
