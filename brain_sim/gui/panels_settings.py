"""Settings panel.

Settings are stored in-memory and optionally persisted by the controller.
We keep this intentionally lightweight to avoid adding new deps.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget, QFileDialog

from .typography import apply_typography_recursive


@dataclass
class GuiSettings:
    runs_root: Path
    max_pairs: int = 5000
    max_neurons: int = 2000
    max_points: int = 50000
    # Default to dark for a consistent professional look on first launch.
    theme: str = "dark"  # light|dark|high_contrast
    font_pt: int = 12
    density: str = "spacious"  # compact|spacious


class SettingsPanel(QWidget):
    settings_changed = pyqtSignal(object)  # GuiSettings

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        default_runs_root: Optional[Path] = None,
        default_theme: str = "dark",
        default_font_pt: int = 12,
        default_density: str = "spacious",
    ):
        super().__init__(parent)
        self._settings = GuiSettings(
            runs_root=(default_runs_root or Path("runs")).resolve(),
            theme=str(default_theme or "dark").strip().lower(),
            font_pt=int(default_font_pt),
            density=str(default_density or "spacious").strip().lower(),
        )

        root = QVBoxLayout()
        self.setLayout(root)
        apply_typography_recursive(self)

        note = QLabel(
            "Parameters are sampled from documented priors. See the priors file in each run folder for details."
        )
        note.setWordWrap(True)
        # Do not hardcode text color here; it breaks in dark/high-contrast themes.
        note.setProperty("role", "caption")
        note.setStyleSheet("padding: 4px;")
        root.addWidget(note)

        form = QFormLayout()
        root.addLayout(form)

        # runs root
        row = QHBoxLayout()
        self.in_runs_root = QLineEdit(str(self._settings.runs_root))
        self.btn_pick = QPushButton("Choose…")
        row.addWidget(self.in_runs_root, 1)
        row.addWidget(self.btn_pick)
        w = QWidget()
        w.setLayout(row)
        form.addRow("Runs root", w)

        self.in_max_neurons = QSpinBox()
        self.in_max_neurons.setRange(10, 10_000_000)
        self.in_max_neurons.setValue(self._settings.max_neurons)
        form.addRow("Default max neurons", self.in_max_neurons)

        self.in_max_pairs = QSpinBox()
        self.in_max_pairs.setRange(10, 10_000_000)
        self.in_max_pairs.setValue(self._settings.max_pairs)
        form.addRow("Default max synapse pairs", self.in_max_pairs)

        self.in_max_points = QSpinBox()
        self.in_max_points.setRange(100, 100_000_000)
        self.in_max_points.setValue(self._settings.max_points)
        form.addRow("Default max plot points", self.in_max_points)

        # theme
        from PyQt5.QtWidgets import QComboBox

        self.combo_theme = QComboBox()
        # Display label -> stable internal key (stored in userData)
        self.combo_theme.addItem("Light", "light")
        self.combo_theme.addItem("Dark", "dark")
        self.combo_theme.addItem("High contrast", "high_contrast")
        self._set_combo_by_data(self.combo_theme, self._settings.theme, fallback="dark")
        form.addRow("Theme", self.combo_theme)

        self.in_font_pt = QSpinBox()
        self.in_font_pt.setRange(10, 16)
        self.in_font_pt.setValue(int(self._settings.font_pt))
        form.addRow("Font size", self.in_font_pt)

        self.combo_density = QComboBox()
        self.combo_density.addItem("Spacious", "spacious")
        self.combo_density.addItem("Compact", "compact")
        self._set_combo_by_data(self.combo_density, str(self._settings.density), fallback="spacious")
        form.addRow("Density", self.combo_density)


        # --- Reports settings (stored in %APPDATA%/GAD-Sim/settings.json) ---
        try:
            from ..ai.config import load_openai_config, save_openai_settings_file, get_settings_path
        except Exception:  # noqa: BLE001
            load_openai_config = None  # type: ignore[assignment]
            save_openai_settings_file = None  # type: ignore[assignment]
            get_settings_path = None  # type: ignore[assignment]

        self._ai_cfg = load_openai_config() if load_openai_config else None

        self.lbl_ai_note = QLabel(
            "Reports can use an optional language‑model API. For packaged builds, configure an API key here so you don't need environment variables."
        )
        self.lbl_ai_note.setWordWrap(True)
        self.lbl_ai_note.setProperty("role", "caption")
        note.setStyleSheet("padding: 4px;")
        root.addWidget(self.lbl_ai_note)

        from PyQt5.QtWidgets import QGroupBox, QComboBox

        gb = QGroupBox("Reports")
        gb_layout = QFormLayout()
        gb.setLayout(gb_layout)

        self.in_openai_key = QLineEdit()
        self.in_openai_key.setEchoMode(QLineEdit.Password)
        self.in_openai_key.setPlaceholderText("sk-… Stored locally. Not written to run folders.")
        if self._ai_cfg and getattr(self._ai_cfg, "api_key", None):
            self.in_openai_key.setText(str(self._ai_cfg.api_key))
        gb_layout.addRow("API key", self.in_openai_key)

        self.in_openai_model = QLineEdit()
        self.in_openai_model.setPlaceholderText("gpt-4.1-mini")
        if self._ai_cfg and getattr(self._ai_cfg, "model", None):
            self.in_openai_model.setText(str(self._ai_cfg.model))
        gb_layout.addRow("Model", self.in_openai_model)

        self.in_openai_timeout = QSpinBox()
        self.in_openai_timeout.setRange(10, 600)
        self.in_openai_timeout.setValue(int(getattr(self._ai_cfg, "timeout_s", 60) if self._ai_cfg else 60))
        gb_layout.addRow("Timeout (s)", self.in_openai_timeout)

        self.in_openai_tokens = QSpinBox()
        self.in_openai_tokens.setRange(128, 10_000)
        self.in_openai_tokens.setValue(int(getattr(self._ai_cfg, "max_output_tokens", 1200) if self._ai_cfg else 1200))
        gb_layout.addRow("Max output tokens", self.in_openai_tokens)

        btn_row = QHBoxLayout()
        self.btn_ai_save = QPushButton("Save AI settings")
        self.btn_ai_clear = QPushButton("Clear key")
        btn_row.addWidget(self.btn_ai_save)
        btn_row.addWidget(self.btn_ai_clear)
        w_btn = QWidget()
        w_btn.setLayout(btn_row)
        gb_layout.addRow("", w_btn)

        self.lbl_ai_path = QLabel("")
        try:
            p = get_settings_path() if get_settings_path else None
            if p:
                self.lbl_ai_path.setText(f"Saved to: {p}")
        except Exception:  # noqa: BLE001
            self.lbl_ai_path.setText("Saved to: (unavailable)")
        self.lbl_ai_path.setWordWrap(True)
        self.lbl_ai_path.setProperty("role", "caption")
        self.lbl_ai_path.setStyleSheet("padding: 2px;")
        gb_layout.addRow("", self.lbl_ai_path)

        root.addWidget(gb)

        def _save_ai() -> None:
            if not save_openai_settings_file:
                return
            key = self.in_openai_key.text().strip()
            model = self.in_openai_model.text().strip() or "gpt-4.1-mini"
            timeout_s = float(self.in_openai_timeout.value())
            mot = int(self.in_openai_tokens.value())
            save_openai_settings_file(
                api_key=key if key else None,
                model=model,
                timeout_s=timeout_s,
                max_output_tokens=mot,
            )
            # Apply to current process env for immediate use (optional)
            try:
                import os as _os
                if key:
                    _os.environ["OPENAI_API_KEY"] = key
                else:
                    _os.environ.pop("OPENAI_API_KEY", None)
                _os.environ["OPENAI_MODEL"] = model
                _os.environ["OPENAI_TIMEOUT_S"] = str(int(timeout_s))
                _os.environ["OPENAI_MAX_OUTPUT_TOKENS"] = str(int(mot))
            except Exception:  # noqa: BLE001
                pass

        def _clear_ai_key() -> None:
            self.in_openai_key.setText("")
            _save_ai()

        self.btn_ai_save.clicked.connect(_save_ai)
        self.btn_ai_clear.clicked.connect(_clear_ai_key)

        self.lbl_hint = QLabel(
            "These caps are applied as defaults when running expensive analytics\n"
            "Entropy, correlations, and CCG. You can override per metric in the Analytics panel."
        )
        self.lbl_hint.setWordWrap(True)
        root.addWidget(self.lbl_hint)

        root.addStretch(1)

        self.btn_pick.clicked.connect(self._choose_runs_root)
        self.in_runs_root.editingFinished.connect(self._emit)
        self.in_max_neurons.valueChanged.connect(lambda _: self._emit())
        self.in_max_pairs.valueChanged.connect(lambda _: self._emit())
        self.in_max_points.valueChanged.connect(lambda _: self._emit())
        self.combo_theme.currentTextChanged.connect(lambda _: self._emit())
        self.in_font_pt.valueChanged.connect(lambda _: self._emit())
        self.combo_density.currentTextChanged.connect(lambda _: self._emit())

    def settings(self) -> GuiSettings:
        return self._settings

    def _choose_runs_root(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select runs directory", self.in_runs_root.text().strip() or str(Path.cwd()))
        if d:
            self.in_runs_root.setText(d)
            self._emit()

    def _emit(self) -> None:
        try:
            runs = Path(self.in_runs_root.text().strip()).resolve()
        except Exception:  # noqa: BLE001
            runs = Path("runs").resolve()
        self._settings = GuiSettings(
            runs_root=runs,
            max_neurons=int(self.in_max_neurons.value()),
            max_pairs=int(self.in_max_pairs.value()),
            max_points=int(self.in_max_points.value()),
            theme=str(self.combo_theme.currentData() or "light").strip().lower(),
            font_pt=int(self.in_font_pt.value()),
            density=str(self.combo_density.currentData() or "spacious").strip().lower(),
        )
        self.settings_changed.emit(self._settings)

    @staticmethod
    def _set_combo_by_data(combo, value: str, *, fallback: str) -> None:
        """Select combo box entry by userData value."""
        v = (value or "").strip().lower()
        idx = combo.findData(v)
        if idx < 0:
            idx = combo.findData((fallback or "").strip().lower())
        if idx >= 0:
            combo.setCurrentIndex(idx)
