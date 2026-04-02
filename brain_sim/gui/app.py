"""Application bootstrap for the Research GUI.

This module centralizes:
- QApplication creation
- global exception handling (crash dialog + diagnostics export)
- theme application and persistence
- session restore (best-effort)

It exists to keep :mod:`brain_sim.gui3` as a stable, lightweight entry point.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from PyQt5.QtCore import QStandardPaths, Qt
from PyQt5.QtWidgets import QApplication, QMessageBox

from .logging_view import LogDock
from .state import AppState
from .theme import ThemeManager


def _app_data_dir() -> Path:
    """Return a per-user writable directory for app state."""
    base = QStandardPaths.writableLocation(QStandardPaths.AppDataLocation) or ""
    if base:
        p = Path(base)
    else:
        p = Path.home() / ".brain_sim"
    p.mkdir(parents=True, exist_ok=True)
    return p


def default_state_path() -> Path:
    return _app_data_dir() / "session.json"


def load_state(path: Optional[Path] = None) -> AppState:
    path = Path(path or default_state_path())
    try:
        if path.exists():
            return AppState.from_json(path.read_text(encoding="utf-8"))
    except Exception:
        # If state is corrupted, start fresh.
        logging.getLogger(__name__).exception("Failed to load GUI session state; starting fresh")
    return AppState()


def save_state(state: AppState, path: Optional[Path] = None) -> None:
    path = Path(path or default_state_path())
    try:
        path.write_text(state.to_json(), encoding="utf-8")
    except Exception:
        # Never crash on state persistence.
        logging.getLogger(__name__).exception("Failed to persist GUI session state")


def install_exception_hook(app: QApplication, *, log_dock: Optional[LogDock] = None) -> None:
    """Install a top-level exception hook.

    Policy:
    - never silently swallow exceptions
    - show a friendly dialog
    - offer diagnostics export (includes last log lines, env, stacktrace)
    """

    def _excepthook(exc_type, exc, tb):  # noqa: ANN001
        details = "".join(traceback.format_exception(exc_type, exc, tb))
        if log_dock is not None:
            try:
                log_dock.append("Unhandled exception", level="ERROR")
                log_dock.append(details, level="ERROR")
            except Exception:
                pass

        box = QMessageBox()
        box.setIcon(QMessageBox.Critical)
        box.setWindowTitle("Application error")
        box.setText(
            "The application encountered an unexpected error.\n\n"
            "You can export a diagnostics report to help debug the issue."
        )
        box.setDetailedText(details)
        btn_export = box.addButton("Export diagnostics…", QMessageBox.ActionRole)
        box.addButton(QMessageBox.Close)
        box.exec_()
        if box.clickedButton() == btn_export:
            try:
                out = log_dock.export_diagnostics_dialog(parent=None, extra_text=details) if log_dock else None
                if out:
                    QMessageBox.information(None, "Diagnostics exported", f"Saved diagnostics to:\n{out}")
            except Exception:
                pass

    sys.excepthook = _excepthook


def create_qapp(argv: Optional[list[str]] = None) -> QApplication:
    argv = argv if argv is not None else sys.argv
    # Keep CI/headless environments from crashing.
    os.environ.setdefault("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", ""))
    # Remove the Windows "?" context-help button from all dialogs/windows.
    # This must be set before the QApplication is instantiated.
    try:
        QApplication.setAttribute(Qt.AA_DisableWindowContextHelpButton, True)
    except Exception:
        pass
    return QApplication.instance() or QApplication(argv)


def apply_theme(app: QApplication, state: AppState) -> None:
    ThemeManager().apply(app, theme=state.ui.theme, font_pt=state.ui.font_pt, density=state.ui.density)


def export_environment_snapshot() -> dict:
    """Best-effort environment snapshot for diagnostics."""
    import platform

    snap = {
        "python": sys.version,
        "platform": platform.platform(),
        "executable": sys.executable,
        "argv": sys.argv,
    }
    # Include a small, stable subset of key packages.
    try:
        import importlib.metadata as md

        for pkg in [
            "numpy",
            "PyQt5",
            "matplotlib",
            "pyvista",
            "vtk",
            "pyvistaqt",
            "scipy",
        ]:
            try:
                snap[f"pkg:{pkg}"] = md.version(pkg)
            except Exception:
                pass
    except Exception:
        pass
    return snap


def diagnostics_bundle_json(*, state: AppState, logs: list[str], extra: str = "") -> str:
    payload = {
        "state": asdict(state),
        "environment": export_environment_snapshot(),
        "logs_tail": logs[-2000:],
        "extra": extra,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)
