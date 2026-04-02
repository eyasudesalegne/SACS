"""PyQt5 GUI entry point for brain_sim.

This module is intentionally lightweight and production-friendly:
- It keeps the historical entry point ``python -m brain_sim.gui3`` working.
- The actual implementation lives in :mod:`brain_sim.gui.main_window`.

The GUI is optional and should not be imported by core simulation modules.
Install GUI dependencies with::

    pip install -e ".[all]"  (or .[gui] for 2D-only)

Optional plotting support::

    pip install -e .[analytics]
"""

from __future__ import annotations

import os
import sys
from typing import Optional

try:
    from PyQt5.QtWidgets import QApplication  # type: ignore
except Exception as e:  # pragma: no cover
    raise ImportError(
        "PyQt5 is required for the GUI. Install with: pip install -e \".[all]\"  (or pip install -e \".[gui]\" for 2D-only)"
    ) from e

from .gui.main_window import MainWindow
from .gui.app import create_qapp, load_state, save_state, apply_theme, install_exception_hook


def main(argv: Optional[list[str]] = None) -> int:
    """Launch the GUI application."""
    argv = argv if argv is not None else sys.argv
    # Mark this process as a GUI session so core modules can avoid running
    # unexpected extra simulations (e.g., scientific "probe" validators).
    os.environ.setdefault("BRAIN_SIM_GUI_PROCESS", "1")
    os.environ.setdefault("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", ""))
    state = load_state()
    app = create_qapp(argv)
    apply_theme(app, state)

    def _on_state_changed(s):
        save_state(s)

    w = MainWindow(state=state, on_state_changed=_on_state_changed)
    # Default to maximized so users don't need to resize every launch.
    w.showMaximized()
    install_exception_hook(app, log_dock=getattr(w, "_log_dock", None))
    return int(app.exec_())


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())