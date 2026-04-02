"""PyInstaller entrypoint.

Launches the GUI directly so PyInstaller can detect and bundle imports.
User-facing equivalent: `python -m brain_sim.gui3`
"""
from __future__ import annotations


def main() -> int:
    from brain_sim.gui3 import main as gui_main
    return int(gui_main())


if __name__ == "__main__":
    raise SystemExit(main())
