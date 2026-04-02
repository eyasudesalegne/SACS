"""Convenience launcher for the PyQt5 GUI.

The GUI lives in :mod:`brain_sim.gui3`. The README refers to running ``python gui3.py``
from the repo root; this wrapper keeps that command working.
"""

from brain_sim.gui3 import main


if __name__ == "__main__":
    main()
