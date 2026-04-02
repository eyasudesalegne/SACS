"""Compatibility wrapper for S10 validation.

Historically the GUI called :func:`write_validation_report` from this module.
S10 moved the implementation to :mod:`brain_sim.science.validation`.

This wrapper keeps imports stable.
"""

from __future__ import annotations

from pathlib import Path

from .science.validation import write_validation_report as _write


def write_validation_report(run_dir: str | Path, *, make_plots: bool = True) -> Path:
    return _write(run_dir, make_plots=make_plots)
