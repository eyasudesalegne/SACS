from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

Json = Dict[str, Any]


@dataclass
class AnalysisSpec:
    name: str
    description: str = ""
    required_signals: Sequence[str] = field(default_factory=tuple)
    default_params: Json = field(default_factory=dict)


@dataclass
class AnalysisOutcome:
    """Result from one analysis computation."""

    name: str
    ok: bool
    report: Json = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None
    traceback: Optional[str] = None


@dataclass
class AnalyticsSummary:
    """Top-level return for GUI/CLI."""

    ok: bool
    run_dir: str
    analyses: List[AnalysisOutcome] = field(default_factory=list)
    provenance: Json = field(default_factory=dict)
    validation_path: Optional[str] = None
