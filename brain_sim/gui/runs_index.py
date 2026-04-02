"""Run-directory indexing and Qt models for browsing runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
from typing import Any, Dict, List, Optional, Sequence

from PyQt5.QtCore import QAbstractTableModel, QModelIndex, Qt


@dataclass(frozen=True)
class RunMeta:
    path: Path
    timestamp: str = ""
    seed: Optional[int] = None
    dt: Optional[float] = None
    duration: Optional[float] = None
    neuron_scale: Optional[float] = None
    severity: Optional[float] = None
    treatment: str = ""
    config_hash: str = ""
    validation: str = ""  # pass|fail|skip| (empty if unknown)
    ai_report: bool = False

    @staticmethod
    def from_run_dir(run_dir: Path) -> "RunMeta":
        """Best-effort metadata extraction from a run directory.

        Policy:
        - Prefer run_summary.json created by the simulation wrapper.
        - Fall back to analytics.json sim_metadata if present.
        - Fall back to env.json / config.json if present.
        Missing fields remain None/empty.
        """
        run_dir = Path(run_dir)
        meta: Dict[str, Any] = {}
        for fname in ("run_summary.json", "analytics.json", "env.json", "config.json"):
            p = run_dir / fname
            if p.exists():
                try:
                    d = json.loads(p.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    continue
                # analytics.json stores sim_metadata at top-level in the new schema
                if fname == "analytics.json" and isinstance(d, dict) and "sim_metadata" in d:
                    meta.update(d.get("sim_metadata", {}) or {})
                else:
                    meta.update(d or {})
        # Normalize
        return RunMeta(
            path=run_dir,
            timestamp=str(meta.get("timestamp", meta.get("started_at", "")) or ""),
            seed=_opt_int(meta.get("seed")),
            dt=_opt_float(meta.get("dt")),
            duration=_opt_float(meta.get("duration")),
            neuron_scale=_opt_float(meta.get("neuron_scale")),
            severity=_opt_float(meta.get("severity")),
            treatment=str(meta.get("treatment_name", meta.get("treatment", "")) or ""),
            config_hash=str(meta.get("config_hash", meta.get("simulation_config_hash", "")) or ""),
            validation=str(_validation_status_from_dir(run_dir) or ""),
            ai_report=bool((Path(run_dir) / "ai_report.md").exists()),
        )


def _opt_int(v: Any) -> Optional[int]:
    try:
        if v is None or v == "":
            return None
        return int(v)
    except Exception:  # noqa: BLE001
        return None


def _opt_float(v: Any) -> Optional[float]:
    try:
        if v is None or v == "":
            return None
        return float(v)
    except Exception:  # noqa: BLE001
        return None



def _validation_status_from_dir(run_dir: Path) -> Optional[str]:
    p = Path(run_dir) / "validation_report.json"
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        s = str(d.get("overall_status", "") or "").lower().strip()
        if s in ("pass", "fail", "skip"):
            return s
    except Exception:  # noqa: BLE001
        return "fail"
    return None

class RunsTableModel(QAbstractTableModel):
    """Qt model for a table of run directories."""

    HEADERS = ["Timestamp", "Valid", "AI", "Seed", "dt", "Duration", "Neuron scale", "Severity", "Treatment", "Config hash", "Path"]

    def __init__(self, runs: Optional[Sequence[RunMeta]] = None):
        super().__init__()
        self._runs: List[RunMeta] = list(runs or [])
        self._filtered: List[int] = list(range(len(self._runs)))
        self._filter_text = ""

    def set_runs(self, runs: Sequence[RunMeta]) -> None:
        self.beginResetModel()
        self._runs = list(runs)
        self._filtered = list(range(len(self._runs)))
        self._filter_text = ""
        self.endResetModel()

    def set_filter(self, text: str) -> None:
        text = (text or "").strip().lower()
        self.beginResetModel()
        self._filter_text = text
        if not text:
            self._filtered = list(range(len(self._runs)))
        else:
            self._filtered = []
            for i, r in enumerate(self._runs):
                hay = " ".join(
                    [
                        r.timestamp,
                        str(r.seed or ""),
                        str(r.dt or ""),
                        str(r.duration or ""),
                        str(r.neuron_scale or ""),
                        str(r.severity or ""),
                        r.treatment,
                        r.config_hash,
                        r.validation,
                        ("ai" if r.ai_report else ""),
                        str(r.path),
                    ]
                ).lower()
                if text in hay:
                    self._filtered.append(i)
        self.endResetModel()

    def run_at(self, row: int) -> Optional[RunMeta]:
        if row < 0 or row >= len(self._filtered):
            return None
        return self._runs[self._filtered[row]]

    # Qt methods
    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(self._filtered)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(self.HEADERS)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.DisplayRole):  # noqa: N802
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal and 0 <= section < len(self.HEADERS):
            return self.HEADERS[section]
        return None

    def data(self, index: QModelIndex, role: int = Qt.DisplayRole):  # noqa: N802
        if not index.isValid():
            return None

        r = self._runs[self._filtered[index.row()]]

        if role in (Qt.DisplayRole, Qt.EditRole):
            col = index.column()
            if col == 0:
                return r.timestamp
            if col == 1:
                return (r.validation or "").upper() if r.validation else "—"
            if col == 2:
                return "AI ✓" if r.ai_report else "—"
            if col == 3:
                return "" if r.seed is None else str(r.seed)
            if col == 4:
                return "" if r.dt is None else f"{r.dt:.6g}"
            if col == 5:
                return "" if r.duration is None else f"{r.duration:.6g}"
            if col == 6:
                return "" if r.neuron_scale is None else f"{r.neuron_scale:.6g}"
            if col == 7:
                return "" if r.severity is None else f"{r.severity:.3g}"
            if col == 8:
                return r.treatment
            if col == 9:
                return r.config_hash
            if col == 10:
                return str(r.path)

        if role == Qt.ToolTipRole:
            if index.column() == 1 and r.validation:
                return f"Validation overall_status: {r.validation}"
            if index.column() == 2 and r.ai_report:
                return "AI report available (ai_report.md)"
            if index.column() == 10:
                return str(r.path)

        if role == Qt.TextAlignmentRole and index.column() in (1, 2):
            return int(Qt.AlignCenter)

        return None


def scan_runs(root: Path) -> List[RunMeta]:
    """Scan a runs directory and return metadata for subdirectories."""
    root = Path(root)
    if not root.exists():
        return []
    runs: List[RunMeta] = []
    for p in sorted(root.iterdir()):
        if p.is_dir():
            runs.append(RunMeta.from_run_dir(p))
    # Sort by timestamp if present, else name
    runs.sort(key=lambda r: (r.timestamp or "", r.path.name), reverse=True)
    return runs
