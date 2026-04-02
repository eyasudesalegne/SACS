"""Network inspector panel for the 3D Brain Network view.

This panel is intentionally UI-only and subscribes to signals emitted by
``BrainNetwork3DView``. The 3D view itself stays widget-agnostic.

Design goals
------------
- Works on Windows (PyQt5).
- Never crashes if selection payloads are partial.
- No new dependencies.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


def _pretty_payload(payload: Optional[Dict[str, Any]]) -> str:
    """Render payload as a readable Key: Value list (no raw JSON dump)."""
    if not payload:
        return "(none)"

    def klabel(k: str) -> str:
        k = str(k).strip()
        k = k.replace("_", " ").strip()
        return " ".join([w.capitalize() if w.islower() else w for w in k.split()])

    def vfmt(v: Any) -> str:
        if v is None:
            return "(none)"
        if isinstance(v, (list, tuple)):
            if len(v) == 3 and all(isinstance(x, (int, float)) for x in v):
                return f"{v[0]:.1f}, {v[1]:.1f}, {v[2]:.1f}"
            return ", ".join(str(x) for x in v)
        if isinstance(v, float):
            return f"{v:.4g}"
        return str(v)

    # Prefer a stable, human-friendly ordering.
    preferred = [
        "node_kind",
        "population_name",
        "region_name",
        "region_index",
        "neuron_gid",
        "region_neurons_total",
        "coord_mm",
        "activity_hz_current",
        "activity_hz_mean",
        "activity_hz_std",
    ]
    keys = list(payload.keys())
    ordered: list[str] = []
    for k in preferred:
        if k in payload:
            ordered.append(k)
    for k in sorted(keys):
        if k not in ordered:
            ordered.append(k)

    lines = [f"{klabel(k)}: {vfmt(payload.get(k))}" for k in ordered]
    return "\n".join(lines)


class NetworkInspectorPanel(QWidget):
    """Dockable inspector showing node/edge metadata."""

    def __init__(self, parent=None):
        super().__init__(parent)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)

        title = QLabel("Inspector")
        title.setStyleSheet("font-weight: bold; font-size: 14px;")
        lay.addWidget(title)

        hint = QLabel("Tip: double-click or right-click items in the 3D view to inspect.")
        hint.setWordWrap(True)
        hint.setProperty("kind", "hint")
        hint.setStyleSheet("color: rgba(255,255,255,200);")
        lay.addWidget(hint)

        box_node = QGroupBox("Node")
        node_l = QVBoxLayout(box_node)
        self.txt_node = QTextEdit()
        self.txt_node.setReadOnly(True)
        self.txt_node.setMinimumHeight(170)
        node_l.addWidget(self.txt_node)
        lay.addWidget(box_node, 1)

        box_edge = QGroupBox("Edge")
        edge_l = QVBoxLayout(box_edge)
        self.txt_edge = QTextEdit()
        self.txt_edge.setReadOnly(True)
        self.txt_edge.setMinimumHeight(200)
        edge_l.addWidget(self.txt_edge)
        lay.addWidget(box_edge, 2)

        footer = QHBoxLayout()
        self.lbl_status = QLabel("No selection")
        self.lbl_status.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.lbl_status.setStyleSheet("color: rgba(255,255,255,220);")
        footer.addWidget(self.lbl_status, 1)
        lay.addLayout(footer)

        # Use palette-driven colors so Light/Dark themes remain readable.
        try:
            self.setProperty("role", "inspector")
            self.txt_node.setStyleSheet("QTextEdit { color: palette(text); background: palette(base); }")
            self.txt_edge.setStyleSheet("QTextEdit { color: palette(text); background: palette(base); }")
            hint.setStyleSheet("color: palette(mid);")
            self.lbl_status.setStyleSheet("color: palette(text);")
        except Exception:
            pass

        self.clear()

    def clear(self) -> None:
        self.txt_node.setPlainText("(none)")
        self.txt_edge.setPlainText("(none)")
        self.lbl_status.setText("No selection")

    def set_node(self, payload: Dict[str, Any]) -> None:
        self.txt_node.setPlainText(_pretty_payload(payload))
        self.lbl_status.setText("Node selected")

    def set_edge(self, payload: Dict[str, Any]) -> None:
        self.txt_edge.setPlainText(_pretty_payload(payload))
        self.lbl_status.setText("Edge selected")

    def bind_view(self, view: Any) -> None:
        """Connect to a BrainNetwork3DView-like object (signals: nodeSelected/edgeSelected/selectionCleared)."""
        try:
            view.nodeSelected.connect(self.set_node)
            view.edgeSelected.connect(self.set_edge)
            view.selectionCleared.connect(self.clear)
        except Exception:
            # Non-fatal. The panel can still be used manually.
            pass
