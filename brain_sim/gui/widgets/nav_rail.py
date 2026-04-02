"""Navigation rail widget.

Provides a left-side rail with icons + text and an optional collapsed mode.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from PyQt5.QtCore import Qt, QSize, pyqtSignal
from PyQt5.QtGui import QIcon, QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QStyle,
    QVBoxLayout,
    QWidget,
)

from ..design_tokens import SPACING


@dataclass(frozen=True)
class NavItem:
    label: str
    icon: QIcon


class NavRail(QWidget):
    """Collapsible navigation rail."""

    currentRowChanged = pyqtSignal(int)
    collapseToggled = pyqtSignal(bool)

    def __init__(self, parent: Optional[QWidget] = None, *, items: List[NavItem]):
        super().__init__(parent)
        self._collapsed = False

        root = QVBoxLayout(self)
        root.setContentsMargins(SPACING.sm, SPACING.sm, SPACING.sm, SPACING.sm)
        root.setSpacing(SPACING.sm)

        top = QHBoxLayout()
        self.btn_collapse = QPushButton("☰")
        self.btn_collapse.setToolTip("Collapse navigation")
        self.btn_collapse.setFixedWidth(40)
        top.addWidget(self.btn_collapse)

        # App identity (logo + short title) at the top-left.
        self._lbl_logo = None
        self._lbl_title = None
        try:
            from ..resources import load_qpixmap
            from ..ui_strings import UIStrings

            # Prefer a PNG logo (better scaling), fallback to the .ico.
            pm = load_qpixmap("gui/assets/logo.png")
            if pm.isNull():
                pm = load_qpixmap("gui/assets/app.ico")

            if not pm.isNull():
                pm = pm.scaled(18, 18, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self._lbl_logo = QLabel()
                self._lbl_logo.setPixmap(pm)
                self._lbl_logo.setFixedSize(18, 18)
                self._lbl_logo.setToolTip(UIStrings.APP_TITLE)
                top.addWidget(self._lbl_logo)

            # Use a short, logo-like acronym in the rail header to avoid truncation.
            self._lbl_title = QLabel(getattr(UIStrings, "APP_ACRONYM", UIStrings.APP_TITLE))
            self._lbl_title.setToolTip(UIStrings.APP_TITLE)
            self._lbl_title.setProperty("role", "nav_title")
            top.addWidget(self._lbl_title)
        except Exception:
            # Resources missing: keep navigation functional.
            pass

        top.addStretch(1)
        root.addLayout(top)

        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list.setUniformItemSizes(True)
        for it in items:
            item = QListWidgetItem(it.icon, it.label)
            item.setToolTip(it.label)
            self.list.addItem(item)
        self.list.setCurrentRow(0)
        root.addWidget(self.list, 1)

        self.btn_collapse.clicked.connect(self.toggle_collapsed)
        self.list.currentRowChanged.connect(self.currentRowChanged.emit)

        self._apply_collapsed(False)

    def is_collapsed(self) -> bool:
        return bool(self._collapsed)

    def set_collapsed(self, collapsed: bool) -> None:
        self._apply_collapsed(bool(collapsed))
        self.collapseToggled.emit(self._collapsed)

    def toggle_collapsed(self) -> None:
        self.set_collapsed(not self._collapsed)

    def _apply_collapsed(self, collapsed: bool) -> None:
        self._collapsed = bool(collapsed)
        if self._collapsed:
            # Keep the whole rail narrow so the QSplitter reallocates space (avoids blank gutter).
            self.setFixedWidth(72)
            self.list.setFixedWidth(56)
            px = int(self.style().pixelMetric(QStyle.PM_SmallIconSize))
            self.list.setIconSize(QSize(max(16, px), max(16, px)))
            # Hide text by setting it empty; keep tooltip.
            for i in range(self.list.count()):
                item = self.list.item(i)
                item.setText("")

            if self._lbl_title is not None:
                self._lbl_title.hide()
        else:
            self.setFixedWidth(240)
            self.list.setFixedWidth(220)
            # Restore text from tooltip
            for i in range(self.list.count()):
                item = self.list.item(i)
                if not item.text():
                    item.setText(item.toolTip())

            if self._lbl_title is not None:
                self._lbl_title.show()