from __future__ import annotations

from typing import Optional

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QTextEdit,
    QToolButton,
)


class MessageWithDetails(QWidget):
    """Compact message block with an optional expandable details area.

    Use this for user-facing errors: keep the summary short and hide technical details
    behind an explicit toggle.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._details_visible = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        lay.addWidget(self.summary)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        self.btn_details = QToolButton()
        self.btn_details.setText("Show details")
        self.btn_details.setCheckable(True)
        self.btn_details.setChecked(False)
        self.btn_details.clicked.connect(self._toggle_details)
        row.addWidget(self.btn_details, 0, Qt.AlignLeft)
        row.addStretch(1)
        lay.addLayout(row)

        self.details = QTextEdit()
        self.details.setReadOnly(True)
        self.details.setLineWrapMode(QTextEdit.NoWrap)
        self.details.hide()
        lay.addWidget(self.details, 1)

        self.set_details(None)

    def set_summary(self, text: str) -> None:
        self.summary.setText(text)

    def set_details(self, text: Optional[str]) -> None:
        if text:
            self.details.setPlainText(text)
            self.btn_details.setEnabled(True)
        else:
            self.details.clear()
            self.btn_details.setEnabled(False)
            self.btn_details.setChecked(False)
            self.details.hide()
            self.btn_details.setText("Show details")

    def _toggle_details(self) -> None:
        self._details_visible = bool(self.btn_details.isChecked())
        self.details.setVisible(self._details_visible)
        self.btn_details.setText("Hide details" if self._details_visible else "Show details")
