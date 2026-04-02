from __future__ import annotations

from typing import Optional

from qtpy.QtWidgets import QMessageBox, QWidget


def show_info(parent: Optional[QWidget], title: str, message: str, *, details: Optional[str] = None) -> None:
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Information)
    box.setWindowTitle(title)
    box.setText(message)
    if details:
        box.setDetailedText(details)
    box.exec_()


def show_warning(parent: Optional[QWidget], title: str, message: str, *, details: Optional[str] = None) -> None:
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Warning)
    box.setWindowTitle(title)
    box.setText(message)
    if details:
        box.setDetailedText(details)
    box.exec_()


def show_error(parent: Optional[QWidget], title: str, message: str, *, details: Optional[str] = None) -> None:
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Critical)
    box.setWindowTitle(title)
    box.setText(message)
    if details:
        box.setDetailedText(details)
    box.exec_()
