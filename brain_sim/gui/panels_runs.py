"""Runs browser panel."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableView,
    QTextEdit,
    QCheckBox,
    QMessageBox,
    QVBoxLayout,
    QWidget,
    QFileDialog,
)
from PyQt5.QtWidgets import QHeaderView

from .runs_index import RunsTableModel, scan_runs
from .runs_store import RunsStore


class RunsPanel(QWidget):
    """Browse the runs directory and select a run to load."""

    run_selected = pyqtSignal(object)  # Path
    run_validation_requested = pyqtSignal(object)  # Path
    run_replay_requested = pyqtSignal(object)  # Path

    def __init__(self, parent: Optional[QWidget] = None, *, default_root: Optional[Path] = None):
        super().__init__(parent)
        self._root = Path(default_root or Path("runs")).resolve()

        root = QVBoxLayout()
        self.setLayout(root)

        top = QHBoxLayout()
        self.lbl_root = QLabel(f"Runs root: {self._root}")
        self.btn_pick = QPushButton("Browse…")
        top.addWidget(self.lbl_root, 1)
        top.addWidget(self.btn_pick)
        root.addLayout(top)

        filt = QHBoxLayout()
        filt.addWidget(QLabel("Search:"))
        self.in_filter = QLineEdit()
        self.in_filter.setPlaceholderText("Filter by treatment, severity, seed, date, hash…")
        self.btn_refresh = QPushButton("Rescan")
        filt.addWidget(self.in_filter, 1)
        filt.addWidget(self.btn_refresh)
        root.addLayout(filt)

        self.table = QTableView()
        self.table.setObjectName("runs_table")
        self.model = RunsTableModel([])
        self.table.setModel(self.model)
        self.table.setSortingEnabled(False)
        self.table.setSelectionBehavior(QTableView.SelectRows)
        self.table.setSelectionMode(QTableView.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        try:
            hh = self.table.horizontalHeader()
            hh.setStretchLastSection(True)
            hh.setSectionResizeMode(QHeaderView.Interactive)
            # Prevent header text clipping under high-DPI / bold header fonts.
            hh.setMinimumHeight(34)
            hh.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        except Exception:
            pass
        self.table.doubleClicked.connect(self._emit_selected)
        root.addWidget(self.table, 1)

        self.store = RunsStore(self._root)
        self._selected_run: Optional[Path] = None

        # Detail / notes
        detail = QWidget()
        dlay = QVBoxLayout()
        detail.setLayout(dlay)
        dlay.addWidget(QLabel("Selected run notes"))
        row = QHBoxLayout()
        self.chk_star = QCheckBox("Star")
        self.chk_archive = QCheckBox("Archive")
        row.addWidget(self.chk_star)
        row.addWidget(self.chk_archive)
        row.addStretch(1)
        dlay.addLayout(row)
        self.txt_notes = QTextEdit()
        self.txt_notes.setPlaceholderText("Add notes for this run…")
        self.txt_notes.setMinimumHeight(100)
        dlay.addWidget(self.txt_notes)
        btn_row = QHBoxLayout()
        self.btn_save_meta = QPushButton("Save notes")
        self.btn_delete = QPushButton("Delete run…")
        self.btn_delete.setProperty("danger", True)
        btn_row.addWidget(self.btn_save_meta)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_delete)
        dlay.addLayout(btn_row)
        root.addWidget(detail, 0)

        bottom = QHBoxLayout()
        self.btn_validate = QPushButton("Run validation checks")
        self.btn_validate.setEnabled(False)
        self.btn_replay = QPushButton("Replay run")
        self.btn_replay.setEnabled(False)
        self.btn_load = QPushButton("Load run")
        self.btn_load.setProperty("primary", True)
        bottom.addStretch(1)
        bottom.addWidget(self.btn_validate)
        bottom.addWidget(self.btn_replay)
        bottom.addWidget(self.btn_load)
        root.addLayout(bottom)

        self.btn_pick.clicked.connect(self._choose_root)
        self.btn_refresh.clicked.connect(self.refresh)
        self.in_filter.textChanged.connect(self.model.set_filter)
        self.btn_load.clicked.connect(self._emit_selected)
        self.btn_validate.clicked.connect(self._emit_validate)
        self.btn_replay.clicked.connect(self._emit_replay)
        self.table.clicked.connect(lambda _: self._on_selection_changed())
        self.btn_save_meta.clicked.connect(self._save_meta)
        self.btn_delete.clicked.connect(self._delete_selected)
        self.chk_star.toggled.connect(lambda _: self._meta_dirty())
        self.chk_archive.toggled.connect(lambda _: self._meta_dirty())

        self.refresh()

    def root_dir(self) -> Path:
        return self._root

    def refresh(self) -> None:
        # Recreate store if root changed
        self.store = RunsStore(self._root)
        entries = self.store.entries(include_archived=True)
        # Hide archived by default (still selectable if filter matches and user unarchives)
        visible = [e.meta for e in entries if not e.user.archived]
        self.model.set_runs(visible)
        self._on_selection_changed()

    def _choose_root(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select runs directory", str(self._root))
        if d:
            self._root = Path(d).resolve()
            self.lbl_root.setText(f"Runs root: {self._root}")
            self.refresh()

    def _current_run_dir(self) -> Optional[Path]:
        r = self.model.run_at(self.table.currentIndex().row())
        return Path(r.path) if r is not None else None

    def _on_selection_changed(self) -> None:
        run_dir = self._current_run_dir()
        self._selected_run = run_dir
        if not run_dir:
            self.chk_star.setChecked(False)
            self.chk_archive.setChecked(False)
            self.txt_notes.setPlainText("")
            self.btn_validate.setEnabled(False)
            self.btn_replay.setEnabled(False)
            return
        um = self.store.user_meta(run_dir)
        self.chk_star.blockSignals(True)
        self.chk_archive.blockSignals(True)
        self.chk_star.setChecked(bool(um.starred))
        self.chk_archive.setChecked(bool(um.archived))
        self.chk_star.blockSignals(False)
        self.chk_archive.blockSignals(False)
        self.txt_notes.blockSignals(True)
        self.txt_notes.setPlainText(um.notes or "")
        self.txt_notes.blockSignals(False)
        self.btn_validate.setEnabled(True)
        self.btn_replay.setEnabled(True)

    def _meta_dirty(self) -> None:
        # Placeholder for future UI (e.g., enable/disable Save button)
        pass

    def _save_meta(self) -> None:
        if not self._selected_run:
            return
        self.store.set_user_meta(
            self._selected_run,
            starred=bool(self.chk_star.isChecked()),
            archived=bool(self.chk_archive.isChecked()),
            notes=self.txt_notes.toPlainText(),
        )
        # If archived, it will disappear on refresh
        self.refresh()

    def _delete_selected(self) -> None:
        run_dir = self._selected_run
        if not run_dir:
            return
        resp = QMessageBox.question(
            self,
            "Delete run",
            f"Delete this run folder from disk?\n\n{run_dir}",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if resp != QMessageBox.Yes:
            return
        try:
            self.store.delete_run_dir(run_dir)
        except Exception as e:  # noqa: BLE001
            show_error(self, "Delete failed", "Could not delete the selected run.", details=str(e))
        self.refresh()

    def _emit_selected(self) -> None:
        idxs = self.table.selectionModel().selectedRows()
        if not idxs:
            return
        rm = self.model.run_at(idxs[0].row())
        if rm is None:
            return
        self.run_selected.emit(rm.path)

    def _emit_validate(self) -> None:
        idxs = self.table.selectionModel().selectedRows()
        if not idxs:
            return
        rm = self.model.run_at(idxs[0].row())
        if rm is None:
            return
        self.run_validation_requested.emit(rm.path)

    def _emit_replay(self) -> None:
        idxs = self.table.selectionModel().selectedRows()
        if not idxs:
            return
        rm = self.model.run_at(idxs[0].row())
        if rm is None:
            return
        self.run_replay_requested.emit(rm.path)
