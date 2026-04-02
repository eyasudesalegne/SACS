"""Run metadata store.

The simulation writes run artifacts to a run directory. This store keeps a
small user-maintained index next to the runs root so researchers can:
- star/favorite runs
- add notes
- tag runs
- archive runs (hide from default list)

The store is designed to be robust to missing runs and manual file moves.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional

from .runs_index import RunMeta, scan_runs


_STORE_FILE = "runs_store.json"


@dataclass
class RunUserMeta:
    starred: bool = False
    archived: bool = False
    notes: str = ""
    tags: List[str] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["tags"] = list(self.tags or [])
        return d

    @staticmethod
    def from_dict(d: dict) -> "RunUserMeta":
        return RunUserMeta(
            starred=bool(d.get("starred", False)),
            archived=bool(d.get("archived", False)),
            notes=str(d.get("notes", "") or ""),
            tags=list(d.get("tags") or []),
        )


@dataclass
class RunEntry:
    meta: RunMeta
    user: RunUserMeta


class RunsStore:
    """A small, file-backed store living under the runs root."""

    def __init__(self, runs_root: Path):
        self.runs_root = Path(runs_root).resolve()
        self.path = self.runs_root / _STORE_FILE
        self._user_by_path: Dict[str, RunUserMeta] = {}
        self._load()

    def _load(self) -> None:
        try:
            if self.path.exists():
                d = json.loads(self.path.read_text(encoding="utf-8"))
                items = d.get("runs") or {}
                self._user_by_path = {str(k): RunUserMeta.from_dict(v or {}) for k, v in items.items()}
        except Exception:
            self._user_by_path = {}

    def save(self) -> None:
        try:
            payload = {"version": 1, "runs": {k: v.to_dict() for k, v in self._user_by_path.items()}}
            self.path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    def entries(self, *, include_archived: bool = False) -> List[RunEntry]:
        runs = scan_runs(self.runs_root)
        out: List[RunEntry] = []
        for rm in runs:
            key = str(Path(rm.path).resolve())
            um = self._user_by_path.get(key, RunUserMeta(tags=[]))
            if (not include_archived) and um.archived:
                continue
            out.append(RunEntry(meta=rm, user=um))
        return out

    def user_meta(self, run_dir: Path) -> RunUserMeta:
        key = str(Path(run_dir).resolve())
        return self._user_by_path.get(key, RunUserMeta(tags=[]))

    def set_user_meta(
        self,
        run_dir: Path,
        *,
        starred: Optional[bool] = None,
        archived: Optional[bool] = None,
        notes: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> None:
        key = str(Path(run_dir).resolve())
        cur = self._user_by_path.get(key, RunUserMeta(tags=[]))
        if starred is not None:
            cur.starred = bool(starred)
        if archived is not None:
            cur.archived = bool(archived)
        if notes is not None:
            cur.notes = str(notes)
        if tags is not None:
            cur.tags = list(tags)
        self._user_by_path[key] = cur
        self.save()

    def delete_run_dir(self, run_dir: Path) -> None:
        """Delete the run directory from disk (with caller confirmation)."""
        run_dir = Path(run_dir).resolve()
        if run_dir.exists() and run_dir.is_dir():
            # Use rmtree to remove nested artifacts.
            import shutil

            shutil.rmtree(run_dir)
        self._user_by_path.pop(str(run_dir), None)
        self.save()
