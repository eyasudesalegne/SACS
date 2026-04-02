from __future__ import annotations

import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

try:
    from importlib.metadata import version as _pkg_version
except Exception:  # pragma: no cover
    _pkg_version = None  # type: ignore

Json = Dict[str, Any]


def _try_git_hash(repo_root: Path) -> Optional[str]:
    # Avoid importing git deps; just read .git/HEAD if present.
    try:
        git_dir = repo_root / ".git"
        head = git_dir / "HEAD"
        if not head.exists():
            return None
        ref = head.read_text(encoding="utf-8").strip()
        if ref.startswith("ref:"):
            ref_path = git_dir / ref.split(":", 1)[1].strip()
            if ref_path.exists():
                return ref_path.read_text(encoding="utf-8").strip()
            return None
        # detached HEAD contains hash directly
        return ref
    except Exception:
        return None


def collect_provenance(*, repo_root: Path, config_snapshot: Json | None = None) -> Json:
    ts = datetime.now(timezone.utc).isoformat()
    out: Json = {
        "timestamp_utc": ts,
        "python": sys.version,
        "platform": platform.platform(),
        "executable": sys.executable,
    }
    if _pkg_version:
        try:
            out["brain_sim_version"] = _pkg_version("brain-sim")  # may not be installed
        except Exception:
            pass

    gh = _try_git_hash(repo_root)
    if gh:
        out["git_hash"] = gh

    if config_snapshot is not None:
        out["config_snapshot"] = config_snapshot

    return out
