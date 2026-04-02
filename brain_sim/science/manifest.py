"""Run manifest writer (reproducibility as a first-class feature).

This module writes a machine-readable ``run_manifest.json`` into each run
directory. The manifest helps reproduce results by capturing environment,
inputs, parameters, and written artifacts.

Design goals
------------
- Best-effort: should never crash a run if some fields cannot be collected.
- Deterministic: stable ordering and stable hashing.
- Minimal dependencies: stdlib only.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


MANIFEST_SCHEMA_VERSION = 1


def _utc_now_iso() -> str:
    return _dt.datetime.utcnow().replace(tzinfo=_dt.timezone.utc).isoformat()


def sha256_file(path: Path, *, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def try_git_commit(repo_root: Path) -> str:
    """Return git commit hash if available, else 'unknown'."""
    try:
        if not (repo_root / ".git").exists():
            return "unknown"
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        return out.decode("utf-8", errors="ignore").strip() or "unknown"
    except Exception:
        return "unknown"


def dependency_versions(packages: Iterable[str]) -> Dict[str, str]:
    """Best-effort package versions using importlib.metadata."""
    out: Dict[str, str] = {}
    for name in packages:
        try:
            out[name] = metadata.version(name)
        except Exception:
            out[name] = "unknown"
    return out


def list_artifacts(run_dir: Path) -> List[str]:
    """List artifacts written inside run_dir (relative paths, stable order)."""
    files: List[str] = []
    for p in sorted(run_dir.rglob("*")):
        if p.is_file():
            files.append(p.relative_to(run_dir).as_posix())
    return files


def hash_inputs(project_root: Path, rel_paths: Iterable[str]) -> List[Dict[str, Any]]:
    """Hash selected input files (best-effort)."""
    out: List[Dict[str, Any]] = []
    for rel in rel_paths:
        p = (project_root / rel).resolve()
        if not p.exists() or not p.is_file():
            continue
        try:
            out.append({"path": rel.replace("\\", "/"), "sha256": sha256_file(p), "bytes": int(p.stat().st_size)})
        except Exception:
            continue
    out.sort(key=lambda d: str(d.get("path", "")))
    return out


def write_run_manifest(
    run_dir: Path,
    *,
    project_root: Optional[Path] = None,
    seed: Optional[int] = None,
    run_started_utc: Optional[str] = None,
    run_ended_utc: Optional[str] = None,
    runtime_s: Optional[float] = None,
    params_resolved: Optional[Dict[str, Any]] = None,
    priors_used: Optional[Dict[str, Any]] = None,
    selected_metrics: Optional[List[str]] = None,
    extra_inputs: Optional[List[str]] = None,
) -> Path:
    """Write ``run_manifest.json`` in ``run_dir`` (best-effort)."""

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    proj = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]

    deps = dependency_versions([
        "numpy",
        "matplotlib",
        "PyQt5",
        "pyvista",
        "vtk",
        "requests",
    ])

    base_inputs = [
        "brain_sim/params/connectome_edges.yaml",
        "brain_sim/params/cell_types.yaml",
        "brain_sim/params/priors.yaml",
    ]
    if extra_inputs:
        base_inputs.extend(list(extra_inputs))

    payload: Dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "created_utc": _utc_now_iso(),
        "code": {"git_commit": try_git_commit(proj)},
        "environment": {
            "os": {
                "platform": platform.platform(),
                "system": platform.system(),
                "release": platform.release(),
                "machine": platform.machine(),
                "processor": platform.processor(),
            },
            "python": {"version": sys.version.split()[0], "implementation": platform.python_implementation()},
            "dependencies": deps,
        },
        "randomness": {"seed": seed},
        "run_timing": {"run_started_utc": run_started_utc, "run_ended_utc": run_ended_utc, "runtime_s": runtime_s},
        "inputs": {"files": hash_inputs(proj, base_inputs)},
        "params_snapshot": {
            "params_resolved": params_resolved or {},
            "priors_used": priors_used or {},
            "selected_metrics": selected_metrics or [],
        },
        "artifacts_written": list_artifacts(run_dir),
    }

    out_path = run_dir / "run_manifest.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return out_path
