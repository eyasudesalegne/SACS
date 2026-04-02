from __future__ import annotations

import json
from pathlib import Path


def test_run_manifest_has_required_fields(tmp_path: Path) -> None:
    from brain_sim.science.manifest import write_run_manifest

    run_dir = tmp_path / "run_0001"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Best-effort: point project_root at repo root so hashing finds params files.
    repo_root = Path(__file__).resolve().parents[1]

    out = write_run_manifest(
        run_dir,
        project_root=repo_root,
        seed=123,
        run_started_utc="2026-01-01T00:00:00Z",
        run_ended_utc="2026-01-01T00:00:01Z",
        runtime_s=1.0,
        params_resolved={"schema_version": 1, "seed": 123},
        priors_used={"schema_version": 1, "note": "test"},
        selected_metrics=["anxiety_index"],
    )

    assert out.exists()
    obj = json.loads(out.read_text(encoding="utf-8"))

    # Required keys
    assert obj["schema_version"] >= 1
    assert "created_utc" in obj
    assert obj["code"]["git_commit"]
    assert "environment" in obj and "python" in obj["environment"]
    assert "dependencies" in obj["environment"]
    assert obj["randomness"]["seed"] == 123
    assert "params_snapshot" in obj

    # Must include a SHA256 hash for at least one config file.
    files = obj.get("inputs", {}).get("files", [])
    assert isinstance(files, list)
    assert len(files) >= 1
    assert "sha256" in files[0] and len(files[0]["sha256"]) == 64
