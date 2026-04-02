from __future__ import annotations

from pathlib import Path


def test_smoke_headless_run_writes_core_artifacts(tmp_path: Path) -> None:
    # Importing main should not pull GUI deps.
    from brain_sim.headless import main

    out = tmp_path / "runs"
    out.mkdir(parents=True, exist_ok=True)

    # Run an ultra-fast smoke run.
    main(["--smoke", "--out", str(out)])

    # One run folder should exist.
    run_dirs = [p for p in out.iterdir() if p.is_dir()]
    assert run_dirs, "Expected at least one run directory"
    run_dir = sorted(run_dirs)[-1]

    # Essential artifacts for reviewer-grade reproducibility.
    assert (run_dir / "run_manifest.json").exists()
    assert (run_dir / "validation_report.json").exists()
    assert (run_dir / "metrics_schema.json").exists()

    # Simulation records may be NPZ or derived exports.
    assert (run_dir / "records.npz").exists() or (run_dir / "records.json").exists()
