
from __future__ import annotations

import os
from pathlib import Path

from brain_sim.ai import analyze_run


def test_ai_local_summary_no_key(tmp_path: Path, monkeypatch):
    # Ensure key missing
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    run_dir = tmp_path / "run_local"
    run_dir.mkdir()

    # Minimal artifact so payload has something
    (run_dir / "validation_report.json").write_text('{"overall_status":"PASS","checks":[]}', encoding="utf-8")

    report_path = analyze_run(run_dir, deep_dive=False)
    assert report_path.exists()
    md = report_path.read_text(encoding="utf-8")
    assert "Local Summary Only" in md or "local summary" in md.lower()
    assert "This is hypothesis exploration, not clinical inference." in md
    assert "Functional connectivity is correlation; not causal." in md

    assert (run_dir / "ai_summary.json").exists()
    assert (run_dir / "ai_report.json").exists()
