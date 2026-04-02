from pathlib import Path

import numpy as np

from brain_sim.science.validation import validate_run_dir


def test_missing_artifacts_fails_loudly(tmp_path: Path):
    # Create a degraded run: only records.npz exists.
    import numpy as np

    (tmp_path / "records.npz").write_bytes(b"")

    report = validate_run_dir(tmp_path, make_plots=False)
    by_id = {c["id"]: c for c in report.get("checks", [])}
    assert by_id["artifacts_present"]["status"] == "fail"
    assert report["overall_status"] == "fail"
