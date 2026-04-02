from __future__ import annotations

import json
from pathlib import Path

from brain_sim.science.ablations import run_ablations


def test_ablation_report_has_expected_structure(tmp_path: Path) -> None:
    # Create a tiny base config so the ablation sweep stays very fast.
    (tmp_path / "params_resolved.json").write_text(
        json.dumps(
            {
                "dt": 0.01,
                "duration": 0.05,
                "seed": 0,
                "neuron_scale": 0.01,
                "severity": 0.5,
                "profile": "default",
                "treatment_name": "ssri",
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    out = run_ablations(tmp_path, selected=["disable_noise"], n_seeds=2, seed0=0)
    obj = json.loads(out.read_text(encoding="utf-8"))

    assert obj["schema_version"] == 1
    assert "created_utc" in obj
    assert "ablations" in obj and isinstance(obj["ablations"], list)
    assert len(obj["ablations"]) == 1
    a0 = obj["ablations"][0]
    assert a0["key"] == "disable_noise"
    assert "badges" in a0
    # Either we see an effect, or we explain why not.
    assert ("notes" in a0) or (a0["distributions"]["severity_effect"].get("mean") is not None)
