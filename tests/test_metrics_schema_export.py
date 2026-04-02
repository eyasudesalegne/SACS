from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def test_metrics_schema_includes_required_fields(tmp_path: Path) -> None:
    # Minimal run directory with a records.npz
    t = np.linspace(0, 1, 11)
    np.savez(tmp_path / "records.npz", t=t, anxiety_index=np.linspace(0, 1, 11), amy_rate_hz=np.ones(11) * 5)

    # Pretend the UI ran only two registry metrics.
    cfg_used = {
        "schema_version": "1.0",
        "created_utc": "2026-01-01T00:00:00+00:00",
        "metrics": ["simple_firing_rates", "intermediate_fano_factor"],
        "overrides": {},
    }
    (tmp_path / "analytics_config_used.json").write_text(json.dumps(cfg_used), encoding="utf-8")

    from brain_sim.science.metrics_schema import write_metrics_schema

    out_path = write_metrics_schema(tmp_path)
    assert out_path.exists()

    obj = json.loads(out_path.read_text(encoding="utf-8"))
    assert obj.get("schema_version")
    assert obj.get("created_utc")
    assert "registry_metrics" in obj
    assert "core_signals" in obj

    # Ensure selection tagging is present.
    reg = obj["registry_metrics"]
    sel = {m["name"]: m.get("selected") for m in reg}
    assert sel.get("simple_firing_rates") is True
    assert sel.get("intermediate_fano_factor") is True
