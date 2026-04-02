
from __future__ import annotations

import json
from pathlib import Path

from brain_sim.ai.summary import build_ai_payload


def test_ai_payload_size_cap(tmp_path: Path):
    run_dir = tmp_path / "run_test"
    run_dir.mkdir()

    # Make params_resolved enormous to force truncation.
    big = "x" * 200_000
    (run_dir / "params_resolved.json").write_text(json.dumps({"very_large_blob": big, "dt": 0.5}), encoding="utf-8")

    # Also include connectome provenance (will be summarized)
    edges = []
    for i in range(2000):
        edges.append({
            "pre": f"R{i%10}",
            "post": f"R{(i+1)%10}",
            "sign": "+" if i % 2 == 0 else "-",
            "weight": float(i % 17) / 3.0,
            "confidence": float((i % 100)) / 100.0,
            "citations": ["tagA", "tagB"],
        })
    (run_dir / "connectome_provenance.json").write_text(json.dumps({"edges": edges}), encoding="utf-8")

    payload = build_ai_payload(run_dir, deep_dive=True)
    blob = json.dumps(payload, ensure_ascii=False)

    assert len(blob.encode("utf-8")) <= 60_000, "payload must be capped at 60KB"
    assert isinstance(payload.get("_truncation_warnings"), list)
    assert payload["_truncation_warnings"], "should warn when truncation occurred"
