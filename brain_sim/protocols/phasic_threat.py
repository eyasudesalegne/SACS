from __future__ import annotations

from typing import Any, Dict, List

def build_protocol() -> Dict[str, Any]:
    # Short intense threat pulse, delivered as an external drive to amygdala populations.
    duration_s = 4.0
    events: List[Dict[str, Any]] = [
        {"t_start_s": 1.0, "t_end_s": 1.25, "amplitude": 1.0, "label": "phasic_threat"},
    ]
    drive_events: List[Dict[str, Any]] = [
        {
            "targets": ["LA_E", "BLA_E", "CeA_E"],
            "t_start_s": 1.0,
            "t_end_s": 1.25,
            "amp": 25.0,
            "label": "threat_drive_amy",
        }
    ]
    expected = {
        "directional_signatures": [
            "AMY rate spikes rapidly during pulse (early peak).",
            "BNST may rise but should not remain elevated after pulse.",
        ],
        "checks": {
            "amy_peak_during_event": "high",
            "bnst_late_elevation": "low",
        },
    }
    return {
        "name": "phasic_threat",
        "duration_s": duration_s,
        "events": events,  # stress timeline (unitless)
        "drive_events": drive_events,  # current injection (model units)
        "expected": expected,
    }
