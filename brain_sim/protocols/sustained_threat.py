from __future__ import annotations

from typing import Any, Dict, List

def build_protocol() -> Dict[str, Any]:
    # Longer lower amplitude stressor + sustained BNST-targeted drive.
    duration_s = 8.0
    events: List[Dict[str, Any]] = [
        {"t_start_s": 1.0, "t_end_s": 6.0, "amplitude": 0.55, "label": "sustained_threat"},
    ]
    drive_events: List[Dict[str, Any]] = [
        # early AMY response
        {"targets": ["LA_E", "BLA_E", "CeA_E"], "t_start_s": 1.0, "t_end_s": 2.0, "amp": 15.0, "label": "threat_drive_amy_early"},
        # sustained contextual drive to BNST populations
        {"targets": ["aBNST_E", "pBNST_E"], "t_start_s": 1.0, "t_end_s": 6.0, "amp": 12.0, "label": "context_drive_bnst"},
    ]
    expected = {
        "directional_signatures": [
            "AMY responds early, but BNST remains elevated during sustained threat.",
            "BNST shows slower recovery than AMY.",
        ],
        "checks": {
            "amy_early_response": "high",
            "bnst_late_elevation": "high",
        },
    }
    return {
        "name": "sustained_threat",
        "duration_s": duration_s,
        "events": events,
        "drive_events": drive_events,
        "expected": expected,
    }
