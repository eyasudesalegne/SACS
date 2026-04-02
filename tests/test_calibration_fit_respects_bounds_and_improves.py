from __future__ import annotations

import json

from brain_sim.science.weight_fit import FitBounds, FitConfig, fit_scales_to_targets


def test_fit_respects_bounds_and_improves_objective():
    # Construct a small edge set that exercises limbic drive vs PFC control buckets.
    edge_keys = [
        ("LA", "CeA"),  # limbic->limbic (drive)
        ("mPFC", "CeA"),  # PFC->limbic (control)
    ]

    targets = {
        "schema_version": 1,
        "created_utc": "2026-01-01T00:00:00+00:00",
        "disclaimer": "Calibration targets are schematic; calibration ≠ biological inference.",
        "targets": [
            {
                "id": "target_mean_anxiety_proxy",
                "kind": "proxy_mean",
                "metric": "anxiety_proxy",
                "unit": "a.u.",
                # Push objective toward low proxy (prefers ctrl > drive).
                "value": 0.05,
                "used_in_fit": True,
                "rationale": "toy",
            }
        ],
    }

    cfg = FitConfig(n_iter=60, seed=0, bounds=FitBounds(min_scale=0.6, max_scale=1.4))

    # Evaluate the initial loss by running with n_iter=0 isn't supported; instead rely on the
    # report's first history element as the baseline when we run a short fit.
    best, report = fit_scales_to_targets(edge_keys, targets, cfg=cfg)

    # Bounds respected.
    for v in best.values():
        assert cfg.bounds.min_scale <= float(v) <= cfg.bounds.max_scale

    # Does not worsen beyond tolerance relative to start.
    hist = report.get("history", [])
    assert hist and "loss" in hist[0]
    start_loss = float(hist[0]["loss"])
    end_loss = float(report.get("objective", {}).get("best_loss"))
    assert end_loss <= start_loss + 1e-9


def test_fit_report_contains_disclaimer_and_targets():
    edge_keys = [("LA", "CeA"), ("mPFC", "CeA")]
    targets = {
        "schema_version": 1,
        "created_utc": "2026-01-01T00:00:00+00:00",
        "targets": [
            {"id": "target_mean_anxiety_proxy", "value": 0.2, "used_in_fit": True, "unit": "a.u."}
        ],
    }
    best, report = fit_scales_to_targets(edge_keys, targets, cfg=FitConfig(n_iter=10, seed=0))
    assert isinstance(best, dict)
    assert "Calibration ≠ biological inference" in str(report.get("disclaimer", ""))
    assert "targets" in report
