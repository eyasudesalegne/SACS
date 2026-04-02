import pytest


def test_index_increases_with_stress_synthetic_observables():
    """Set 11 regression: higher stress-like observables -> higher non-clinical index.

    This test uses the diagnostics mapping directly to keep runtime low and deterministic.
    """

    from brain_sim.config import IndexConfig
    from brain_sim.diagnostics import compute_latents, compute_anxiety_index

    cfg = IndexConfig()
    cfg.enabled = True

    obs_low = {
        "amy_rate_hz": 3.0,
        "pfc_rate_hz": 8.0,
        "bnst_rate_hz": 1.5,
        "cort": 0.20,
        "ne": 0.20,
        "ht": 0.25,
    }
    obs_high = {
        "amy_rate_hz": 10.0,
        "pfc_rate_hz": 4.0,
        "bnst_rate_hz": 6.0,
        "cort": 0.55,
        "ne": 0.55,
        "ht": 0.15,
    }

    lat_low = compute_latents(obs_low, cfg=cfg)
    lat_high = compute_latents(obs_high, cfg=cfg)
    idx_low = compute_anxiety_index(lat_low, cfg=cfg)
    idx_high = compute_anxiety_index(lat_high, cfg=cfg)

    assert 0.0 <= idx_low <= 1.0
    assert 0.0 <= idx_high <= 1.0
    assert idx_high > idx_low + 0.15
