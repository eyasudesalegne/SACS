
def test_index_decreases_with_higher_pfc_control_synthetic_observables():
    """Set 11 regression: stronger control proxy (higher PFC activity) -> lower index.

    Uses diagnostics-only synthetic observables for speed and determinism.
    """

    from brain_sim.config import IndexConfig
    from brain_sim.diagnostics import compute_latents, compute_anxiety_index

    cfg = IndexConfig()

    # Same limbic/neuromod load, but different PFC control.
    obs_weak_control = {
        "amy_rate_hz": 8.0,
        "pfc_rate_hz": 4.0,
        "bnst_rate_hz": 4.0,
        "cort": 0.45,
        "ne": 0.45,
        "ht": 0.18,
    }
    obs_strong_control = {
        "amy_rate_hz": 8.0,
        "pfc_rate_hz": 10.0,
        "bnst_rate_hz": 4.0,
        "cort": 0.45,
        "ne": 0.45,
        "ht": 0.18,
    }

    idx_weak = compute_anxiety_index(compute_latents(obs_weak_control, cfg=cfg), cfg=cfg)
    idx_strong = compute_anxiety_index(compute_latents(obs_strong_control, cfg=cfg), cfg=cfg)

    assert idx_strong < idx_weak - 0.10
