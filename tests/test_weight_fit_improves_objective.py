from brain_sim.science.weight_fit import FitBounds, FitConfig, fit_scales_bounded


def test_fit_improves_objective_without_violating_bounds():
    # Simple convex objective with known optimum at scale=0.8 for all edges.
    keys = [("A", "B"), ("B", "C"), ("C", "D")]

    def objective(scales):
        return sum((float(scales[k]) - 0.8) ** 2 for k in keys)

    cfg = FitConfig(n_iter=60, step_sigma=0.25, elite_frac=0.2, seed=0, bounds=FitBounds(0.5, 1.5))
    best, report = fit_scales_bounded(keys, objective, cfg=cfg)

    # should reduce loss compared to all-ones
    base_loss = objective({k: 1.0 for k in keys})
    assert report["objective"]["best_loss"] < base_loss

    for k in keys:
        assert 0.5 <= best[k] <= 1.5
