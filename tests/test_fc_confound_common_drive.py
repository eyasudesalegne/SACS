import numpy as np


def test_common_drive_synthetic_is_flagged():
    """A strong global/common drive should trigger the confound flag."""

    from brain_sim.functional_connectivity import compute_functional_connectivity

    rng = np.random.default_rng(0)
    R = 6
    T = 400
    # Global drive shared across regions.
    g = rng.normal(0.0, 1.0, size=(T,))
    # Each region: strong shared component + weak independent noise.
    M = []
    for _ in range(R):
        M.append(2.5 * g + 0.3 * rng.normal(0.0, 1.0, size=(T,)))
    M = np.stack(M, axis=0)

    labels = [f"R{i}" for i in range(R)]
    out = compute_functional_connectivity(labels, M, method="correlation", bin_s=0.05, global_signal_removal=False)
    conf = out.get("confounds", {})

    assert bool(conf.get("common_drive_flag", False)) is True
    # At least one warning should be emitted.
    assert len(conf.get("warnings", []) or []) >= 1
