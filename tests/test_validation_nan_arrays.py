import numpy as np

from brain_sim.science.validation import validate_arrays


def test_validation_fails_on_nan_arrays():
    records = {
        "t": np.array([0.0, 1.0]),
        "amy_rate_hz": np.array([5.0, np.nan]),
    }
    metrics = {}
    checks = validate_arrays(records, metrics)
    nan = [c for c in checks if c.id == "nan_inf"]
    assert nan and nan[0].status == "fail"
