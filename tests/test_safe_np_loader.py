from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from brain_sim.io.safe_np import SafeNpzLoadError, safe_np_load


def test_safe_np_load_rejects_object_arrays(tmp_path: Path):
    p = tmp_path / "obj.npz"
    np.savez(p, bad=np.asarray([{"x": 1}], dtype=object))
    with pytest.raises(SafeNpzLoadError):
        with safe_np_load(p) as _:
            pass


def test_safe_np_load_accepts_numeric_arrays(tmp_path: Path):
    p = tmp_path / "num.npz"
    np.savez(p, a=np.arange(5, dtype=float), b=np.ones((2, 3), dtype=np.float32))
    with safe_np_load(p) as z:
        assert np.allclose(z["a"], np.arange(5, dtype=float))
        assert z["b"].shape == (2, 3)
