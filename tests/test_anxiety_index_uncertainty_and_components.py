import json
from pathlib import Path

import numpy as np

from brain_sim.io.safe_np import safe_np_load


def test_anxiety_index_monotonic_with_components():
    """Unit: index increases with AMY/BNST and decreases with PFC under synthetic inputs."""

    from brain_sim.science.anxiety_index import AnxietyIndexConfig, compute_index_and_components

    cfg = AnxietyIndexConfig()
    T = 50
    base = {
        "amy_rate_hz": np.full(T, 5.0),
        "bnst_rate_hz": np.full(T, 2.0),
        "pfc_rate_hz": np.full(T, 6.0),
        "cort": np.full(T, 0.2),
        "ne": np.full(T, 0.2),
        "ht": np.full(T, 0.2),
    }

    idx0, _c0, _ = compute_index_and_components(base, cfg=cfg)

    hi_amy = dict(base)
    hi_amy["amy_rate_hz"] = np.full(T, 12.0)
    idx1, _c1, _ = compute_index_and_components(hi_amy, cfg=cfg)
    assert float(np.mean(idx1)) > float(np.mean(idx0))

    hi_bnst = dict(base)
    hi_bnst["bnst_rate_hz"] = np.full(T, 8.0)
    idx2, _c2, _ = compute_index_and_components(hi_bnst, cfg=cfg)
    assert float(np.mean(idx2)) > float(np.mean(idx0))

    hi_pfc = dict(base)
    hi_pfc["pfc_rate_hz"] = np.full(T, 12.0)
    idx3, _c3, _ = compute_index_and_components(hi_pfc, cfg=cfg)
    assert float(np.mean(idx3)) < float(np.mean(idx0))


def test_seed_sweep_uncertainty_nonzero(tmp_path: Path):
    """Integration: a run writes non-zero CI width when sweep enabled."""

    from brain_sim.simulation import SimulationWithAnalytics

    sim = SimulationWithAnalytics(duration=1.0, dt=0.001, seed=123, neuron_scale=0.08)
    # Ensure uncertainty sweep is on
    sim.anxiety_uncertainty_sweep_n = 8
    sim.run(run_analytics=False)
    out = sim.save_run(tmp_path / "run")

    # Artifacts exist
    assert (out / "anxiety_index_model.json").exists()
    assert (out / "anxiety_index_uncertainty.json").exists()
    assert (out / "anxiety_index_components.npz").exists()

    z = safe_np_load(out / "anxiety_index_components.npz")
    lo = np.asarray(z.get("ci_lower", []), dtype=float)
    hi = np.asarray(z.get("ci_upper", []), dtype=float)
    assert lo.size == hi.size
    assert lo.size > 0
    assert float(np.mean(hi - lo)) > 0.0

    uj = json.loads((out / "anxiety_index_uncertainty.json").read_text(encoding="utf-8"))
    assert "ci_method" in uj


def test_ui_label_mentions_heuristic_arbitrary_units():
    """Regression: UI includes the required truthful label string."""

    src = Path(__file__).resolve().parents[1] / "brain_sim" / "gui" / "panels_analytics.py"
    txt = src.read_text(encoding="utf-8")
    assert "heuristic; arbitrary units" in txt
