import numpy as np


def test_tonic_phasic_time_constants_behavior():
    """Tonic should evolve slowly; phasic should decay quickly."""
    from brain_sim.neuromodulator import Neuromodulator

    rng = np.random.default_rng(0)
    nm = Neuromodulator(
        dt=0.1,
        duration=10.0,
        rng=rng,
        noise_std=0.0,
        tau_tonic_s=100.0,
        tau_phasic_s=1.0,
    )

    # Step inputs: tonic driven by external_inputs; phasic driven by release via source_activity.
    ext = {"NE": np.array([1.0]), "DA": np.array([0.0]), "5-HT": np.array([0.0]), "ACh": np.array([0.0]), "GABA": np.array([0.0])}
    src = {"LC": 1.0}
    nm.release_gain["NE"] = 1.0

    # One second update
    ne_t0 = float(nm.get_tonic_state()["NE"][0])
    ne_p0 = float(nm.get_phasic_state()["NE"][0])
    nm.step_dt(ext, stress_input=0.0, dt=1.0, source_activity=src)
    ne_t1 = float(nm.get_tonic_state()["NE"][0])
    ne_p1 = float(nm.get_phasic_state()["NE"][0])

    # Tonic should change less than phasic under the same 1s window.
    assert (ne_p1 - ne_p0) > (ne_t1 - ne_t0)

    # If release goes to zero, phasic should decay substantially over a few taus.
    src = {"LC": 0.0}
    v_before = float(nm.get_phasic_state()["NE"][0])
    nm.step_dt(ext, stress_input=0.0, dt=5.0, source_activity=src)
    v_after = float(nm.get_phasic_state()["NE"][0])
    assert v_after < 0.25 * max(1e-9, v_before)


def test_saturation_report_flags_when_pinned():
    from brain_sim.neuromodulator import Neuromodulator

    rng = np.random.default_rng(1)
    nm = Neuromodulator(
        dt=0.1,
        duration=10.0,
        rng=rng,
        noise_std=0.0,
        tau_tonic_s=0.5,
        tau_phasic_s=0.5,
        saturation_eps=1e-3,
        saturation_warn_fraction=0.10,
    )

    # Drive tonic to 1 and keep it there.
    ext = {"NE": np.array([1.0]), "DA": np.array([1.0]), "5-HT": np.array([1.0]), "ACh": np.array([1.0]), "GABA": np.array([1.0])}
    for _ in range(50):
        nm.step_dt(ext, stress_input=0.0, dt=1.0, source_activity={})

    rep = nm.get_saturation_report()
    assert isinstance(rep, dict)
    assert "per_neuromod" in rep

    # Expect at least one warning for totals pinned high.
    assert any("pinned near 1" in w for w in rep.get("warnings", []))


def test_science_meta_includes_neuromod_components_for_records():
    """Regression: any neuromod record keys must exist in science_meta catalog."""
    from brain_sim.science.schema import build_science_meta

    present = {
        "cort",
        "ne",
        "ht",
        "ne_tonic",
        "ne_phasic",
        "ht_tonic",
        "ht_phasic",
        "da_tonic",
        "da_phasic",
    }
    meta = build_science_meta(present_signals=present)
    names = {s["name"] for s in meta.get("signals", [])}
    missing = sorted(list(present - names))
    assert not missing, f"Missing from science_meta catalog: {missing}"
