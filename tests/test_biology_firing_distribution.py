import numpy as np


def test_biology_firing_distribution_pv_faster_than_rs():
    """Set 13 sanity: PV interneurons should fire faster than pyramidal RS under equal drive.

    This test is deliberately minimal: it exercises NeuronSubclass + Set 13 subtype presets
    without requiring a full connectome build.
    """

    from brain_sim.neuromodulator import Neuromodulator
    from brain_sim.region import NeuronSubclass

    rng = np.random.default_rng(0)
    dt = 1e-3
    dur = 0.2

    nm = Neuromodulator(dt, dur, rng=rng)
    base_common = {
        "bg_mode": "off",
        "noise_amp": 0.0,
        "noise_rate": 0.0,
        "I_bias": 12.0,
    }

    rs = NeuronSubclass("excitatory", 64, dict(base_common), nm, compartment_idx=0, rng=rng)
    rs.set_cell_subtypes(np.array(["RS"] * rs.count), overrides=None)

    pv = NeuronSubclass("inhibitory", 64, dict(base_common), nm, compartment_idx=0, rng=rng)
    pv.set_cell_subtypes(np.array(["PV"] * pv.count), overrides=None)

    n_steps = int(dur / dt)
    rs_spk = 0
    pv_spk = 0
    t = 0.0
    for _ in range(n_steps):
        nm.step_dt({}, 0.0, dt, source_activity=None)
        rs_spk += int(rs.step(dt, t).size)
        pv_spk += int(pv.step(dt, t).size)
        t += dt

    rs_hz = rs_spk / (rs.count * dur)
    pv_hz = pv_spk / (pv.count * dur)

    assert rs_hz > 0.1, f"RS should spike (Hz={rs_hz:.3f})"
    assert pv_hz > 0.1, f"PV should spike (Hz={pv_hz:.3f})"
    assert pv_hz > rs_hz, f"PV expected faster than RS (PV={pv_hz:.3f}Hz, RS={rs_hz:.3f}Hz)"
