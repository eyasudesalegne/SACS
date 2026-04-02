import numpy as np


def _make_tiny_synapse_matrix():
    from brain_sim.synapse_matrix import SynapseMatrix, SynapseParams

    pre_n = 2
    post_n = 2
    # Fully connect: each pre connects to both post neurons
    pre_indptr = np.array([0, 2, 4], dtype=np.int64)
    edge_post = np.array([0, 1, 0, 1], dtype=np.int64)
    w = np.full((4,), 0.2, dtype=np.float32)
    delay_steps = np.zeros((4,), dtype=np.int32)
    params = SynapseParams(w_min=0.0, w_max=1.0)
    return SynapseMatrix(pre_n, post_n, pre_indptr, edge_post, w, delay_steps, is_inhibitory=False, params=params)


class _Pop:
    def __init__(self, key: str):
        self.key = key


class _Blk:
    def __init__(self, src_key: str, tgt_key: str, matrix):
        self.src = _Pop(src_key)
        self.tgt = _Pop(tgt_key)
        self.matrix = matrix
        self.plasticity_scale = 1.0
        self.gain = 1.0


class _Sim:
    def __init__(self, synapse_blocks, physiology_time_scale: float = 36000.0):
        self.dt = 0.01
        self.physiology_time_scale = float(physiology_time_scale)
        self.synapse_blocks = list(synapse_blocks)
        self.nodes = {}


def test_therapy_modifies_weights_over_sessions():
    """Therapy sessions should gate plasticity so targeted weights change vs control."""

    from brain_sim.treatments import TreatmentManager

    # One block interpreted as PFC->AMY
    m = _make_tiny_synapse_matrix()
    blk = _Blk("mPFC_E", "LA_E", m)
    sim = _Sim([blk])

    # Therapy schedule: 2 short sessions in physiology hours.
    therapy_cfg = {
        "enabled": True,
        "schedule": [
            {"time_h": 0.0, "duration_h": 0.05},
            {"time_h": 0.2, "duration_h": 0.05},
        ],
        "targets": {"pathways": ["PFC->AMY"], "neuromod_gate_boost": 1.0},
    }

    tm = TreatmentManager(sim, treatment_name="cbt", therapy=therapy_cfg)

    def apply_controls(active: bool):
        # Mirror Simulation._apply_therapy_controls for PFC->AMY
        blk.plasticity_scale = 1.0 if active else 0.0

    # Run a brief loop; physiology_time_scale compresses hours so sessions occur quickly.
    t = 0.0
    for _ in range(120):
        tm.step(sim.dt, t)
        active = bool(tm.last_therapy_controls.get("therapy_active", False))
        apply_controls(active)

        # eligibility from constant correlated pre/post activity
        m.update_eligibility_from_spike_counts(pre_spike_count=1, post_spike_count=1, dt=sim.dt, tau_e_s=0.2)

        # Apply three-factor update only during therapy (gate comes from therapy boost)
        gate = float(tm.last_therapy_controls.get("neuromod_gate_boost", 0.0))
        m.apply_three_factor_update(gate=gate, dt=sim.dt, lr=0.05 * blk.plasticity_scale)

        t += sim.dt

    w_with = float(np.mean(m.w))

    # Control: same setup but therapy disabled (plasticity_scale always 0)
    m2 = _make_tiny_synapse_matrix()
    blk2 = _Blk("mPFC_E", "LA_E", m2)
    sim2 = _Sim([blk2])
    tm2 = TreatmentManager(sim2, treatment_name="cbt", therapy={"enabled": False})
    t = 0.0
    for _ in range(120):
        tm2.step(sim2.dt, t)
        blk2.plasticity_scale = 0.0
        m2.update_eligibility_from_spike_counts(pre_spike_count=1, post_spike_count=1, dt=sim2.dt, tau_e_s=0.2)
        m2.apply_three_factor_update(gate=0.0, dt=sim2.dt, lr=0.05 * blk2.plasticity_scale)
        t += sim2.dt

    w_without = float(np.mean(m2.w))

    assert w_with > w_without + 1e-4