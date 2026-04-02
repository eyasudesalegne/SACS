"""Set 12 validation: PK/PD dosing + therapy-driven plasticity.

Runs in <2s.

Prints:
 - PK curve summary for an SSRI two-dose schedule
 - Target engagement values
 - Therapy session markers and resulting weight change in a toy PFC->AMY block
"""

from __future__ import annotations

import os
import sys
import numpy as np


# Allow running as `python scripts/...` from repo root.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def run_pk_demo() -> None:
    from brain_sim.dosing import DoseEvent, DoseSchedule
    from brain_sim.treatments import SSRI, PKCompartmentParams, TargetEngagementParams

    sched = DoseSchedule(
        [
            DoseEvent(time_phys_s=0.0, dose_amount=10.0, route="oral"),
            DoseEvent(time_phys_s=3600.0, dose_amount=10.0, route="oral"),
        ]
    )
    tx = SSRI(
        dose_schedule=sched,
        pk=PKCompartmentParams(ka=1 / 1800.0, ke=1 / 7200.0, V=10.0),
        engagement=TargetEngagementParams(emax=1.0, ec50=0.5),
    )

    dt = 60.0
    times = np.arange(0.0, 3 * 3600.0 + dt, dt)
    C = []
    E = []
    for t in times:
        tx.t_phys_s = float(t)
        dose = float(sched.get_dose_at_time(t))
        tx._update_pk(dt, dose)
        C.append(float(tx.C))
        ec50 = float(max(1e-9, tx.engagement.ec50))
        emax = float(max(0.0, tx.engagement.emax))
        E.append(float(emax * tx.C / (ec50 + tx.C)))

    C = np.asarray(C)
    E = np.asarray(E)
    print("[PK demo] C min/max:", float(C.min()), float(C.max()))
    print("[PK demo] engagement min/max:", float(E.min()), float(E.max()))
    print("[PK demo] C@10min:", float(C[int(600 / dt)]), "C@50min:", float(C[int(3000 / dt)]), "C@70min:", float(C[int(4200 / dt)]))


def _make_tiny_synapse_matrix():
    from brain_sim.synapse_matrix import SynapseMatrix, SynapseParams

    pre_n = 2
    post_n = 2
    pre_indptr = np.array([0, 2, 4], dtype=np.int64)
    edge_post = np.array([0, 1, 0, 1], dtype=np.int64)
    w = np.full((4,), 0.2, dtype=np.float32)
    delay_steps = np.zeros((4,), dtype=np.int32)
    params = SynapseParams(w_min=0.0, w_max=1.0)
    return SynapseMatrix(pre_n, post_n, pre_indptr, edge_post, w, delay_steps, is_inhibitory=False, params=params)


def run_therapy_demo() -> None:
    from brain_sim.treatments import TreatmentManager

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

    m = _make_tiny_synapse_matrix()
    blk = _Blk("mPFC_E", "LA_E", m)
    sim = _Sim([blk])

    therapy_cfg = {
        "enabled": True,
        "schedule": [
            {"time_h": 0.0, "duration_h": 0.05},
            {"time_h": 0.2, "duration_h": 0.05},
        ],
        "targets": {"pathways": ["PFC->AMY"], "neuromod_gate_boost": 1.0},
    }

    tm = TreatmentManager(sim, treatment_name="cbt", therapy=therapy_cfg, log_every_steps=10)

    w0 = float(np.mean(m.w))
    t = 0.0
    active_steps = 0
    for _ in range(120):
        tm.step(sim.dt, t)
        active = bool(tm.last_therapy_controls.get("therapy_active", False))
        if active:
            active_steps += 1
        blk.plasticity_scale = 1.0 if active else 0.0
        m.update_eligibility_from_spike_counts(pre_spike_count=1, post_spike_count=1, dt=sim.dt, tau_e_s=0.2)
        gate = float(tm.last_therapy_controls.get("neuromod_gate_boost", 0.0))
        m.apply_three_factor_update(gate=gate, dt=sim.dt, lr=0.05 * blk.plasticity_scale)
        t += sim.dt

    w1 = float(np.mean(m.w))
    print("[Therapy demo] active_steps:", int(active_steps), "mean_w before/after:", w0, "->", w1)
    print("[Therapy demo] trace rows:", len(tm.trace), "(downsampled)")


def main() -> None:
    run_pk_demo()
    run_therapy_demo()


if __name__ == "__main__":
    main()
