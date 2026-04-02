import numpy as np


def test_dose_schedule_produces_pk_curve():
    """Two scheduled doses should create a rise after each dose and decay between doses."""

    from brain_sim.dosing import DoseEvent, DoseSchedule
    from brain_sim.treatments import SSRI, PKCompartmentParams, TargetEngagementParams

    sched = DoseSchedule([
        DoseEvent(time_phys_s=0.0, dose_amount=10.0, route="oral"),
        DoseEvent(time_phys_s=3600.0, dose_amount=10.0, route="oral"),
    ])

    tx = SSRI(dose_schedule=sched, pk=PKCompartmentParams(ka=1/1800.0, ke=1/7200.0, V=10.0), engagement=TargetEngagementParams(emax=1.0, ec50=0.5))

    dt = 60.0  # physiology seconds
    times = np.arange(0.0, 3 * 3600.0 + dt, dt)
    C = []
    for t in times:
        tx.t_phys_s = float(t)
        dose = float(sched.get_dose_at_time(t))
        tx._update_pk(dt, dose)  # deterministic linear PK
        C.append(float(tx.C))

    C = np.asarray(C)
    # After first dose (t=0), concentration should rise above zero by 10 minutes.
    assert C[int(600/dt)] > 0.0
    # Between doses (before the second dose at t=3600s), concentration should have a peak and then begin to decay.
    pre2_end = int(3500 / dt)
    pre2 = C[: pre2_end + 1]
    peak = float(pre2.max())
    assert peak > float(C[int(600 / dt)])
    assert float(C[pre2_end]) < peak
    # After second dose, concentration should increase again.
    idx_pre2 = int(3500/dt)
    idx_post2 = int(4200/dt)
    assert C[idx_post2] > C[idx_pre2]
