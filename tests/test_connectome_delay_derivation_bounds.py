from __future__ import annotations

from pathlib import Path

from brain_sim.connectome_loader import (
    ConductionVelocityParams,
    DelayClip,
    VelocityClip,
    load_connectome_csv,
)


def test_connectome_delay_derivation_clipped_to_bounds(tmp_path: Path) -> None:
    # tract_length_mm but no explicit delay; should derive and clip.
    p = tmp_path / "conn.csv"
    p.write_text(
        "pre_region,post_region,pre_cell_type,synapse_type,w_mean,w_std,p_conn,tract_length_mm\n"
        "LA_E,LA_I,E,AMPA_NMDA,0.5,0.1,1.0,5000\n",  # 5m tract: huge delay
        encoding="utf-8",
    )

    params = ConductionVelocityParams(
        mean_mps=0.2,  # slow
        std_mps=0.0,
        v_clip=VelocityClip(min_mps=0.2, max_mps=0.2),
        delay_clip=DelayClip(min_ms=0.5, max_ms=50.0),
    )

    edges = load_connectome_csv(str(p), delay_params=params)
    assert len(edges) == 1
    # With these parameters, the unclipped delay is enormous -> clipped to max.
    assert edges[0].delay_ms_mean == params.delay_clip.max_ms
    assert 0.0 <= edges[0].delay_ms_std