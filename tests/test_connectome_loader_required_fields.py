from __future__ import annotations

from pathlib import Path

import pytest

from brain_sim.connectome_loader import load_connectome_csv


def test_connectome_loader_csv_required_fields(tmp_path: Path) -> None:
    p = tmp_path / "conn.csv"
    p.write_text(
        "pre_region,post_region,pre_cell_type,synapse_type,w_mean,w_std,p_conn,delay_ms_mean,delay_ms_std\n"
        "LA_E,LA_I,E,AMPA_NMDA,0.5,0.1,1.0,2.0,0.5\n",
        encoding="utf-8",
    )
    edges = load_connectome_csv(str(p))
    assert len(edges) == 1
    assert edges[0].pre_region == "LA_E"


def test_connectome_loader_csv_missing_column_errors(tmp_path: Path) -> None:
    p = tmp_path / "bad.csv"
    # Missing pre_cell_type
    p.write_text(
        "pre_region,post_region,synapse_type,w_mean,w_std,p_conn,delay_ms_mean,delay_ms_std\n"
        "LA_E,LA_I,AMPA_NMDA,0.5,0.1,1.0,2.0,0.5\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError) as exc:
        load_connectome_csv(str(p))
    assert "Missing required columns" in str(exc.value)