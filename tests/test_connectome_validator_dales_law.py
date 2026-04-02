from brain_sim.connectome_schema import ConnectomeEdge
from brain_sim.validate_connectome import validate_typed_connectome


def test_validator_catches_dales_law_violation():
    # pre_cell_type is excitatory, but synapse_type is inhibitory => must error
    bad_edge = ConnectomeEdge(
        pre_region="LA_E",
        post_region="BLA_E",
        pre_cell_type="E",
        synapse_type="GABA_A",
        w_mean=0.5,
        w_std=0.0,
        p_conn=1.0,
        delay_ms_mean=5.0,
        delay_ms_std=1.0,
    )

    errors, warnings = validate_typed_connectome(
        [bad_edge], valid_regions={"LA_E", "BLA_E"}, emit_logs=False
    )

    assert errors, "Expected Dale's law violation to be reported as an error"
    assert any("Dale" in e or "Dale's" in e for e in errors), errors
    # warnings are allowed, but not required
    _ = warnings
