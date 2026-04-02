from brain_sim.config import load_config
from brain_sim.simulation import SimulationWithAnalytics


def test_sim_builder_respects_dales_law_for_synapse_blocks():
    cfg = load_config("default")

    # Keep the test fast: tiny run horizon; no need to step, only build.
    sim = SimulationWithAnalytics(
        dt=cfg.dt,
        duration=0.05,
        seed=0,
        neuron_scale=0.02,
        plasticity_enabled=False,
        log_every_steps=10**9,
        record_weights_every_steps=10**9,
        homeo_every_steps=10**9,
        connectome_mode=getattr(cfg, "connectome_mode", "builtin_typed"),
        connectome_path=getattr(cfg, "connectome_path", None),
    )

    assert sim.synapse_blocks, "Expected at least one synapse block to be built"

    for blk in sim.synapse_blocks:
        pre_kind = blk.src.pop_kind
        if pre_kind == "E":
            assert blk.matrix.is_inhibitory is False, f"E presynaptic block incorrectly inhibitory: {blk.src.key} -> {blk.tgt.key}"
        elif pre_kind == "I":
            assert blk.matrix.is_inhibitory is True, f"I presynaptic block incorrectly excitatory: {blk.src.key} -> {blk.tgt.key}"
        else:
            raise AssertionError(f"Unexpected pop_kind={pre_kind!r} for node {blk.src.key}")
