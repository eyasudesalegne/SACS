import numpy as np

from brain_sim.simulation import SimulationWithAnalytics
from brain_sim.treatments import apply_treatment


def test_ssri_treatment_effects_on_tonic_drives_and_bias():
    # Accelerate "clinical" time so SSRI onset becomes visible in a short simulation.
    sim = SimulationWithAnalytics(
        duration=0.2,
        dt=0.001,
        seed=0,
        neuron_scale=0.02,
        physiology_time_scale=86400.0 * 30.0,
        log_every_steps=0,
    )

    # Snapshot baseline tonic 5-HT drive and amygdala bias
    base_5ht = sim.neuromod_external_inputs["5-HT"].copy()
    base_bla_bias = float(sim.nodes["BLA_E"].pop.I_bias)

    apply_treatment(sim, "SSRI", intensity=1.0, dosage=1.0, frequency=0.0)

    sim.run(run_analytics=False)

    # SSRI should increase tonic 5-HT drive and reduce amygdala excitability bias.
    assert np.mean(sim.neuromod_external_inputs["5-HT"]) > np.mean(base_5ht)
    assert float(sim.nodes["BLA_E"].pop.I_bias) < base_bla_bias + 1e-6


def test_benzodiazepine_increases_inhibitory_effective_gain():
    sim = SimulationWithAnalytics(
        duration=0.05,
        dt=0.001,
        seed=1,
        neuron_scale=0.02,
        physiology_time_scale=3600.0,
        log_every_steps=0,
    )

    # Snapshot average inhibitory gain
    inh_blocks = [b for b in sim.synapse_blocks if getattr(b.matrix, "is_inhibitory", False)]
    base_gain = float(np.mean([b.gain for b in inh_blocks]))

    apply_treatment(sim, "Benzodiazepine", intensity=1.0, dosage=1.0, frequency=0.0)
    sim.run(run_analytics=False)

    inh_blocks2 = [b for b in sim.synapse_blocks if getattr(b.matrix, "is_inhibitory", False)]
    new_gain = float(np.mean([b.gain for b in inh_blocks2]))

    assert new_gain > base_gain
