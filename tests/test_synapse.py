from brain_sim.neuromodulator import Neuromodulator
from brain_sim.region import BrainRegion, NeuronSubclass
from brain_sim.legacy.synapse import Synapse


def test_synapse_delivers_current():
    dt = 0.001
    nm = Neuromodulator(dt, duration=0.1)
    r1 = BrainRegion("R1_E", centroid=[0,0,0])
    r2 = BrainRegion("R2_E", centroid=[0,0,0])
    p1 = NeuronSubclass("excitatory", 1, {"noise_amp":0.0,"noise_rate":0.0}, nm, 0, [0,0,0])
    p2 = NeuronSubclass("excitatory", 1, {"noise_amp":0.0,"noise_rate":0.0}, nm, 0, [0,0,0])
    p1._outgoing=[[]]
    p2._incoming=[[]]
    r1.add_population(p1)
    r2.add_population(p2)

    syn = Synapse(r1, r2, weight=1.0, delay_steps=1, is_inhibitory=False, neuromod=nm,
                  pre_neuron=0, post_neuron=0, pre_population=p1, post_population=p2)
    # schedule a spike and propagate at t=0 then at t=dt (arrives after 1 step)
    syn.enqueue(0.0)
    _ = syn.propagate(0.0, enabled_plasticity=False)
    assert float(p2.I[0]) == 0.0
    _ = syn.propagate(dt, enabled_plasticity=False)
    assert float(p2.I[0]) > 0.0
