import json

from brain_sim.connectome_data import get_builtin_typed_connectome, load_connectome_edges_yaml


def test_connectome_yaml_loads_deterministically():
    obj1 = load_connectome_edges_yaml()
    obj2 = load_connectome_edges_yaml()

    # JSON-stable compare (ordering in YAML list is stable in file)
    s1 = json.dumps(obj1, sort_keys=True, default=str)
    s2 = json.dumps(obj2, sort_keys=True, default=str)
    assert s1 == s2

    edges = get_builtin_typed_connectome()
    assert len(edges) > 0
    # Basic schema checks
    for e in edges:
        assert e.pre_region
        assert e.post_region
        assert e.pre_cell_type in ("E", "I")
        assert e.synapse_type in ("AMPA_NMDA", "GABA_A")
        assert e.w_mean >= 0
        assert e.w_std >= 0
