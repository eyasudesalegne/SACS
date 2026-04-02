import numpy as np


def test_graph_metrics_degrees_and_hubs():
    from brain_sim.gui.graph_metrics import weighted_in_out_degree, hub_score, top_k_indices, top_incoming_to

    # 3-node directed weighted graph
    # 0 -> 1 (0.5), 0 -> 2 (-0.2), 1 -> 2 (0.1), 2 -> 0 (0.4)
    w = np.array(
        [
            [0.0, 0.5, -0.2],
            [0.0, 0.0, 0.1],
            [0.4, 0.0, 0.0],
        ],
        dtype=float,
    )

    in_deg, out_deg = weighted_in_out_degree(w, use_abs=True)
    assert np.allclose(out_deg, [0.7, 0.1, 0.4])
    assert np.allclose(in_deg, [0.4, 0.5, 0.3])

    hs = hub_score(out_deg)
    top = top_k_indices(hs, k=2)
    assert top[0] == 0

    inc2 = top_incoming_to(w, target=2, k=2, use_abs=True)
    # incoming to 2: from 0 (abs 0.2), from 1 (0.1)
    assert inc2[0][0] == 0


def test_top_k_paths_basic():
    from brain_sim.gui.graph_metrics import top_k_paths

    # Two paths from 0 to 3:
    # 0-1-3 product=0.9*0.9=0.81
    # 0-2-3 product=0.8*0.8=0.64
    w = np.zeros((4, 4), dtype=float)
    w[0, 1] = 0.9
    w[1, 3] = 0.9
    w[0, 2] = 0.8
    w[2, 3] = 0.8

    paths = top_k_paths(w, 0, 3, k=2, sign_filter="all")
    assert paths[0][0] == [0, 1, 3]
    assert paths[1][0] == [0, 2, 3]
    assert paths[0][1] > paths[1][1]


def test_top_k_paths_sign_filter():
    from brain_sim.gui.graph_metrics import top_k_paths

    w = np.zeros((3, 3), dtype=float)
    w[0, 1] = -0.9
    w[1, 2] = -0.9
    w[0, 2] = 0.2

    # inhibitory-only should pick the 0->1->2 path
    paths = top_k_paths(w, 0, 2, k=1, sign_filter="inh")
    assert paths and paths[0][0] == [0, 1, 2]
