import numpy as np
import pytest


def _require_pyvista():
    """Import pyvista if available, otherwise skip these tests."""
    return pytest.importorskip("pyvista")


def test_force_point_inside_closed_mesh() -> None:
    pv = _require_pyvista()
    from brain_sim import network_viz as nv

    mesh = pv.Sphere(radius=10.0, theta_resolution=24, phi_resolution=24).triangulate()

    p_out = np.array([25.0, 0.0, 0.0], dtype=np.float32)
    p_in = nv._force_point_inside(mesh, p_out, toward=np.zeros((3,), dtype=np.float32))

    assert p_in.shape == (3,)
    assert bool(nv._points_inside_mask(mesh, p_in.reshape(1, 3))[0])


def test_generate_full_neuron_geometry_is_inside_and_1to1(monkeypatch) -> None:
    pv = _require_pyvista()
    from brain_sim import network_viz as nv

    mesh = pv.Sphere(radius=50.0, theta_resolution=32, phi_resolution=32).triangulate()
    monkeypatch.setattr(nv, "load_brain_mesh", lambda *args, **kwargs: mesh)

    region_names = ["A", "B"]
    region_centroids = np.array(
        [[0.0, 0.0, 0.0], [15.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    region_global_offset = np.array([0, 100], dtype=np.int64)
    region_neuron_count = np.array([100, 50], dtype=np.int64)

    gids, coords, ridx = nv.generate_full_neuron_geometry_inside_brain(
        region_names=region_names,
        region_centroids=region_centroids,
        region_global_offset=region_global_offset,
        region_neuron_count=region_neuron_count,
        seed=123,
        mesh_kind="mni152",  # ignored by monkeypatch
        sigma_mm=3.0,
        radius_mm=10.0,
    )

    assert gids.dtype == np.int64
    assert coords.shape == (150, 3)
    assert ridx.shape == (150,)
    assert int(np.unique(gids).size) == int(gids.size)

    # 1:1 gid mapping (no extras) with deterministic per-region ordering.
    assert np.all(gids[:100] == np.arange(0, 100, dtype=np.int64))
    assert np.all(gids[100:] == np.arange(100, 150, dtype=np.int64))
    assert np.all(ridx[:100] == 0)
    assert np.all(ridx[100:] == 1)

    inside = nv._points_inside_mask(mesh, coords)
    assert bool(np.all(inside))
