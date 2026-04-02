import brain_sim


def test_import_and_version():
    assert hasattr(brain_sim, "__version__")
    assert brain_sim.__version__.startswith("0.")
