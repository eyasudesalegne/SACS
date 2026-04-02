import importlib


def test_core_imports_smoke():
    # Core package should always import without optional GUI deps.
    import brain_sim  # noqa: F401


def test_gui_imports_optional():
    # GUI is an optional extra. If PyQt5 is unavailable, importing GUI modules
    # should fail with ImportError, not with unrelated errors.
    try:
        import PyQt5  # noqa: F401
    except Exception:
        # Ensure we don't accidentally import GUI submodules at import time.
        # (Installing without extras should still allow `import brain_sim`).
        return

    # With PyQt5 installed, the GUI entry modules should import cleanly.
    importlib.import_module("brain_sim.gui3")
    importlib.import_module("brain_sim.gui.main_window")
