# Release checklist

## Run in development

```bash
python -m brain_sim.gui3
```

## Build with PyInstaller

1. Create/activate the build environment (Windows recommended).
2. Run the existing PyInstaller build script/spec used by this repository.
3. Verify the bundled app can:
   - start the GUI
   - run a simulation
   - load a run and compute analytics
   - open the 3D viewer

Notes:
- Runtime resources must be bundled (params, templates, icons). Use `brain_sim.gui.resources.resource_path()` for runtime loads.

## Build the installer (Inno Setup)

1. Build the PyInstaller output first.
2. Run the repository’s `.iss` script (if present) in Inno Setup.
3. Install on a clean machine and run a basic smoke test.
