# PyInstaller spec for Windows frozen builds
# Build from repo root:
#   pyinstaller --clean -y packaging/pyinstaller.spec

import sys
from pathlib import Path

# NOTE:
# Avoid collect_data_files('brain_sim') here.
# In some editable/dev layouts PyInstaller can resolve a non-package module
# named "brain_sim" (or fail to treat it as a package), which causes:
#   "collect_data_files - skipping data collection ... as it is not a package."
# We include our resources explicitly via Tree(), which is robust.
from PyInstaller.building.datastruct import Tree

block_cipher = None

# PyInstaller executes spec files via exec(); __file__ may be missing.
# sys.argv[0] is the spec path when invoked as: pyinstaller -y packaging/pyinstaller.spec
SPEC_FILE = Path(sys.argv[0]).resolve()
ROOT = SPEC_FILE.parents[1]

# Entry point: equivalent of `python -m brain_sim.gui3`
ENTRY_SCRIPT = ROOT / "packaging" / "entry_gui3_module.py"
if not ENTRY_SCRIPT.exists():
    raise SystemExit(f"Entry script not found: {ENTRY_SCRIPT}")

pathex = [str(ROOT)]

"""PyInstaller spec.

Note on datas vs Tree():
  - Analysis(datas=...) requires 2-tuples: (source, dest_dir)
  - Tree() generates TOC-style 3-tuples (dest, src, typecode)

Passing Tree() entries into Analysis.datas triggers:
  ValueError: too many values to unpack (expected 2)

So we keep Analysis.datas as 2-tuples only, and pass Tree() objects into
COLLECT(), which supports TOC-style entries.
"""

datas = []
trees = []

# Include everything under brain_sim/params (YAML priors, etc.).
params_dir = ROOT / "brain_sim" / "params"
if params_dir.exists():
    trees.append(Tree(str(params_dir), prefix="brain_sim/params"))

# Optional assets directory (icons, meshes, etc.)
assets_dir = ROOT / "brain_sim" / "assets"
if assets_dir.exists():
    trees.append(Tree(str(assets_dir), prefix="brain_sim/assets"))

# (Optional) also include the icon at top-level for convenience.
for ico in [ROOT / "packaging" / "brainsim.ico", ROOT / "brain_sim" / "assets" / "brainsim.ico"]:
    if ico.exists():
        datas.append((str(ico), "."))

# PyVista can optionally try to use trame for web-based UI; we don't ship that.
excludes = ["pyvista.trame", "trame"]

a = Analysis(
    [str(ENTRY_SCRIPT)],
    pathex=pathex,
    binaries=[],
    datas=datas,
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="brainsim",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,  # set True for debugging
    disable_windowed_traceback=False,
    icon=str(ROOT / "packaging" / "brainsim.ico") if (ROOT / "packaging" / "brainsim.ico").exists() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    *trees,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="brainsim",
)
