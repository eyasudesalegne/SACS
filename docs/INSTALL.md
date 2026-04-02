# Install

This project supports both **Conda (recommended on Windows)** and **pip** installs.

## Option 1 — Conda (recommended)

From the repository root:

```bash
conda env create -f environment.yml
conda activate gad-3d
```

Verify:

```bash
brainsim-headless --smoke
brainsim-gui
```

## Option 2 — pip (editable)

Create a clean venv and install:

```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .[all,dev]
```

Verify:

```bash
brainsim-headless --smoke
brainsim-gui
```

## Running out-of-box (bundled tiny example)

The package includes a small schematic dataset.

```bash
brainsim-headless --example
```

## Troubleshooting

### Qt / GUI issues on Linux

If Qt can’t find a display:

```bash
export QT_QPA_PLATFORM=offscreen
```

### VTK / PyVista on Windows

If you see OpenGL errors, update graphics drivers and ensure you installed VTK from conda-forge.

### Data path override

You can override where packaged data is loaded from:

```bash
set BRAINSIM_DATA_ROOT=E:\path\to\data
```


## Pinned dependency option (archival)

This repo includes `requirements-lock.txt`, a snapshot of versions from a known-good environment.

```bash
pip install -r requirements-lock.txt
```

Note: this is a convenience pinset; conda remains the recommended path on Windows.


## Deterministic replication command

```bash
brainsim-replicate --out runs --seed 0
```

This writes `summary.json`, `replication_manifest.json`, and a `figures/` folder under a deterministic replication directory.
