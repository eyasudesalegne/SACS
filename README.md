# Brain Circuit Simulation Project (non-clinical)

---

## Overview

brain_sim is a **schematic** computational neuroscience simulator and research GUI for exploring how multi-region circuit dynamics change under controlled parameter perturbations. The simulator represents interacting excitatory and inhibitory populations across a directed, signed connectome, with optional slow subsystems (e.g., neuromodulator-like state variables) and configurable analysis modules. Runs produce unitless proxy metrics and structured artifacts (time series, summaries, validation reports, and provenance metadata) intended for artifact-level reproducibility under fixed seeds and documented configurations.

> **NON-CLINICAL NOTICE:** Outputs are unitless proxy metrics for research use only. They are not clinically validated, not diagnostic, and not suitable for medical decision making.

The framework supports:

## Features

- **Realistic Connectome:** Weighted, plastic, delayed synaptic connections between anatomically inspired brain regions.
- **Neuromodulator Modeling:** Dynamic extracellular concentrations with receptor kinetics and co-modulation effects.
- **Neuron Populations:** Excitatory and inhibitory neuron subclasses with Izhikevich dynamics modulated by neuromodulators.
- **Synaptic Plasticity:** Short-term plasticity and spike-timing-dependent plasticity (STDP) modulated by neuromodulator levels.
- **Patient Diagnostics:** Clinical profile inputs (anxiety, stress, cortisol, HRV, sleep) mapped to simulation severity parameters.
- **Treatment Simulation:** Incorporates pharmacological and behavioral treatments adjusting neuromodulator levels and neuron parameters.
- **Multi-level Analytics:** From basic firing rates to advanced burst statistics and neuromodulator correlation analyses.
- **3D Visualization:** Interactive brain mesh and neuron-level connectivity visualization using PyVista and Nilearn datasets.
- **Extensible GUI:** User-friendly PyQt5 interface to configure parameters, run simulations asynchronously, visualize results, and export data.
- **Logging:** Thread-safe logging with detailed timestamped events and GUI integration.

---


### Reviewer quickstart

```bash
# Create env (recommended)
conda env create -f environment.yml
conda activate gad-3d

# Smoke run (writes a run folder)
brainsim-headless --example --smoke

# Deterministic replication (writes summary + figures)
brainsim-replicate --out runs --seed 0

# Launch GUI
brainsim-gui
```

## Installation

### Requirements

- Python 3.10+ (core)
- Optional extras:
  - Plotting/analytics: `pip install -e .[analytics]`
  - Visualization (3D): `pip install -e .[viz]`
  - GUI: `pip install -e .[gui]`
  - YAML config support: `pip install -e .[config]`
  - Development/test: `pip install -e .[dev]`
  - Optional model-based run reports (GUI): `pip install -e .[llm]`

```
Core dependency set is intentionally minimal (see `pyproject.toml`).
Plotting (matplotlib) is only required for **plot-producing utilities** and GUI analysis tabs.
```

### Installation Steps

1. Clone or download the repository.

2. Create a Python virtual environment (optional but recommended):

```bash
python -m venv venv
source venv/bin/activate  # Linux/macOS
venv\Scripts\activate  # Windows
```

3. Install:

```bash
pip install -e .
```

4. Optional: set an API key as an environment variable to enable model-based reports in the GUI:

```bash
export OPENAI_API_KEY="your_api_key_here"  # Linux/macOS
setx OPENAI_API_KEY "your_api_key_here"    # Windows (restart terminal)
```

---

## Usage

### Running from CLI (recommended)

```bash
brain-sim run --config default --out runs/demo
```

This writes `spikes.npy`, `metrics.npz`, `records.npz`, and `analytics.json` into the output directory.

In addition, the CLI generates a deterministic AI-facing summary:
- `run_summary.json` (structured, machine-readable)
- `run_summary_for_llm.txt` (token-efficient text)

These summaries are what the GUI/API should prefer over raw logs.

### Running the GUI

Install the optional GUI dependencies (PyQt5):

```bash
pip install -e .[gui]
```

Launch the GUI:

```bash
python -m brain_sim.gui3
# or (repo root helper)
python gui3.py
```

### GUI Workflow

The GUI is organized into a left navigation sidebar with dedicated pages:

1. **Simulation** – configure parameters, severity, treatment; run single or batch jobs (non-blocking).
2. **Runs** – browse and filter run directories under `runs/`, load a run into memory.
3. **Analytics** – discover metrics from the registry, edit per-metric parameters, load/save TOML configs, run analytics and save outputs (`analytics.json`, `analytics_metrics.npz`).
4. **Compare/Aggregate** – select multiple run directories and aggregate results across runs.
5. **Export** – export a research bundle (analytics outputs and summaries) into a chosen directory.
6. **Settings** – set the default runs directory and global safety caps for expensive metrics.

All long-running tasks run in background workers; progress and logs appear in the bottom console.
## One-click reproducible experiments

Install plotting extras:

```bash
pip install -e .[analytics]
```

Then run:

```bash
python scripts/run_repro_experiments.py --out runs/experiments
python scripts/calibrate_baseline.py --out runs/calibration
```

Documentation:
- `docs/CONNECTOME_PROVENANCE.md` (why each edge group exists)
- `docs/CALIBRATION.md` (baseline calibration + generalization checks)

These scripts generate:
- stability plots
- neuromod trajectories
- treatment response curves
- core network metrics
- calibration reports + generalization checks

See also:
- `docs/CONNECTOME_PROVENANCE.md`
- `docs/CALIBRATION.md`

---

## Project Structure

```
brain_sim/             # Core simulation package
  __init__.py          # Package initialization and imports
  connectome_data.py   # Anatomical connectome data dict with weights/delays
  region.py            # Brain region and neuron population classes
  # NeuronSubclass is implemented inside region.py
  synapse.py           # Synapse modeling with plasticity and neuromodulation
  synapse_matrix.py    # Sparse (CSR/CSC) synapses + event buffers + STDP/homeostasis
  neuromodulator.py    # Neuromodulator concentrations and receptor kinetics
  config.py            # TOML/JSON/YAML run configuration loader
  configs/default.toml # Packaged default config (use: --config default)
  cli.py               # brain-sim CLI entrypoint
  drives.py            # Various external and internal input drive models
  treatments.py        # Treatment classes affecting neuromodulators and neurons
  diagnostics.py       # Scenario mapping + non-clinical latent-variable index
  analytics.py         # Multi-level simulation analytics and plotting
  simulation.py        # Simulation engine integrating regions, synapses, neuromodulators
  validate_connectome.py # Connectome validation utilities
  logger.py            # stdlib logging wrapper (users can plug handlers)
  network_viz.py       # 3D brain mesh and network visualization using PyVista
gui3.py                # PyQt5 GUI application for running simulations and visualization
scripts/               # Reproducible experiment + calibration scripts
docs/                  # Provenance + calibration docs
```

---

## Key Components

### 1. Simulation Core

- `simulation.py`: Main simulation engine managing brain regions, neuron populations, synapses, neuromodulators, simulation loop, logging, and analytics.
- `region.py`: Defines neuron populations with Izhikevich dynamics, neuromodulation, refractory logic, and conductance-based synapses.
- `synapse.py`: Models synaptic connections including delays, short-term plasticity, and modulation by neuromodulators.

### 2. Connectome & Validation

- `connectome_data.py`: Brain region connectivity with synaptic weights, plasticity factors, and delays.
- `validate_connectome.py`: Utilities to check connectome integrity, parameter correctness, and bidirectionality.

### 3. Neuromodulation

- `neuromodulator.py`: Models extracellular neuromodulator concentrations and receptor kinetics for dopamine, serotonin, norepinephrine, acetylcholine, GABA, and cortisol including HPA axis feedback.

### 4. Treatments

- `treatments.py`: Classes modeling pharmacological and behavioral treatments affecting neuromodulator levels and neuron parameters (e.g., SSRIs, Benzodiazepines, CBT).

### 5. Diagnostics & Patient Profiles

- `diagnostics.py`: Scenario profile representation, optional severity-to-parameters mapping (legacy name preserved), and a non-clinical latent-variable index readout.

### 6. Analytics

- `analytics.py`: Implements simple, intermediate, and advanced analysis functions producing firing rates, spike counts, inter-spike interval metrics, burst detection, synaptic trends, neuromodulator correlations, and spike entropy.

### 7. Visualization

- `network_viz.py`: 3D interactive visualization of brain mesh and neuron-level connectivity using PyVista and Nilearn cortical surfaces.

### 8. GUI

- `gui3.py`: PyQt5 application with controls for inputs, simulation execution in a background thread, real-time logs, plotting tabs, 3D visualization launcher, export functionality, dark mode, and optional model-based run reports via an API key.

---

## Extensibility

- Add new neuron subclasses or brain regions by extending `NeuronSubclass` and `BrainRegion`.
- Implement additional treatments by subclassing `Treatment` in `treatments.py`.
- Extend analysis functions in `analytics.py` for custom metrics.
- Enhance visualization with new plotting methods in `network_viz.py`.
- Integrate other data-driven or experimental connectomes in `connectome_data.py`.

---

## Example Usage Snippet

```python
from brain_sim.simulation import SimulationWithAnalytics
from brain_sim.diagnostics import set_simulation_parameters, summarize_proxy_state

# Create simulation
sim = SimulationWithAnalytics(dt=0.001, duration=10.0)

# Define normalized profile inputs (0–1 unitless proxies)
profile_inputs = {
    "baseline_anxiety": 0.6,
    "stress_level": 0.7,
    "cortisol_sensitivity": 1.2,
    "sleep_deficit": 0.4,
    "cognitive_control": 0.5,
}

# Apply profile-to-model parameterization
severity = set_simulation_parameters(sim, profile_inputs)

# Run simulation
sim.run()

# Access analytics results + proxy readout
print("severity:", severity)
print("rates:", sim.analytics_results["simple"]["firing_rates"])
print("proxy_summary:", summarize_proxy_state(sim))
```

---

## Citation and License

This project is provided for research and educational purposes. Please cite appropriately if used in publications.

---

## Contact

For questions, suggestions, or contributions, please contact:

**Eyasu Desalegne Beyene**  
Email: [e.beyene@ogr.iuc.edu.tr]  
GitHub: [Eyasu Desalegne Beyene]  


## 3D Brain Network Viewer (optional)

- The GUI includes an **Analytics → 3D Brain Network** tab.
- This view is **optional** and requires PyVista/VTK + pyvistaqt.

### Install (Conda recommended)

```bash
conda install -c conda-forge pyvista vtk pyvistaqt
```

### What it shows

- Transparent procedural brain mesh (ellipsoid by default).
- Region centroids colored by binned firing rate.
- Optional sampled neuron cloud (if coordinate artifacts are available).
- Optional structural connectivity overlay (region adjacency; Δw if available).

### Saved runs

When running simulations from the GUI, the app writes extra *additive* artifacts into each run directory:
- `viz_regions.npz`, `viz_coords_sample.npz`, `viz_conn_regions.npz`, `viz_conn_edges_sample.npz`
These enable the 3D viewer to show geometry/connectivity when loading old runs.


### Pinned (archival) install (pip)

For an archival, pinned dependency set matching a known-good environment:

```bash
pip install -r requirements-lock.txt
```
