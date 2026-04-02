# Architecture

This repository is a mechanistic circuit simulator with explicit subsystems for:

- **Circuit construction** (typed connectome + Dale’s law)
- **Neuron populations** (Izhikevich 1-compartment and optional reduced 2-compartment)
- **Synapses** (conductance receptor kinetics + delays + STDP/plasticity controller)
- **Neuromodulators** (DA/NE/5-HT/Cort) plus **HPA axis** for cortisol
- **Diagnostics** (latent non-clinical index + summary observables)

The CLI (`python -m brain_sim.cli`) loads a configuration file into `RunConfig` and
instantiates `SimulationWithAnalytics`.

## Module responsibilities

### `brain_sim/config.py`
- Dataclass schema for all runtime configuration.
- Loads `brain_sim/configs/default.toml` for the built-in demo.

### `brain_sim/cli.py`
- CLI entry point. Builds `SimulationWithAnalytics` from config.
- Writes outputs to the run directory (`spikes.npy`, `metrics.npz`, `records.npz`, optional CSV logs).

### `brain_sim/simulation.py`
- Orchestrates build, stepping order, logging, and output.
- Owns the primary seeded RNG used to drive stochasticity.

**Build pipeline** (simplified):
1. Load connectome edges (`connectome_loader.py` / `connectome_data.py`)
2. Create populations per node key (`BrainRegion` + `NeuronSubclass` in `region.py`)
3. Build synapse blocks (`SynapseMatrix.from_edges` in `synapse_matrix.py`)
4. Initialize slow subsystems: `Neuromodulator`, HPA (`neuromodulator.py`), treatments (`treatments.py`)

**Step order** (per outer dt):
1. External inputs → neuron current injection
2. Synapse delivery (`SynapseMatrix.deliver`) updates conductances
3. Neuron integration (`NeuronSubclass.step`) detects spikes
4. Plasticity controller updates (pair-STDP or three-factor) if enabled
5. Neuromodulators + HPA (`Neuromodulator.step_dt`)
6. Diagnostics/index update (`diagnostics.py`) and record writing

### `brain_sim/region.py`
- `BrainRegion`: containers for excitatory/inhibitory populations.
- `NeuronSubclass`: vectorized neuron + conductance state.

### `brain_sim/synapse_matrix.py`
- Sparse synapse blocks (pre→post) with delays.
- Receptor-type kinetics and optional plasticity hooks.

### `brain_sim/plasticity.py`
- Mode switch and thin interface for plasticity.

### `brain_sim/neuromodulator.py`
- Projection-based neuromodulator release/uptake.
- HPA axis model for cortisol when enabled.

### `brain_sim/diagnostics.py`
- Non-clinical latent index and summaries.

### `brain_sim/treatments.py` + `brain_sim/dosing.py`
- Dose scheduling, PK/PD, and therapy session hooks.

### `brain_sim/cell_types.py` (Set 13)
- Biological subtype taxonomy presets (RS/IB/PV/SOM/VIP) and routing preferences.

## Data flow diagram (textual)

```
Config → SimulationWithAnalytics
  → build populations (region.py)
  → build synapses (synapse_matrix.py)
  → run loop:
       synapses → neurons → plasticity → neuromod/HPA → diagnostics → output
```
