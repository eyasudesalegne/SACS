# Profiling hotspots

This project ships with two ways to profile runtime hotspots:

1) CLI subcommand

```bash
python -m brain_sim.cli profile --duration 2.0 --dt 0.001 --neuron-scale 0.05 --seed 0 --out runs/profile
```

Artifacts written to `<out>`:
- `profile.pstats` (cProfile stats)
- `profile.txt` (top table)
- `run/` (metrics/spikes)

2) Standalone script (useful from a fresh clone)

```bash
python scripts/profile_hotspots.py --duration 2.0 --dt 0.001 --neuron-scale 0.05 --seed 0 --out runs/profile
```

## What to expect

On typical runs, the dominant hotspots are:

- **Neuron integration** (`brain_sim/region.py:NeuronSubclass.step`) — vectorized Izhikevich updates, noise, thresholding, and clipping.
- **Neuromodulation** (`brain_sim/region.py:NeuronSubclass.apply_neuromodulation`) — receptor lookups and bounded parameter modulation.
- **Synaptic delivery** (`brain_sim/synapse_matrix.py`) — event bucketing by delays and scatter-add into conductances.

A sample profile (0.5 s, dt=5 ms, neuron_scale=0.02) typically shows most cumulative time in `region.py:step`, largely from NumPy `clip` and `exp`.

## Practical performance levers

- Reduce `neuron_scale` during development.
- Increase `dt` for coarse-grained exploratory runs (then re-run at smaller `dt` for stability checks).
- If you need large-scale runs, consider updating neuromodulation on a slower cadence (e.g., every N steps) and/or using approximation tables for the NMDA gating term.
