# Supplement — Methods, Parameters, and Figure Replication

This document is intended to function like a **paper supplement** for the tool.

## Components overview

- **Neuron/region dynamics:** region-level populations with configurable time constants and stochastic drive
- **Connectome:** directed, signed edges with optional provenance and confidence
- **Plasticity (optional):** bounded updates recorded in `plasticity_model.json`

## Parameters and units

All selected metrics and their units/definitions are exported per run in:

- `metrics_schema.json`

Use this file as the authoritative reference for:

- units
- smoothing/windowing
- expected ranges
- known limitations

## Calibration targets

Calibration targets are stored in:

- `calibration_targets.json`

Fitting is bounded by priors/bounds and produces:

- `weight_fit_report.json`

**Calibration ≠ biological inference.**

## Robustness

- **Seed sweeps** output `seed_sweep_report.json` and `seed_sweep_table.csv`
- **Sensitivity screening** produces `sensitivity_report.json` + tornado plot

Prefer reporting distributions (not single traces) for any claimed effect.

## Figure replication

Generate schematic Figures 1–3 with one command:

```bash
python -m brain_sim.demos.make_figures --out outputs
```

Outputs are written to:

- `outputs/figures/`
- `outputs/runs/`

All figures are hypothesis exploration only, not clinical inference.


## Replication

To reproduce a minimal deterministic artifact+figure set:

```bash
brainsim-replicate --out runs --seed 0
```

Outputs:
- `summary.json` (stable statistics + config hash)
- `replication_manifest.json` (versions)
- `figures/` (PNG plots; time-series + connectivity proxy)

If you run the command twice with the same seed and environment, `summary.json` content is identical.
