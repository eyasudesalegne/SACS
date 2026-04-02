# Comparisons and Ablations

This project supports basic comparisons to justify model complexity.

## Baseline comparison

A minimal baseline model (AR(1)-style fit to time series) produces:
- `baseline_comparison.json`

This compares baseline vs main model on key metrics derived from `records.npz`.

## Ablations

The ablation runner evaluates “what is necessary” by disabling or removing components (best-effort, schematic), producing:
- `ablation_report.json`

Typical ablations:
- disable plasticity
- disable noise
- remove inhibitory edges
- lesion a region (remove edges to/from it)

## Interpretation

Ablations are meant to support transparency and falsifiability, not biological claims.
