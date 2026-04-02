# Robustness

The project emphasizes within-model stability by reporting sensitivity to random seeds and other documented perturbations. Any stability results should be interpreted as properties of this schematic model under the specified tests (not biological or clinical validity).

## Seed sweeps

A seed sweep produces distributions rather than a single curve:
- `seed_sweep_report.json`
- `seed_sweep_table.csv`

It computes claim-level stability badges (PASS/WARN/FAIL) based on sign consistency across seeds.

## Sensitivity screening

A cheap “Sobol-lite / one-at-a-time” screen produces:
- `sensitivity_report.json`
- tornado-style ranking of influential parameters/edges

## Interpreting stability badges

- PASS: direction consistent in most seeds (default ≥80%)
- WARN: moderate consistency (default ≥60%)
- FAIL: inconsistent or unstable effect
