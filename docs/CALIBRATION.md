# Calibration

Calibration in this project is a **bounded adjustment within declared priors/bounds** to match **schematic targets**.

> Calibration ≠ biological inference.

## Targets

Targets are written to `calibration_targets.json` and include:
- baseline rate targets (Hz) when available
- coupling sign constraints (schematic)
- direction-of-effect expectations for severity and at least one treatment

Each target includes units and a rationale.

## Bounded fitting

When running “Fit weights”, the optimizer:
- adjusts only within bounds / priors
- logs constraint satisfaction
- produces `weight_fit_report.json` (objective breakdown, residuals, constraints, failure modes)

## Disclaimers

Calibration is a workflow tool for a schematic model. It does not claim biological truth.
