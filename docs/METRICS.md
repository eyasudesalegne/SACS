# Metrics

All reported metrics should be interpretable as “methods-grade” outputs.

## Registry

Metrics are registered with metadata:
- definition
- units
- windowing/smoothing
- limitations
- expected ranges (schematic)
- optional references

If information is missing, it is auto-filled as a placeholder and marked `completeness: partial`.

## Per-run schema export

Each run writes:
- `metrics_schema.json`

This is a machine-readable description of:
- which metrics/signals exist in the run
- their definitions and units
- how they were computed (windowing/smoothing where applicable)

Use this file when preparing figures or reviewer responses to avoid “what does this metric mean?” confusion.
