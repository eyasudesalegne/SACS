# Validation

Validation includes both **engineering sanity** and **scientific sanity** checks.

## Engineering validation

Written to `validation_report.json`:
- missing artifacts (FAIL loudly)
- NaN/Inf checks
- range checks and saturation/drift checks for key signals

## Scientific sanity validation

Written to:
- `scientific_validation_report.json`
- and summarized inside `validation_report.json`

Checks include:
- severity↑ should shift anxiety_index distribution upward (statistical/sign-consistency)
- treatment↑ should decrease anxiety_index or show monotonic trend (at least one treatment)
- rates remain within declared schematic ranges

## Negative tests

A deliberate “break inhibition” probe should trigger pathological behavior (exploding rates, saturation) and be flagged.
