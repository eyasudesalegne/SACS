# Schematic anxiety-circuit simulation

## What this is

A **schematic** computational neuroscience tool for exploring hypotheses about anxiety-related circuit dynamics. It provides:

- A compact, region-level circuit with configurable connectome edges and plasticity
- Unitless proxy metrics (e.g., **anxiety_index**) to support exploration and comparison
- A desktop GUI to run simulations and run **analytics suites** in background workers (no UI freezes), compare runs, and export reports/figures

## What this is not

- Not a clinical tool
- Not a diagnostic model
- Not a biologically validated replica of human anxiety-related circuitry (schematic)

**Disclaimer:** This is hypothesis exploration, not clinical inference.

## Intended use

- Explore qualitative effects of parameter changes (severity/treatment knobs)
- Reproduce runs with saved artifacts and manifests
- Generate robustness summaries (seed sweeps + sensitivity screens)

## Key assumptions

- **Connectome is schematic**; provenance and confidence are recorded per edge
- **Functional connectivity is correlation**; not causal
- Calibration fits parameters **within bounded priors**; *calibration ≠ biological inference*

## Known limitations

- Proxy metrics are heuristic and may not map to clinical scales
- Results can be sensitive to randomness and parameter settings
- Small changes to model structure can produce qualitatively different behaviors

## Failure modes

- Pathological dynamics under extreme parameterizations (runaway rates/saturation)
- Over-interpretation of correlations as causal effects
- Overfitting calibration targets beyond declared bounds

## Validation & reproducibility artifacts

Each run folder includes:

- `run_manifest.json` (environment + config + hashes)
- `validation_report.json` + `scientific_validation_report.json`
- `metrics_schema.json`

If analytics suites are run, the run folder also includes (depending on selection):

- `analytics_validation.json` (sanity checks, warnings, and captured exceptions)
- `analysis_*.json` reports (units + interpretation strings; all values are proxies)
- `*_static.npz` / `*_dynamic.npz` (numeric arrays and safe string arrays only; never object arrays)
- `plots/` (saved figures)
- `figure_recipes.json` (figure reproduction recipes: inputs, params, code hash, versions)
- Optional: `seed_sweep_report.json`, `sensitivity_report.json`, `weight_fit_report.json`, `treatment_phase_report.json`, `comparison_report.json`

Use:

- `python -m brain_sim.analytics.render_figures <run_dir>` to regenerate plots from `figure_recipes.json` (writes `render_log.txt`).
- `python -m brain_sim.replay <run_dir>` (if present) to regenerate selected exports from saved artifacts.
