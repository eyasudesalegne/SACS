# Run Artifacts

Each simulation produces a run folder under `runs/`, e.g.

`runs/run_YYYYMMDD_HHMMSS_seed0/`

This folder is designed to be portable and (within reason) reproducible.

## Core run outputs

Common files:

- `records.npz` — time series arrays (`t` plus signals such as `anxiety_index`, `amy_rate_hz`, …)
- `spikes.npy` — spike events (Nx2 array: columns `[t, gid]`) when enabled
- `metrics.npz` — additional scalar summaries
- `regions.json` — region metadata (counts, ids)
- optional model/provenance JSONs depending on enabled features

## Legacy analytics outputs

When running legacy analytics (metric registry) and saving results:

- `analytics_result.json` (if enabled)
- plots may be saved depending on GUI actions

## Suite analytics outputs (new)

When running suites (GUI: Analytics → **Run suites**), the run folder may contain:

### Always written
- `analytics_validation.json` — per-suite ok/error + traceback + provenance
- `figure_recipes.json` — how plots were generated (may be empty)

### Per-suite reports
- `analysis_<suite>.json` — JSON report for that suite

Examples:

- `analysis_comparison_effects.json`
- `analysis_dynamics.json`
- `analysis_network.json`
- `analysis_treatment_phase.json`
- `analysis_uncertainty.json`
- `analysis_proxy_indices.json`
- `analysis_event_analysis.json`
- `analysis_directed_influence.json`
- `analysis_calibration.json`

### NPZ / CSV artifacts (safe, no pickle)
- `functional_connectivity_static.npz` (node_names + correlation matrix)
- `functional_connectivity_dynamic.npz` (only if enabled)
- `directed_influence_matrices.npz`
- `proxy_timeseries.npz`
- `sweep_results.csv`

### Plots
- `plots/*.png` — figures saved by suites and/or GUI

## Re-rendering figures

Use:

```bash
python -m brain_sim.analytics.render_figures <RUN_DIR>
```

This regenerates plots and writes:

- `render_log.txt`
