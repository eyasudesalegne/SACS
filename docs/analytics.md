# Analytics Suite

This project provides **schematic, proxy** analytics for exploring hypotheses in an anxiety-circuit simulator.

**Scope / truthfulness**

- Outputs are **not clinically validated**.
- Metrics are intended as **research tooling** (hypothesis generation, robustness checks, comparisons), not biological inference.

## Two analytics paths

1) **Legacy metric registry (GUI: Analytics → "Run selected analytics")**
   - Fine-grained per-metric selection (simple/intermediate/advanced).
   - Produces an in-memory `AnalyticsResult` and can be saved into the run folder.

2) **New analytics suites (GUI: Analytics → "Run suites")**
   - Higher-level, report-oriented analyses that write **artifacts** to the run folder.
   - Always writes `analytics_validation.json` and `figure_recipes.json`.

## Suites (by stage)

The suites are registered by name and can be run via the GUI or programmatically through:

```python
from brain_sim.analytics.orchestrator import run_analytics
summary = run_analytics(run_dir, records, spikes, config, analyses=[...], context={...})
```

### Stage 2–3 suites

- `comparison_effects` — baseline vs condition deltas (mean/peak/AUC) + effect sizes (bootstrap CI).
- `dynamics` — autocorrelation + PSD (Welch, if available) + lightweight changepoints.
- `network` — functional connectivity (static correlation matrix) + optional sliding window.
- `treatment_phase` — pre/during/post summaries, latency/half-time, rebound metrics.
- `uncertainty` — seed/replicate summaries (AUC/peak distributions, CI) + optional sensitivity tornado.

### Stage 4–5 suites

- `proxy_indices` — configurable composite proxy indices (z-scored by default; schematic).
- `event_analysis` — burst/synchrony summaries if spikes exist (skips cleanly otherwise).
- `directed_influence` — lagged cross-correlation “influence” (exploratory; not causal).
- `calibration` — bounded fit to user targets ("Calibration ≠ biological inference").

## Validation and sanity checks

After suites run, the run directory contains `analytics_validation.json`:

- `ok`: overall status
- `analyses`: per-suite ok/error + traceback on failure
- warnings: saturation, missing signals, too-short runs, etc.

Suites are **best-effort**: failures are recorded but do not crash the GUI.

## Reproducible figures

When a suite saves plots, it records a recipe in `figure_recipes.json`.

You can regenerate plots headlessly:

```bash
python -m brain_sim.analytics.render_figures <RUN_DIR>
```

This creates/updates `<RUN_DIR>/plots/` and writes `render_log.txt`.
