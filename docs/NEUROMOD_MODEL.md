# Neuromodulator proxy model (tonic vs phasic)

This project uses **unitless neuromodulator proxies** (e.g., NE/DA/5-HT) to gate heuristic indices and plasticity.

## What the variables are

For each neuromodulator (DA, NE, 5-HT; and optionally ACh/GABA), the simulator tracks two components:

- **Tonic** (`*_tonic`): a slowly varying baseline component.
- **Phasic** (`*_phasic`): a rapidly varying transient component.

The **total** proxy used by downstream calculations is:

`total = clip(tonic + phasic, 0, 1)`

All values are bounded to **[0, 1]**.

## Kinetics

Both components use a first-order low-pass dynamics toward their respective drives:

`dX/dt = (target - X) / tau + diffusion + noise`

where:

- `tau_tonic_s` is the tonic time constant (slow).
- `tau_phasic_s` is the phasic time constant (fast).

These time constants are in **physiology seconds** (i.e., after any `physiology_time_scale` multiplication in the simulation).

## Drives (what pushes tonic vs phasic)

- **Tonic target** comes from `neuromod_external_inputs` (baseline inputs; can be modified by severity/treatment knobs).
- **Phasic target** comes from **projection-based release** using configured source nuclei activity:

`phasic_target = release_gain[nm] * source_activity[source_nucleus]`

This is a modeling convenience to create transient pulses without claiming a biophysical extracellular concentration.

## Saturation checks

The runtime records how often each neuromodulator component (tonic, phasic, total) is pinned near 0 or 1.

- A run artifact `neuromod_saturation_report.json` reports the **fraction of simulated time** each variable is at bounds.
- If the **total** proxy is pinned near 0 or 1 for more than the configured threshold, the report includes warnings.

## Units and limitations

- These are **not measured concentrations**, **not calibrated**, and **not clinically interpretable**.
- The purpose is hypothesis exploration and qualitative behavior under parameter sweeps.
- For run-specific settings, see `neuromod_model.json` in the run folder.
