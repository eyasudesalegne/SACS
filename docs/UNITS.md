# Units policy (v1)

This repository uses a mix of **biophysical units** (time, voltage) and **dimensionless “model units”** (conductances/weights/currents). The goal is internal consistency: every parameter has an explicit unit, and config validation enforces safe numeric ranges.

## Time

- `run.dt` (simulation timestep) is in **seconds (s)**.
- `run.duration` is in **seconds (s)**.
- Any config field ending in `_s` is in **seconds (s)**.
- Any config field ending in `_ms` is in **milliseconds (ms)**.

### Delays

- Typed connectome edges store delays as:
  - `delay_ms_mean` / `delay_ms_std` in **milliseconds (ms)**.
- During simulation, delays are converted into **integer timesteps** via `delay_steps = max(1, round(delay_s / dt))`.

## Voltage

- Membrane voltages (`NeuronSubclass.v` for soma, `NeuronSubclass.v_dend` for dendrite when enabled) are in **millivolts (mV)**.
- Reversal potentials (`E_ampa`, `E_gaba`, etc.) are in **millivolts (mV)**.
- NMDA magnesium block uses the soma/dendrite voltage expressed in **mV**.

## Conductances, synaptic weights, currents

This simulator uses **dimensionless model units** for:

- Synaptic conductances: `g_ampa`, `g_nmda`, `g_gaba` (and compartment variants when enabled)
- Synaptic weights (connectome `w_mean`, `w_std`)
- Injected / bias currents (`I_bias`, external drives)

The membrane update equations treat these model units consistently across all terms. Validation therefore enforces **relative sanity** (non-negativity, reasonable magnitudes), not exact SI units.

## Slow-subsystem time scaling

- `run.physiology_time_scale` is **dimensionless**.
- It compresses/expands slow subsystems (neuromodulators / HPA-like dynamics) relative to the neural timestep.

---

## Safe ranges (configuration sanity checks)

The validator (`brain_sim/validate_config.py`) enforces the following *safe ranges*.

| Parameter | Unit | Rule |
|---|---:|---|
| `run.dt` | s | `dt_min <= dt <= dt_max` and `dt > 0` |
| `run.duration` | s | `duration > 0` |
| any `tau_*_s` (synapses, OU, dendrite) | s | `tau > 0`; large values emit warnings |
| subtype params `*_ms` | ms | `>= 0` (and `na_inact_tau_ms > 0`) |
| probabilities (`p_conn`, `corr_frac`, `gaba_soma_frac`) | unitless | in `[0, 1]` |
| standard deviations (`*_std`, `sigma_*`) | unitless | `>= 0` |
| mode strings | unitless | must be in allowed set (e.g., `bg_mode`, `neuron_model`) |

### Default validator bounds (v1)

- `run.dt_min = 1e-5 s` (10 µs)
- `run.dt_max = 1e-2 s` (10 ms)

Generic time-constant range used for warnings:

- `tau_min = 1e-5 s`
- `tau_max = 10.0 s`

These are intentionally broad. The validator enforces **positivity** for all time constants, and uses the range above to emit warnings for clearly extreme values.

These are chosen to keep Euler-type updates numerically well behaved for the built-in defaults (e.g., synaptic rise/decay time constants on the order of 1–100 ms).
