# Plasticity model (Set 8)

This project includes **optional synaptic plasticity** intended for **learning experiments** on a *schematic* anxiety circuit model.

**Truthfulness / scope**
- This is **not** a biological claim.
- Plasticity is used as a controlled *hypothesis generator*.
- All learning is **bounded** by hard weight limits.

## Safety toggle: Learning experiments mode

The GUI exposes **“Learning experiments mode”** (default **OFF**).

- **OFF**: synapses transmit normally, but **weights do not change**.
- **ON**: plasticity updates may change weights, subject to bounds and sanity checks.

This prevents accidental weight drift during routine simulations.

## Plasticity modes

Plasticity is configured through `PlasticityConfig`:

- `stdp_pair` (legacy): pair-based STDP (LTP on arrival, LTD on post spikes)
- `three_factor`: block-level eligibility trace gated by an effective neuromodulatory/stress gate
- `off`: no plasticity updates

## Gate semantics (tonic + phasic)

In `three_factor` mode, weight updates use an **effective gate** in `[0, 1]`:

1) **Tonic gate**
- Derived from the neuromodulator gate scalar (legacy range, typically `[-1, 1]`)
- Clipped to the configured range, then normalized into `[0, 1]`

2) **Phasic gate (optional)**
- A lightweight pulse generator driven by a circuit signal (default: amygdala/BLA activity)
- Adds short-lived bursts on top of tonic gating

3) **Effective gate**

`effective_gate = clamp(tonic_gate + phasic_gate, 0, 1)`

## Sanity checks

- Learning rates must be **non-negative**.
- Weight bounds are enforced with **hard clipping** after each update.

Warnings are exported in `plasticity_model.json` under `learning_rates.sanity.warnings`.

## Run artifact: `plasticity_model.json`

Each saved run attempts to write a machine-readable description of the plasticity model:

- rule/mode
- whether learning mode was enabled
- gate semantics and phasic pulse parameters
- bounds policy
- learning-rate sanity warnings

This artifact is used for provenance and reproducibility.
