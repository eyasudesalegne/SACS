# Unified configuration schema

This document summarizes the configuration keys understood by `brain_sim.config.RunConfig`.

The canonical demo config is `brain_sim/configs/default.toml`.

## Core `[run]`

- `run.dt` (float, seconds)
- `run.duration` (float, seconds)
- `run.seed` (int|null)
- `run.neuron_scale` (float)
- `run.max_synapses_per_pre` (int)
- `run.max_post_samples` (int)
- `run.plasticity_enabled` (bool)
- `run.physiology_time_scale` (float)

## Plasticity `[run.plasticity]` (Set 8)

- `run.plasticity.mode` (str: `stdp_pair`|`three_factor`|`off`)
- `run.plasticity.three_factor.elig_tau_s` (float)
- `run.plasticity.three_factor.lr` (float)
- `run.plasticity.three_factor.gate_weights` (table: DA, NE, 5HT, Cort)
- `run.plasticity.three_factor.gate_clip.min` (float)
- `run.plasticity.three_factor.gate_clip.max` (float)
- `run.plasticity.inhibitory.enabled` (bool)
- `run.plasticity.inhibitory.target_hz` (float)
- `run.plasticity.inhibitory.lr` (float)
- `run.plasticity.inhibitory.ema_tau_s` (float)

## Neuromodulators `[run.neuromod]` (Set 9)

- `run.neuromod.sources` (table: DA, NE, 5HT)
- `run.neuromod.release_gain` (table: DA, NE, 5HT)
- `run.neuromod.uptake_rates` (table: DA, NE, 5HT)
- `run.neuromod.receptor_densities` (table: region -> receptor -> float)
- Existing noise/diffusion keys remain supported via `NeuromodConfig`.

## HPA axis `[run.hpa]` (Set 10)

- `run.hpa.enabled` (bool)
- `run.hpa.hpa_substep_s` (float)
- `run.hpa.circadian.base` (float)
- `run.hpa.circadian.amp` (float)
- `run.hpa.circadian.phase_h` (float)
- `run.hpa.stress_kernel.tau_rise_s` (float)
- `run.hpa.stress_kernel.tau_decay_s` (float)
- `run.hpa.params.*` (floats; see `HPAConfig` in code)

## Index `[run.index]` (Set 11)

- `run.index.enabled` (bool)
- `run.index.latent_weights` (table: arousal, threat_sensitivity, control_efficacy)
- `run.index.clamp.min` (float)
- `run.index.clamp.max` (float)
- `run.index.nonclinical_labels` (bool)

## Treatments `[run.treatment]` (Set 12)

- `run.treatment.name` (str)
- `run.treatment.schedule` (array of `{time_h: float, dose: float, route?: str}`)
- `run.treatment.pk.ka` (float)
- `run.treatment.pk.ke` (float)
- `run.treatment.pk.V` (float)
- `run.treatment.target_engagement.<drug>` (table, e.g. `emax`, `ec50`)
- `run.treatment.therapy.enabled` (bool)
- `run.treatment.therapy.schedule` (array of `{time_h: float, duration_h: float}`)
- `run.treatment.therapy.targets.pathways` (list[str])
- `run.treatment.therapy.targets.neuromod_gate_boost` (float)

## Cell-type taxonomy `[run.cell_types]` (Set 13)

- `run.cell_types.enabled` (bool)
- `run.cell_types.subtype_ratios.<region>` (table of floats)
  - excitatory: `RS`, `IB`
  - inhibitory: `PV`, `SOM`, `VIP`
- `run.cell_types.params.<subtype>` (table of float overrides `{a,b,c,d}`)

## Background noise `[run.bg_ou]` (Set 3)

See `BackgroundOUConfig` in `brain_sim/config.py`.

## Synapses and routing

- `synapses.*` and `run.synapses.*` (receptor kinetics)
- `run.synapse_routing.*` (compartment targets and GABA soma fraction)

## Connectome

- `run.connectome.*` (source, path, ingestion options)

---

For authoritative defaults and full key lists, inspect:
- `brain_sim/config.py` (dataclasses)
- `brain_sim/configs/default.toml` (demo defaults)