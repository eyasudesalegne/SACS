# Reproducibility

This project treats reproducibility as a first-class output of every run.

## What is saved every run

Each run folder contains a stable set of artifacts (records, metrics, provenance, validation, etc.) plus:

- `run_manifest.json` — environment + inputs + parameters + file hashes + artifact inventory.

The manifest includes:
- code version (git commit hash when available)
- OS / Python version / CPU arch
- selected dependency versions
- random seed(s)
- full parameter snapshot (resolved params + priors used)
- SHA256 hashes of key input files (connectome, priors, cell types, meshes if used)
- run start/end timestamps and runtime

## Determinism policy

- Config/connectome loading is deterministic (stable ordering).
- Randomness must be controlled by explicit seeds and recorded in the manifest.
- Missing provenance must WARN (never crash).

## Replay (no re-simulation)

Use replay to regenerate overview exports from saved artifacts:

```bash
python -m brain_sim.replay <run_dir>
```

Replay writes to `<run_dir>/replay_exports/` and **does not** rerun the simulator.

## Reviewer note

The intent is that reviewers can audit “what produced this figure” via the manifest and replayable artifacts.
