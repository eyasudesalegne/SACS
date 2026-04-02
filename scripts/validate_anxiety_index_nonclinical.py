"""Validate Set 11 non-clinical latent-variable index.

Runs a very short simulation with the default config and prints:
- Latent summaries (arousal/threat_sensitivity/control_efficacy)
- anxiety_index range
- The canonical non-clinical disclaimer string
- A quick check that output text does not contain clinical/diagnostic wording

Runtime target: <2s.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from brain_sim.cli import _write_env_json
from brain_sim.config import load_config
from brain_sim.diagnostics import NONCLINICAL_DISCLAIMER
from brain_sim.reporting import compute_run_summary
from brain_sim.simulation import SimulationWithAnalytics


def main() -> None:
    cfg = load_config("default")

    # Short run: keep it fast and deterministic.
    sim = SimulationWithAnalytics(
        dt=float(getattr(cfg, "dt", 0.001)),
        duration=0.25,
        seed=int(getattr(cfg, "seed", 0) or 0),
        neuron_scale=0.03,
        max_synapses_per_pre=int(getattr(cfg, "max_synapses_per_pre", 10)),
        max_post_samples=int(getattr(cfg, "max_post_samples", 80)),
        plasticity_enabled=bool(getattr(cfg, "plasticity_enabled", True)),
        plasticity=getattr(cfg, "plasticity", None),
        physiology_time_scale=float(getattr(cfg, "physiology_time_scale", 1.0)),
        neuromod=getattr(cfg, "neuromod", None),
        hpa=getattr(cfg, "hpa", None),
        index=getattr(cfg, "index", None),
        baseline_bias_exc=float(getattr(cfg, "baseline_bias_exc", 8.0)),
        baseline_bias_inh=float(getattr(cfg, "baseline_bias_inh", 4.0)),
        synapses_cfg=getattr(cfg, "synapses", None),
        bg_mode=str(getattr(cfg, "bg_mode", "conductance_ou")),
        bg_ou=getattr(cfg, "bg_ou", None),
        subtypes_cfg=getattr(cfg, "subtypes", None),
        neuron_model=str(getattr(cfg, "neuron_model", "izhikevich_1c")),
        two_compartment=getattr(cfg, "two_compartment", None),
        synapse_routing=getattr(cfg, "synapse_routing", None),
        connectome_mode=str(getattr(cfg, "connectome_mode", "builtin_typed")),
        connectome_path=getattr(cfg, "connectome_path", None),
        connectome_cfg=getattr(cfg, "connectome", None),
        log_every_steps=0,
        record_weights_every_steps=50,
    )
    if getattr(cfg, "external_drives", None):
        sim.external_inputs.update(getattr(cfg, "external_drives"))

    sim.run(run_analytics=False)

    rec = sim.records
    ai = np.asarray(rec.get("anxiety_index", []), dtype=float)
    lat_a = np.asarray(rec.get("arousal", []), dtype=float)
    lat_t = np.asarray(rec.get("threat_sensitivity", []), dtype=float)
    lat_c = np.asarray(rec.get("control_efficacy", []), dtype=float)

    print(NONCLINICAL_DISCLAIMER)
    print("latents (mean):", {
        "arousal": float(np.mean(lat_a)) if lat_a.size else 0.0,
        "threat_sensitivity": float(np.mean(lat_t)) if lat_t.size else 0.0,
        "control_efficacy": float(np.mean(lat_c)) if lat_c.size else 0.0,
    })
    print("anxiety_index range:", (float(np.min(ai)) if ai.size else 0.0, float(np.max(ai)) if ai.size else 0.0))

    summary = compute_run_summary(sim, patient_inputs=None, severity=None)
    s = json.dumps(summary)
    banned = ["GAD-7", "diagnosis", "disorder"]
    hits = [b for b in banned if b.lower() in s.lower()]
    print("banned_terms_present:", hits)

    # Optional: write a local run summary (useful when running manually).
    out_dir = Path("runs") / "validate_index"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_env_json(out_dir, cfg, "default")

    if hits:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
