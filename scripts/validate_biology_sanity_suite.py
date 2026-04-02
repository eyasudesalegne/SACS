"""Set 13 validation: quick biology sanity suite.

Runs in <2s on a typical laptop.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


# Allow running as `python scripts/...py` from the repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _run_short(seed: int, dt: float):
    from brain_sim.config import load_default_config
    from brain_sim.simulation import SimulationWithAnalytics

    cfg = load_default_config()
    cfg.duration = 0.05
    cfg.neuron_scale = 0.02
    cfg.seed = seed
    cfg.dt = dt
    cfg.plasticity_enabled = False

    sim = SimulationWithAnalytics(
        dt=cfg.dt,
        duration=cfg.duration,
        seed=cfg.seed,
        neuron_scale=cfg.neuron_scale,
        plasticity_enabled=False,
        plasticity=cfg.plasticity,
        neuromod=cfg.neuromod,
        hpa=cfg.hpa,
        index=cfg.index,
        treatment=cfg.treatment,
        cell_types=cfg.cell_types,
        bg_mode=cfg.bg_mode,
        bg_ou=cfg.bg_ou,
        subtypes_cfg=cfg.subtypes,
        neuron_model=cfg.neuron_model,
        two_compartment=cfg.two_compartment,
        synapse_routing=cfg.synapse_routing,
        connectome_mode=cfg.connectome_mode,
        connectome_path=cfg.connectome_path,
        connectome_cfg=cfg.connectome,
        synapses_cfg=cfg.synapses,
        baseline_bias_exc=cfg.baseline_bias_exc,
        baseline_bias_inh=cfg.baseline_bias_inh,
        max_synapses_per_pre=6,
        max_post_samples=40,
    )
    sim.run(run_analytics=False)
    total_n = sum(int(ref.pop.count) for ref in sim.nodes.values())
    sp = np.asarray(sim.spikes, dtype=float) if sim.spikes else np.zeros((0, 2), dtype=float)
    mean_hz = float(sp.shape[0]) / max(1, total_n) / float(sim.duration)
    return sim, mean_hz, sp


def main() -> int:
    print("[Set 13] Biology sanity validation")

    sim1, hz2ms, sp2ms = _run_short(seed=7, dt=0.002)
    sim2, hz1ms, sp1ms = _run_short(seed=7, dt=0.001)

    print(f"Mean network firing: dt=2ms {hz2ms:.3f} Hz/neuron, dt=1ms {hz1ms:.3f} Hz/neuron")
    rel = abs(hz2ms - hz1ms) / max(hz2ms, hz1ms, 1e-9)
    print(f"dt sensitivity (relative): {rel:.3f}")

    simA, _, spA = _run_short(seed=202, dt=0.001)
    simB, _, spB = _run_short(seed=202, dt=0.001)
    same = (spA.shape == spB.shape) and np.allclose(spA, spB)
    print(f"Seed reproducibility (same seed): {same}")

    # Optional: show inhibitory routing bias if taxonomy enabled.
    inh_fracs = []
    for blk in getattr(sim1, "synapse_blocks", []):
        if getattr(blk.matrix, "is_inhibitory", False):
            inh_fracs.append(float(getattr(blk.matrix, "gaba_soma_frac", 0.0)))
    if inh_fracs:
        print(f"Example inhibitory block gaba_soma_frac: mean={np.mean(inh_fracs):.3f} (n={len(inh_fracs)})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
