"""Profile simulation hotspots with cProfile.

Usage
-----
python scripts/profile_hotspots.py --duration 2.0 --dt 0.001 --neuron-scale 0.05 --seed 0 --out runs/profile

This writes:
- <out>/profile.pstats (binary cProfile stats)
- <out>/profile.txt    (human-readable top table)
- <out>/run/           (metrics + spikes)
"""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import sys
from pathlib import Path

# Allow running from a source checkout without installation
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain_sim.simulation import SimulationWithAnalytics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Profile brain-sim simulation hotspots")
    p.add_argument("--out", type=str, default="runs/profile", help="Output directory")
    p.add_argument("--dt", type=float, default=0.001)
    p.add_argument("--duration", type=float, default=2.0)
    p.add_argument("--neuron-scale", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plasticity", type=int, default=1, help="1=on, 0=off")
    p.add_argument("--sort", type=str, default="cumtime")
    p.add_argument("--top", type=int, default=40)
    p.add_argument("--max-synapses-per-pre", type=int, default=8)
    p.add_argument("--max-post-samples", type=int, default=60)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sim = SimulationWithAnalytics(
        dt=float(args.dt),
        duration=float(args.duration),
        seed=int(args.seed),
        neuron_scale=float(args.neuron_scale),
        max_synapses_per_pre=int(args.max_synapses_per_pre),
        max_post_samples=int(args.max_post_samples),
        plasticity_enabled=bool(int(args.plasticity)),
        log_every_steps=0,
        record_weights_every_steps=200,
        homeo_every_steps=50,
    )

    prof = cProfile.Profile()
    prof.enable()
    sim.run(run_analytics=False)
    prof.disable()

    pstats_path = out / "profile.pstats"
    prof.dump_stats(str(pstats_path))

    s = io.StringIO()
    ps = pstats.Stats(prof, stream=s).strip_dirs().sort_stats(args.sort)
    ps.print_stats(int(args.top))
    report = s.getvalue()
    (out / "profile.txt").write_text(report, encoding="utf-8")

    sim.save_run(out / "run")

    print(report)
    print(f"\nSaved: {pstats_path}")


if __name__ == "__main__":
    main()
