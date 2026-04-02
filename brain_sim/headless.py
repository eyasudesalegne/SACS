from __future__ import annotations

import argparse
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def _parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="brainsim-headless",
        description="Run a minimal headless simulation and write a standard run folder",
    )
    p.add_argument("--out", type=str, default=None, help="Output directory to create run folder in")
    p.add_argument("--example", action="store_true", help="Use the bundled example dataset")
    p.add_argument("--smoke", action="store_true", help="Extra-fast CI smoke run")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse(argv)

    from .simulation import SimulationWithAnalytics

    duration = 1.0 if args.smoke else 5.0
    dt = 0.002 if args.smoke else 0.001
    neuron_scale = 0.05 if args.smoke else 0.1

    sim_kwargs = dict(
        duration=float(duration),
        dt=float(dt),
        seed=int(args.seed),
        neuron_scale=float(neuron_scale),
        log_every_steps=200,
        record_weights_every_steps=200,
        plasticity_enabled=not args.smoke,
        connectome_mode="builtin_typed",
    )

    if args.example:
        from .data_paths import get_data_path

        sim_kwargs.update(
            dict(
                connectome_mode="file",
                connectome_path=str(get_data_path("example_data/connectome_tiny.json")),
            )
        )

    sim = SimulationWithAnalytics(**sim_kwargs)
    sim.run(run_analytics=True)

    if args.out:
        out_root = Path(args.out)
        out_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_dir = out_root / f"run_headless_{stamp}"
        run_dir.mkdir(parents=True, exist_ok=True)
        sim.save_run(run_dir)
    else:
        tmp = Path(tempfile.mkdtemp(prefix="brain_sim_run_"))
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_dir = tmp / f"run_headless_{stamp}"
        run_dir.mkdir(parents=True, exist_ok=True)
        sim.save_run(run_dir)

    print(str(run_dir))


if __name__ == "__main__":
    main()
