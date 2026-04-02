from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _config_hash(payload: dict) -> str:
    return _sha256_bytes(json.dumps(payload, sort_keys=True, default=str).encode('utf-8'))[:16]


def _parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="brainsim-replicate",
        description="Run a deterministic minimal replication and write summary + figures.",
    )
    p.add_argument("--out", type=str, default="runs", help="Root output directory")
    p.add_argument("--seed", type=int, default=0, help="Seed for determinism")
    p.add_argument("--smoke", action="store_true", help="Faster replication (CI)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse(argv)

    from matplotlib import pyplot as plt

    # Ensure deterministic, headless backend.
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
    except Exception:
        pass

    from .simulation import SimulationWithAnalytics
    from .data_paths import get_data_path

    duration = 2.0 if args.smoke else 8.0
    dt = 0.002 if args.smoke else 0.001
    neuron_scale = 0.05 if args.smoke else 0.1

    cfg = {
        "duration": float(duration),
        "dt": float(dt),
        "seed": int(args.seed),
        "neuron_scale": float(neuron_scale),
        "connectome": "example_data/connectome_tiny.json",
        "connectome_mode": "file",
        "plasticity_enabled": False if args.smoke else True,
    }

    run_root = Path(args.out).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    run_dir = run_root / f"replication_{_config_hash(cfg)}"
    run_dir.mkdir(parents=True, exist_ok=True)

    sim = SimulationWithAnalytics(
        duration=cfg["duration"],
        dt=cfg["dt"],
        seed=cfg["seed"],
        neuron_scale=cfg["neuron_scale"],
        connectome_mode="file",
        connectome_path=str(get_data_path("example_data/connectome_tiny.json")),
        plasticity_enabled=bool(cfg["plasticity_enabled"]),
        log_every_steps=200,
        record_weights_every_steps=200,
    )

    sim.run(run_analytics=True)
    sim.save_run(run_dir)

    # Summary: deterministic content only (no timestamps).
    summary = {
        "schema_version": 1,
        "config": cfg,
        "config_hash": _config_hash(cfg),
        "metrics_keys": sorted([str(k) for k in getattr(sim, "metrics", {}).keys()]),
    }
    # Add a few stable summary stats if present.
    try:
        import numpy as np

        for k in ("anxiety_index", "amyg_rate_hz", "pfc_rate_hz"):
            v = getattr(sim, "records", {}).get(k)
            if v is None:
                continue
            arr = np.asarray(v, dtype=float)
            if arr.size:
                summary[f"{k}_mean"] = float(np.mean(arr))
                summary[f"{k}_final"] = float(arr[-1])
    except Exception:
        pass

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    # Replication manifest (deterministic content only)
    manifest = {
        "schema_version": 1,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    try:
        import numpy as np

        manifest["numpy"] = getattr(np, "__version__", "")
    except Exception:
        pass
    try:
        import matplotlib

        manifest["matplotlib"] = getattr(matplotlib, "__version__", "")
    except Exception:
        pass

    (run_dir / "replication_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    # Figures
    figs = run_dir / "figures"
    figs.mkdir(exist_ok=True)

    import numpy as np

    t = np.asarray(getattr(sim, "records", {}).get("t", []), dtype=float)

    def _plot_ts(key: str, title: str, fname: str) -> None:
        y = np.asarray(getattr(sim, "records", {}).get(key, []), dtype=float)
        plt.figure()
        if t.size and y.size and t.size == y.size:
            plt.plot(t, y)
        else:
            plt.plot(y)
        plt.title(title)
        plt.xlabel("t (s)")
        plt.ylabel(f"{key} (arb.)")
        outp = figs / fname
        plt.savefig(outp, dpi=140)
        plt.close()

    _plot_ts("anxiety_index", "Anxiety index (heuristic; unitless)", "timeseries_anxiety_index.png")
    _plot_ts("amyg_rate_hz", "Amygdala rate proxy", "timeseries_amyg_rate.png")

    # Connectivity proxy: use functional_connectivity.json if present.
    fc_json = run_dir / "functional_connectivity.json"
    plt.figure()
    if fc_json.exists():
        obj = json.loads(fc_json.read_text(encoding="utf-8"))
        M = obj.get("fc_matrix", [])
        if isinstance(M, list) and M and isinstance(M[0], list):
            arr = np.asarray(M, dtype=float)
            plt.imshow(arr)
            plt.title("Functional connectivity (correlation)")
            plt.colorbar()
    plt.tight_layout()
    plt.savefig(figs / "connectivity_proxy.png", dpi=140)
    plt.close()

    # Print location
    print(str(run_dir))


if __name__ == "__main__":
    main()
