from __future__ import annotations

import argparse
import os
import json
from pathlib import Path

from .config import load_config
from .simulation import SimulationWithAnalytics
from .synapse_matrix import SynapseParams
from .reporting import compute_run_summary, write_run_summary, write_treatment_trace
from .validate_config import validate_run_config, compute_config_hash
from .units import UNITS_VERSION


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="brain-sim", description="Run brain-sim circuit simulations")
    p.add_argument("--allow-legacy-unsafe-load", action="store_true", help="Allow unsafe legacy numpy artifact loading (discouraged)")

    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="Run a simulation")
    run.add_argument("--config", type=str, default=None, help="Path to TOML/JSON/YAML config (or 'default')")
    run.add_argument("--out", type=str, default="runs/latest", help="Output directory")
    run.add_argument("--no-analytics", action="store_true", help="Skip analytics")

    # Lightweight overrides (useful in notebooks/CI)
    run.add_argument("--dt", type=float, default=None)
    run.add_argument("--duration", type=float, default=None)
    run.add_argument("--neuron-scale", type=float, default=None)
    run.add_argument("--seed", type=int, default=None)
    run.add_argument("--plasticity", type=int, default=None, help="1=on, 0=off")

    prof = sub.add_parser("profile", help="Profile a simulation run with cProfile")
    prof.add_argument("--config", type=str, default=None, help="Path to TOML/JSON/YAML config (or 'default')")
    prof.add_argument("--out", type=str, default="runs/profile", help="Output directory")
    prof.add_argument("--dt", type=float, default=None)
    prof.add_argument("--duration", type=float, default=None)
    prof.add_argument("--neuron-scale", type=float, default=None)
    prof.add_argument("--seed", type=int, default=None)
    prof.add_argument("--plasticity", type=int, default=None, help="1=on, 0=off")
    prof.add_argument("--sort", type=str, default="cumtime", help="pstats sort key (e.g., cumtime, tottime)")
    anim = sub.add_parser("animate", help="Export 3D time-series frames (optional GIF)")
    anim.add_argument("--config", type=str, default=None, help="Path to TOML/JSON/YAML config (or 'default')")
    anim.add_argument("--out", type=str, default="runs/animation", help="Output directory for frames")
    anim.add_argument("--frames", type=int, default=120, help="Number of frames to export")
    anim.add_argument("--every-steps", type=int, default=25, help="Simulation steps between frames")
    anim.add_argument("--node-metric", type=str, default="rate_ema_neuron", choices=["rate_ema", "rate_ema_neuron"])
    anim.add_argument("--edge-metric", type=str, default="delta", choices=["delta", "weight", "none"])
    anim.add_argument("--max-edges", type=int, default=3500)
    anim.add_argument("--gif", action="store_true", help="Also assemble a GIF (requires imageio)")

    prof.add_argument("--top", type=int, default=30, help="Number of rows in the printed report")

    return p.parse_args(argv)


def _apply_light_overrides_to_cfg(cfg, args: argparse.Namespace) -> None:
    """Apply CLI overrides to the loaded config so validation reflects the effective run."""
    if cfg is None:
        return
    if getattr(args, "dt", None) is not None:
        cfg.dt = float(args.dt)
    if getattr(args, "duration", None) is not None:
        cfg.duration = float(args.duration)
    if getattr(args, "neuron_scale", None) is not None:
        cfg.neuron_scale = float(args.neuron_scale)
    if getattr(args, "seed", None) is not None:
        cfg.seed = int(args.seed)
    if getattr(args, "plasticity", None) is not None:
        cfg.plasticity_enabled = bool(int(args.plasticity))


def _validate_or_exit(cfg) -> None:
    """Fail-fast validation for CLI entrypoints."""
    if cfg is None:
        return
    errors, warnings = validate_run_config(cfg)
    if warnings:
        print("CONFIG VALIDATION WARNINGS:")
        for w in warnings:
            print(f"  - {w}")
    if errors:
        print("CONFIG VALIDATION ERRORS:")
        for e in errors:
            print(f"  - {e}")
        raise SystemExit(2)


def _write_env_json(out_dir: str | Path, cfg, config_source: str | None) -> None:
    """Write lightweight run metadata (env.json) next to simulation outputs."""
    if cfg is None:
        return
    out = Path(out_dir)
    payload = {
        "units_version": UNITS_VERSION,
        "config_hash": compute_config_hash(cfg),
        "config_source": config_source or "",
    }
    (out / "env.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    if getattr(args, "allow_legacy_unsafe_load", False):
        os.environ["BRAIN_SIM_ALLOW_LEGACY_UNSAFE_LOAD"] = "1"

    if args.cmd == "run":
        cfg = None
        if args.config:
            cfg = load_config(args.config)
        _apply_light_overrides_to_cfg(cfg, args)
        _validate_or_exit(cfg)
        # defaults
        kwargs = dict(
            dt=getattr(cfg, "dt", 0.001) if cfg else 0.001,
            duration=getattr(cfg, "duration", 10.0) if cfg else 10.0,
            seed=getattr(cfg, "seed", 0) if cfg else 0,
            neuron_scale=getattr(cfg, "neuron_scale", 0.1) if cfg else 0.1,
            max_synapses_per_pre=getattr(cfg, "max_synapses_per_pre", 10) if cfg else 10,
            max_post_samples=getattr(cfg, "max_post_samples", 80) if cfg else 80,
            plasticity_enabled=getattr(cfg, "plasticity_enabled", True) if cfg else True,
            plasticity=getattr(cfg, "plasticity", None) if cfg else None,
            log_every_steps=getattr(cfg, "log_every_steps", 200) if cfg else 200,
            record_weights_every_steps=getattr(cfg, "record_weights_every_steps", 200) if cfg else 200,
            homeo_every_steps=getattr(cfg, "homeo_every_steps", 50) if cfg else 50,
            connectome_mode=getattr(cfg, "connectome_mode", "builtin_typed") if cfg else "builtin_typed",
            connectome_path=getattr(cfg, "connectome_path", None) if cfg else None,
            connectome_cfg=getattr(cfg, "connectome", None) if cfg else None,
            physiology_time_scale=getattr(cfg, "physiology_time_scale", 1.0) if cfg else 1.0,
            neuromod=getattr(cfg, "neuromod", None) if cfg else None,
            hpa=getattr(cfg, "hpa", None) if cfg else None,
            index=getattr(cfg, "index", None) if cfg else None,
            cell_types=getattr(cfg, "cell_types", None) if cfg else None,
            baseline_bias_exc=getattr(cfg, "baseline_bias_exc", 8.0) if cfg else 8.0,
            baseline_bias_inh=getattr(cfg, "baseline_bias_inh", 4.0) if cfg else 4.0,
            synapses_cfg=getattr(cfg, "synapses", None) if cfg else None,
            bg_mode=getattr(cfg, "bg_mode", "conductance_ou") if cfg else "conductance_ou",
            bg_ou=getattr(cfg, "bg_ou", None) if cfg else None,
            subtypes_cfg=getattr(cfg, "subtypes", None) if cfg else None,
            # Set 5: neuron model selection + routing
            neuron_model=getattr(cfg, "neuron_model", "izhikevich_1c") if cfg else "izhikevich_1c",
            two_compartment=getattr(cfg, "two_compartment", None) if cfg else None,
            synapse_routing=getattr(cfg, "synapse_routing", None) if cfg else None,
        )

        # overrides
        if args.dt is not None:
            kwargs["dt"] = float(args.dt)
        if args.duration is not None:
            kwargs["duration"] = float(args.duration)
        if args.neuron_scale is not None:
            kwargs["neuron_scale"] = float(args.neuron_scale)
        if args.seed is not None:
            kwargs["seed"] = int(args.seed)
        if args.plasticity is not None:
            kwargs["plasticity_enabled"] = bool(int(args.plasticity))

        # synapse params override
        sp = None
        if cfg and cfg.synapse_params:
            sp = SynapseParams(**{k: v for k, v in cfg.synapse_params.items() if hasattr(SynapseParams, k)})
        if sp is not None:
            kwargs["synapse_params"] = sp

        sim = SimulationWithAnalytics(**kwargs)
        # external drives override
        if cfg and cfg.external_drives:
            sim.external_inputs.update(cfg.external_drives)

        # Patient/severity mapping (CLI): apply if config provides a [patient] section or severity.
        if cfg and (getattr(cfg, "patient", None) or getattr(cfg, "severity", None) is not None):
            from .diagnostics import PatientProfile, calculate_gad_severity, set_simulation_parameters

            patient = getattr(cfg, "patient", None) or {}
            stress_level = float(patient.get("stress_level", patient.get("stress", 0.3)))
            cognitive_control = float(patient.get("cognitive_control", 0.5))

            profile = PatientProfile(
                baseline_anxiety=float(patient.get("baseline_anxiety", 0.3)),
                cortisol_sensitivity=float(patient.get("cortisol_sensitivity", 1.0)),
                sleep_deficit=float(patient.get("sleep_deficit", 0.0)),
                prior_trauma=float(patient.get("prior_trauma", 0.0)),
                medication=patient.get("medication", None),
            )

            sev = float(cfg.severity) if cfg.severity is not None else calculate_gad_severity(stress_level, profile, cognitive_control=cognitive_control)
            sim.patient_inputs = dict(patient)
            sim.severity = float(sev)
            set_simulation_parameters(sim, float(sev), sim.patient_inputs)


        res = sim.run(run_analytics=not args.no_analytics)
        out_dir = sim.save_run(args.out)
        _write_env_json(out_dir, cfg, args.config)

        # Backwards compatibility: still write analytics.json, but now via the
        # upgraded analytics IO helpers (also writes analytics_metrics.npz).
        try:
            from .analytics import run_all_analytics_result, save_analytics_outputs

            if not args.no_analytics:
                # Prefer the typed result object if the simulation produced it.
                ares = getattr(sim, "analytics_result_obj", None)
                if ares is None:
                    ares = run_all_analytics_result(sim)
                save_analytics_outputs(ares, out_dir)
            else:
                (Path(out_dir) / "analytics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        except Exception:
            # Never fail a run because analytics export failed.
            (Path(out_dir) / "analytics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

        # Write a structured run summary for downstream AI/LLM analysis.
        try:
            patient_inputs = None
            severity = None
            if cfg is not None:
                patient_inputs = getattr(cfg, "patient", None)
                severity = getattr(cfg, "severity", None)
            # Prefer values that were actually applied to the simulator.
            if getattr(sim, "patient_inputs", None) is not None:
                patient_inputs = sim.patient_inputs
            if getattr(sim, "severity", None) is not None:
                severity = sim.severity
            summary = compute_run_summary(sim, patient_inputs=patient_inputs, severity=severity)
            write_run_summary(out_dir, summary)

            # Set 12: treatment trace CSV
            try:
                tm = getattr(sim, "treatment_manager", None)
                trace = getattr(tm, "trace", None) if tm is not None else None
                write_treatment_trace(out_dir, trace_rows=trace)
            except Exception:
                # Non-fatal: run still succeeds.
                pass
            # Set 11: Always print the canonical non-clinical disclaimer in CLI output.
            try:
                from .diagnostics import NONCLINICAL_DISCLAIMER
                print(NONCLINICAL_DISCLAIMER)
            except Exception:
                pass
        except Exception as e:
            # Summary is helpful but not required for CLI success.
            (Path(out_dir) / "run_summary_error.txt").write_text(str(e), encoding="utf-8")

    if args.cmd == "animate":
        cfg = None
        if args.config:
            cfg = load_config(args.config)
        _validate_or_exit(cfg)

        kwargs = dict(
            dt=getattr(cfg, "dt", 0.001) if cfg else 0.001,
            duration=getattr(cfg, "duration", 10.0) if cfg else 10.0,
            seed=getattr(cfg, "seed", 0) if cfg else 0,
            neuron_scale=getattr(cfg, "neuron_scale", 0.1) if cfg else 0.1,
            max_synapses_per_pre=getattr(cfg, "max_synapses_per_pre", 10) if cfg else 10,
            max_post_samples=getattr(cfg, "max_post_samples", 80) if cfg else 80,
            plasticity_enabled=getattr(cfg, "plasticity_enabled", True) if cfg else True,
            plasticity=getattr(cfg, "plasticity", None) if cfg else None,
            log_every_steps=0,
            record_weights_every_steps=getattr(cfg, "record_weights_every_steps", 200) if cfg else 200,
            homeo_every_steps=getattr(cfg, "homeo_every_steps", 50) if cfg else 50,
            connectome_mode=getattr(cfg, "connectome_mode", "builtin_typed") if cfg else "builtin_typed",
            connectome_path=getattr(cfg, "connectome_path", None) if cfg else None,
            connectome_cfg=getattr(cfg, "connectome", None) if cfg else None,
            physiology_time_scale=getattr(cfg, "physiology_time_scale", 1.0) if cfg else 1.0,
            neuromod=getattr(cfg, "neuromod", None) if cfg else None,
            hpa=getattr(cfg, "hpa", None) if cfg else None,
            index=getattr(cfg, "index", None) if cfg else None,
            cell_types=getattr(cfg, "cell_types", None) if cfg else None,
            baseline_bias_exc=getattr(cfg, "baseline_bias_exc", 8.0) if cfg else 8.0,
            baseline_bias_inh=getattr(cfg, "baseline_bias_inh", 4.0) if cfg else 4.0,
            synapses_cfg=getattr(cfg, "synapses", None) if cfg else None,
            bg_mode=getattr(cfg, "bg_mode", "conductance_ou") if cfg else "conductance_ou",
            bg_ou=getattr(cfg, "bg_ou", None) if cfg else None,
            subtypes_cfg=getattr(cfg, "subtypes", None) if cfg else None,
            # Set 5: neuron model selection + routing
            neuron_model=getattr(cfg, "neuron_model", "izhikevich_1c") if cfg else "izhikevich_1c",
            two_compartment=getattr(cfg, "two_compartment", None) if cfg else None,
            synapse_routing=getattr(cfg, "synapse_routing", None) if cfg else None,
        )
        sp = None
        if cfg and cfg.synapse_params:
            sp = SynapseParams(**{k: v for k, v in cfg.synapse_params.items() if hasattr(SynapseParams, k)})
        if sp is not None:
            kwargs["synapse_params"] = sp

        sim = SimulationWithAnalytics(**kwargs)
        if cfg and cfg.external_drives:
            sim.external_inputs.update(cfg.external_drives)

        # Patient/severity mapping (CLI): apply if config provides a [patient] section or severity.
        if cfg and (getattr(cfg, "patient", None) or getattr(cfg, "severity", None) is not None):
            from .diagnostics import PatientProfile, calculate_gad_severity, set_simulation_parameters

            patient = getattr(cfg, "patient", None) or {}
            stress_level = float(patient.get("stress_level", patient.get("stress", 0.3)))
            cognitive_control = float(patient.get("cognitive_control", 0.5))

            profile = PatientProfile(
                baseline_anxiety=float(patient.get("baseline_anxiety", 0.3)),
                cortisol_sensitivity=float(patient.get("cortisol_sensitivity", 1.0)),
                sleep_deficit=float(patient.get("sleep_deficit", 0.0)),
                prior_trauma=float(patient.get("prior_trauma", 0.0)),
                medication=patient.get("medication", None),
            )

            sev = float(cfg.severity) if cfg.severity is not None else calculate_gad_severity(stress_level, profile, cognitive_control=cognitive_control)
            sim.patient_inputs = dict(patient)
            sim.severity = float(sev)
            set_simulation_parameters(sim, float(sev), sim.patient_inputs)


        from .network_viz import export_frames_over_time, VizOptions
        opts = VizOptions(
            node_metric=args.node_metric,
            edge_metric=args.edge_metric,
            max_edges=int(args.max_edges),
        )
        export_frames_over_time(
            sim,
            out_dir=args.out,
            every_steps=int(args.every_steps),
            n_frames=int(args.frames),
            options=opts,
            make_gif=bool(args.gif),
        )
        sim.save_run(Path(args.out) / "run")



    if args.cmd == "profile":
        import cProfile
        import io
        import pstats

        cfg = None
        if args.config:
            cfg = load_config(args.config)
        _apply_light_overrides_to_cfg(cfg, args)
        _validate_or_exit(cfg)

        kwargs = dict(
            dt=getattr(cfg, "dt", 0.001) if cfg else 0.001,
            duration=getattr(cfg, "duration", 2.0) if cfg else 2.0,
            seed=getattr(cfg, "seed", 0) if cfg else 0,
            neuron_scale=getattr(cfg, "neuron_scale", 0.05) if cfg else 0.05,
            max_synapses_per_pre=getattr(cfg, "max_synapses_per_pre", 8) if cfg else 8,
            max_post_samples=getattr(cfg, "max_post_samples", 60) if cfg else 60,
            plasticity_enabled=getattr(cfg, "plasticity_enabled", True) if cfg else True,
            plasticity=getattr(cfg, "plasticity", None) if cfg else None,
            log_every_steps=0,
            record_weights_every_steps=getattr(cfg, "record_weights_every_steps", 200) if cfg else 200,
            homeo_every_steps=getattr(cfg, "homeo_every_steps", 50) if cfg else 50,
            connectome_mode=getattr(cfg, "connectome_mode", "builtin_typed") if cfg else "builtin_typed",
            connectome_path=getattr(cfg, "connectome_path", None) if cfg else None,
            connectome_cfg=getattr(cfg, "connectome", None) if cfg else None,
            physiology_time_scale=getattr(cfg, "physiology_time_scale", 1.0) if cfg else 1.0,
            neuromod=getattr(cfg, "neuromod", None) if cfg else None,
            hpa=getattr(cfg, "hpa", None) if cfg else None,
            index=getattr(cfg, "index", None) if cfg else None,
            cell_types=getattr(cfg, "cell_types", None) if cfg else None,
            baseline_bias_exc=getattr(cfg, "baseline_bias_exc", 8.0) if cfg else 8.0,
            baseline_bias_inh=getattr(cfg, "baseline_bias_inh", 4.0) if cfg else 4.0,
            synapses_cfg=getattr(cfg, "synapses", None) if cfg else None,
            bg_mode=getattr(cfg, "bg_mode", "conductance_ou") if cfg else "conductance_ou",
            bg_ou=getattr(cfg, "bg_ou", None) if cfg else None,
            subtypes_cfg=getattr(cfg, "subtypes", None) if cfg else None,
            # Set 5: neuron model selection + routing
            neuron_model=getattr(cfg, "neuron_model", "izhikevich_1c") if cfg else "izhikevich_1c",
            two_compartment=getattr(cfg, "two_compartment", None) if cfg else None,
            synapse_routing=getattr(cfg, "synapse_routing", None) if cfg else None,
        )

        # overrides
        if args.dt is not None:
            kwargs["dt"] = float(args.dt)
        if args.duration is not None:
            kwargs["duration"] = float(args.duration)
        if args.neuron_scale is not None:
            kwargs["neuron_scale"] = float(args.neuron_scale)
        if args.seed is not None:
            kwargs["seed"] = int(args.seed)
        if args.plasticity is not None:
            kwargs["plasticity_enabled"] = bool(int(args.plasticity))

        sp = None
        if cfg and cfg.synapse_params:
            sp = SynapseParams(**{k: v for k, v in cfg.synapse_params.items() if hasattr(SynapseParams, k)})
        if sp is not None:
            kwargs["synapse_params"] = sp

        sim = SimulationWithAnalytics(**kwargs)
        if cfg and cfg.external_drives:
            sim.external_inputs.update(cfg.external_drives)

        # Patient/severity mapping (CLI): apply if config provides a [patient] section or severity.
        if cfg and (getattr(cfg, "patient", None) or getattr(cfg, "severity", None) is not None):
            from .diagnostics import PatientProfile, calculate_gad_severity, set_simulation_parameters

            patient = getattr(cfg, "patient", None) or {}
            stress_level = float(patient.get("stress_level", patient.get("stress", 0.3)))
            cognitive_control = float(patient.get("cognitive_control", 0.5))

            profile = PatientProfile(
                baseline_anxiety=float(patient.get("baseline_anxiety", 0.3)),
                cortisol_sensitivity=float(patient.get("cortisol_sensitivity", 1.0)),
                sleep_deficit=float(patient.get("sleep_deficit", 0.0)),
                prior_trauma=float(patient.get("prior_trauma", 0.0)),
                medication=patient.get("medication", None),
            )

            sev = float(cfg.severity) if cfg.severity is not None else calculate_gad_severity(stress_level, profile, cognitive_control=cognitive_control)
            sim.patient_inputs = dict(patient)
            sim.severity = float(sev)
            set_simulation_parameters(sim, float(sev), sim.patient_inputs)


        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)

        prof = cProfile.Profile()
        prof.enable()
        sim.run(run_analytics=False)
        prof.disable()

        pstats_path = out_dir / "profile.pstats"
        prof.dump_stats(str(pstats_path))

        s = io.StringIO()
        ps = pstats.Stats(prof, stream=s).strip_dirs().sort_stats(args.sort)
        ps.print_stats(int(args.top))
        report_txt = s.getvalue()
        (out_dir / "profile.txt").write_text(report_txt, encoding="utf-8")
        # also save run metrics
        sim.save_run(out_dir / "run")
        print(report_txt)


if __name__ == "__main__":  # pragma: no cover
    main()