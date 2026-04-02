from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from brain_sim.io.safe_np import safe_npz_to_dict

from .orchestrator import run_analytics


def _load_json(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def _load_records(run_dir: Path) -> Dict[str, Any]:
    # Primary artifact is records.npz
    npz = run_dir / "records.npz"
    if npz.exists():
        d = safe_npz_to_dict(npz)
        # Convert numpy arrays to plain arrays for downstream
        return {k: np.asarray(v) for k, v in d.items()}
    # Fallback: analytics stage may pass directly; but CLI needs disk.
    raise FileNotFoundError(f"Missing records.npz in {run_dir}")


def _load_spikes(run_dir: Path) -> Any:
    p = run_dir / "spikes.npy"
    if not p.exists():
        return None
    # spikes are numeric; allow_pickle=False is default
    try:
        return np.load(p, allow_pickle=False)
    except Exception:
        return None


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Re-render analytics figures from a run folder.")
    ap.add_argument("run_dir", help="Path to a run directory (contains records.npz)")
    ap.add_argument(
        "--all",
        action="store_true",
        help="Ignore figure_recipes.json and run all known analyses with plotting enabled.",
    )
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir).resolve()
    out_log = run_dir / "render_log.txt"
    lines: List[str] = []

    try:
        records = _load_records(run_dir)
        spikes = _load_spikes(run_dir)
        config = {}
        recipes_p = run_dir / "figure_recipes.json"
        if args.all or not recipes_p.exists():
            analyses = None
            ctx = {"analysis_params": {}}
        else:
            recipes = _load_json(recipes_p).get("recipes", [])
            analyses = sorted({r.get("analysis") for r in recipes if isinstance(r, dict) and r.get("analysis")})
            # Use the last-seen params per analysis.
            params_by = {}
            for r in recipes:
                if not isinstance(r, dict):
                    continue
                a = r.get("analysis")
                if not a:
                    continue
                params_by[a] = dict(r.get("params") or {})
                # force plotting
                params_by[a]["plot"] = True
            ctx = {"analysis_params": params_by}

        lines.append(f"render_figures: run_dir={run_dir}")
        lines.append(f"analyses={analyses if analyses is not None else 'ALL'}")
        summary = run_analytics(run_dir, records, spikes, config, analyses=analyses, context=ctx)
        lines.append(f"ok={summary.ok}")
        for o in summary.analyses:
            lines.append(f"{o.name}: ok={o.ok} err={o.error or ''}")
        out_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return 0 if summary.ok else 2
    except Exception as e:
        lines.append(f"ERROR: {type(e).__name__}: {e}")
        out_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
