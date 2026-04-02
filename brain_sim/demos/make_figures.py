from __future__ import annotations

import argparse
from pathlib import Path

from ._util import ensure_dir, now_utc
from .figure1_baseline import run as fig1
from .figure2_severity_sweep import run as fig2
from .figure3_treatment_dose_response import run as fig3


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Generate Figures 1–3 headlessly")
    p.add_argument("--out", type=str, default="outputs", help="Output directory")
    args = p.parse_args(argv)

    out_root = ensure_dir(Path(args.out).resolve())
    runs_root = ensure_dir(out_root / "runs")

    results = {
        "schema_version": 1,
        "created_utc": now_utc(),
        "fig1": fig1(runs_root),
        "fig2": fig2(runs_root),
        "fig3": fig3(runs_root),
    }

    fig_dir = ensure_dir(out_root / "figures")
    readme = fig_dir / "README.md"
    readme.write_text(
        "# Figure replication\n\n"
        "Run:\n\n"
        "```bash\npython -m brain_sim.demos.make_figures --out outputs\n```\n\n"
        "Outputs:\n\n"
        "- figure1_baseline.png\n"
        "- figure2_severity_sweep.png\n"
        "- figure3_treatment_dose_response.png\n\n"
        "All figures are schematic outputs intended for hypothesis exploration, not clinical inference.\n",
        encoding="utf-8",
    )

    (out_root / "figure_manifest.json").write_text(__import__("json").dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote figures to: {fig_dir}")


if __name__ == "__main__":
    main()
