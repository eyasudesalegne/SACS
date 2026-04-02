from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np


def test_replay_cli_generates_outputs(tmp_path: Path) -> None:
    # Create a tiny synthetic run folder.
    run_dir = tmp_path / "run_synth"
    run_dir.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0, 10, 200)
    np.savez(
        run_dir / "records.npz",
        t=t,
        anxiety_index=np.sin(t) * 0.1 + 0.5,
        amy_rate_hz=np.clip(5 + 0.5 * np.sin(t), 0, None),
        pfc_rate_hz=np.clip(7 + 0.3 * np.cos(t), 0, None),
    )

    # Call the module entrypoint.
    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)

    cp = subprocess.run(
        [sys.executable, "-m", "brain_sim.replay", str(run_dir)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )

    # The CLI prints the output directory.
    out_dir = Path(cp.stdout.strip())
    assert out_dir.exists()
    assert (out_dir / "overview_timeseries.png").exists()
    assert (out_dir / "replay_meta.json").exists()
