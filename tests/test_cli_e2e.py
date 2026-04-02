import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def test_cli_run_smoke_default_config():
    # End-to-end smoke test: ensures CLI + config import + packaged default config work.
    with TemporaryDirectory() as td:
        out_dir = Path(td) / "run"
        cmd = [
            sys.executable,
            "-m",
            "brain_sim.cli",
            "run",
            "--config",
            "default",
            "--no-analytics",
            "--duration",
            "0.05",
            "--neuron-scale",
            "0.02",
            "--out",
            str(out_dir),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert (out_dir / "metrics.npz").exists()
        assert (out_dir / "run_summary.json").exists() or (out_dir / "run_summary_error.txt").exists()
