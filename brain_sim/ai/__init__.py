"""AI Analyzer public API.

This module exposes a single entry-point: :func:`analyze_run`.

Pipeline:
payload = build_ai_payload(...) -> run_gpt_analysis(...) -> write_ai_artifacts(...)
"""

from __future__ import annotations

from pathlib import Path

from .client import AIAnalyzerError, run_gpt_analysis
from .config import load_openai_config
from .report import write_ai_artifacts, write_local_ai_artifacts
from .summary import build_ai_payload


def analyze_run(run_dir: Path, deep_dive: bool) -> Path:
    """Analyze an existing run directory and write ai_report.md.

    Default behavior:
    - If OPENAI_API_KEY is set, call the API and write ai_summary.json / ai_report.md / ai_report.json.
    - If OPENAI_API_KEY is missing, generate a *local summary only* (no external call) and still write the
      same artifacts, so the GUI remains usable offline.

    Returns
    -------
    Path
        Path to ai_report.md written in the run directory.

    Raises
    ------
    AIAnalyzerError
        For user-facing failures unrelated to missing API keys.
    """

    run_dir = Path(run_dir)
    if not run_dir.exists() or not run_dir.is_dir():
        raise AIAnalyzerError(f"Run directory not found: {run_dir}")

    payload = build_ai_payload(run_dir, deep_dive=deep_dive)

    cfg = load_openai_config()
    if not cfg.api_key:
        paths = write_local_ai_artifacts(run_dir, payload=payload, reason="OPENAI_API_KEY is not set")
        return paths["ai_report.md"]

    try:
        result = run_gpt_analysis(payload, deep_dive=deep_dive)
    except AIAnalyzerError as e:
        # If the client reports missing key (e.g., env changed mid-run), fall back locally.
        msg = str(e)
        if "OPENAI_API_KEY" in msg or "API key" in msg:
            paths = write_local_ai_artifacts(run_dir, payload=payload, reason=msg)
            return paths["ai_report.md"]
        raise

    paths = write_ai_artifacts(run_dir, payload=payload, result=result)
    return paths["ai_report.md"]



__all__ = ["analyze_run", "AIAnalyzerError"]
