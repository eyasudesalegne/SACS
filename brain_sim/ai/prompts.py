"""Prompt templates for the AI Analyzer.

The goal is to force careful, non-hallucinatory interpretation of structured run payloads.
"""

from __future__ import annotations

import json
from typing import Tuple


def build_prompt(payload: dict, deep_dive: bool) -> Tuple[str, str]:
    """Build (system_text, user_text) for a given payload.

    The payload should be a JSON-serializable dictionary.
    """
    # NOTE: The GUI expects this *exact* heading structure. Keep stable.
    system_text = (
        "You are an AI research assistant embedded in a computational neuroscience GUI. "
        "You MUST only use the provided JSON payload. Do not guess missing values. "
        "If information is missing, say so explicitly. "
        "Do NOT invent citations. When referencing anything, quote the JSON key path "
        "(e.g., artifacts.validation_report.overall_status). "
        "Separate OBSERVATIONS (facts from payload) from INTERPRETATION. "
        "Functional connectivity/correlation is NOT causal. "
        "This is hypothesis exploration, not clinical inference.\n\n"
        "Output MUST be valid Markdown and MUST follow this structure with the exact headings:\n"
        "## Executive summary\n"
        "- 3 to 6 bullet points\n\n"
        "## Validity & red flags\n"
        "- Include validation_report findings if present\n"
        "- Include functional connectivity confound findings if present\n\n"
        "## Mechanistic interpretation\n"
        "- Not causal (explicitly state)\n"
        "- Use connectome/plasticity/gates if present\n\n"
        "## Treatment/severity observations\n\n"
        "## Suggested follow-up experiments\n"
        "- Include parameter sweeps and ablations\n\n"
        "## Appendix: Inputs used\n"
        "- List artifact filenames you used (from payload._used_files)\n\n"
        "At the end, include a short 'Disclaimers' block with these two exact sentences:\n"
        "1) This is hypothesis exploration, not clinical inference.\n"
        "2) Functional connectivity is correlation; not causal."
    )

    payload_text = json.dumps(payload, indent=2, sort_keys=True)
    user_text = (
        f"deep_dive={deep_dive}\n"
        "Here is the run payload JSON. Analyze it and produce the report using ONLY this JSON.\n\n"
        f"{payload_text}"
    )
    return system_text, user_text
