"""Report writing and best-effort parsing for the AI Analyzer.

This module persists:
- ai_summary.json: exact payload sent
- ai_report.md: human-readable report
- ai_report.json: best-effort structured parse (sections, bullets, warnings)

The GUI expects the markdown report to contain the standard headings.
We *ask* the model to follow the structure (see prompts.py) and we
post-process to ensure required disclaimers are present.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


DISCLAIMER_1 = "This is hypothesis exploration, not clinical inference."
DISCLAIMER_2 = "Functional connectivity is correlation; not causal."


def write_ai_artifacts(run_dir: Path, payload: dict, result: dict) -> Dict[str, Path]:
    """Write AI analyzer artifacts into run_dir.

    Parameters
    ----------
    run_dir:
        Run folder.
    payload:
        Exact JSON payload that was sent to the model.
    result:
        Dict returned by client.run_gpt_analysis.

    Returns
    -------
    dict
        Paths keyed by artifact name.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1) Persist exact payload
    p_summary = run_dir / "ai_summary.json"
    p_summary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    # 2) Build markdown
    model = str(result.get("model", ""))
    out_text = str(result.get("output_text", "") or "").strip()
    md = _normalize_markdown_report(out_text)
    header = (
        "# Analysis Report\n\n"
        f"**Model:** {model}\n\n"
        f"**Generated:** {_now_utc_iso()}\n\n"
        "---\n\n"
    )
    p_md = run_dir / "ai_report.md"
    p_md.write_text(header + md + "\n", encoding="utf-8")

    # 3) Best-effort structured parse
    structured = parse_ai_report_markdown(p_md.read_text(encoding="utf-8"))
    structured["model"] = model
    structured["usage"] = result.get("usage")

    # Attach warnings (payload truncations + client warnings)
    warnings: List[str] = []
    if isinstance(payload.get("_truncation_warnings"), list):
        warnings.extend([str(x) for x in payload.get("_truncation_warnings", [])])
    if isinstance(result.get("warnings"), list):
        warnings.extend([str(x) for x in result.get("warnings", [])])
    structured["warnings"] = warnings

    # Preserve inputs used (payload)
    used_files = payload.get("_used_files")
    if isinstance(used_files, list):
        structured["inputs_used"] = [str(x) for x in used_files]

    p_json = run_dir / "ai_report.json"
    p_json.write_text(json.dumps(structured, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "ai_summary.json": p_summary,
        "ai_report.md": p_md,
        "ai_report.json": p_json,
    }




def write_local_ai_artifacts(run_dir: Path, payload: dict, *, reason: str = "OPENAI_API_KEY is not set") -> Dict[str, Path]:
    """Write local-only AI artifacts without calling GPT.

    This is used as a zero-API fallback when an API key is missing, or when the user
    explicitly requests a local summary. It writes:
    - ai_summary.json (payload)
    - ai_report.md (template populated with payload highlights)
    - ai_report.json (structured parse)
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    p_summary = run_dir / "ai_summary.json"
    p_summary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    md = _local_template_markdown(payload, reason=reason)
    header = (
        "# Run Summary (Local)\n\n"
        f"**Generated:** {_now_utc_iso()}\n\n"
        f"**Mode:** Local summary\n\n"
        f"**Note:** {reason}. No external API call was made.\n\n"
        "---\n\n"
    )
    p_md = run_dir / "ai_report.md"
    p_md.write_text(header + md + "\n", encoding="utf-8")

    structured = parse_ai_report_markdown(p_md.read_text(encoding="utf-8"))
    structured["model"] = "local-summary-no-gpt"
    structured["usage"] = None
    warnings: List[str] = []
    if isinstance(payload.get("_truncation_warnings"), list):
        warnings.extend([str(x) for x in payload.get("_truncation_warnings", [])])
    warnings.append(str(reason))
    structured["warnings"] = warnings
    used_files = payload.get("_used_files")
    if isinstance(used_files, list):
        structured["inputs_used"] = [str(x) for x in used_files]

    p_json = run_dir / "ai_report.json"
    p_json.write_text(json.dumps(structured, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "ai_summary.json": p_summary,
        "ai_report.md": p_md,
        "ai_report.json": p_json,
    }


def _local_template_markdown(payload: dict, *, reason: str) -> str:
    """Generate a deterministic local report template using the payload."""
    # Pull a few helpful bits if available
    validation = payload.get("validation") or {}
    fc = payload.get("functional_connectivity") or {}
    key_metrics = payload.get("key_metrics") or {}
    cfg = payload.get("config") or {}

    exec_lines: List[str] = []
    if isinstance(validation, dict) and validation:
        status = validation.get("overall_status") or validation.get("status")
        if status:
            exec_lines.append(f"- Validation status: **{status}**.")
    if isinstance(key_metrics, dict) and key_metrics:
        if "anxiety_index" in key_metrics:
            ai = key_metrics.get("anxiety_index") or {}
            if isinstance(ai, dict) and "start" in ai and "end" in ai:
                exec_lines.append(f"- Anxiety index changed from **{ai.get('start')}** to **{ai.get('end')}** (summary only).")
    if not exec_lines:
        exec_lines = ["- Local summary generated. Configure an API key to enable model-based reports."]

    # Validity section: cite validation + FC confounds if present
    validity_lines: List[str] = []
    if isinstance(validation, dict) and validation:
        checks = validation.get("checks")
        if isinstance(checks, list) and checks:
            fails = [c for c in checks if str(c.get("status", "")).upper() == "FAIL"]
            warns = [c for c in checks if str(c.get("status", "")).upper() in ("WARN", "WARNING")]
            if fails:
                validity_lines.append(f"- Validation FAIL checks: {len(fails)} (see validation_report.json).")
            if warns:
                validity_lines.append(f"- Validation WARN checks: {len(warns)} (see validation_report.json).")
    conf = None
    if isinstance(fc, dict):
        conf = fc.get("confounds") or fc.get("confound_report")
    if isinstance(conf, dict) and conf:
        validity_lines.append("- FC confounds were computed (see functional_connectivity.json meta/confounds).")
    if not validity_lines:
        validity_lines = ["- No validation/confound details available in payload."]

    # Mechanistic placeholder
    mech_lines = [
        "- Mechanistic interpretation requires the optional model-based report. This local template avoids speculation.",
        "- Functional connectivity is correlation; not causal.",
    ]

    # Treatment/severity placeholder
    treat_lines = []
    sev = cfg.get("severity") if isinstance(cfg, dict) else None
    trt = cfg.get("treatment") if isinstance(cfg, dict) else None
    if sev is not None or trt:
        treat_lines.append(f"- Recorded severity: {sev!r}, treatment: {trt!r} (from config summary)." )
    else:
        treat_lines.append("- No treatment/severity information found in payload.")
    follow_lines = [
        "- Run a parameter sweep over severity and treatment intensity.",
        "- Perform ablations: disable one pathway/edge group at a time and re-run.",
        "- Repeat with multiple seeds to check robustness.",
    ]

    used = payload.get("_used_files") or []
    if not isinstance(used, list):
        used = []
    used_lines = [f"- {x}" for x in used] if used else ["- (None detected)"]

    md = (
        "## Executive summary\n" +
        "\n".join(exec_lines) + "\n\n" +
        "## Validity & red flags\n" +
        "\n".join(validity_lines) + "\n\n" +
        "## Mechanistic interpretation\n" +
        "\n".join(mech_lines) + "\n\n" +
        "## Treatment/severity observations\n" +
        "\n".join(treat_lines) + "\n\n" +
        "## Suggested follow-up experiments\n" +
        "\n".join(follow_lines) + "\n\n" +
        "## Appendix: Inputs used\n" +
        "\n".join(used_lines) + "\n\n" +
        "## Disclaimers\n" +
        f"{DISCLAIMER_1}\n\n{DISCLAIMER_2}\n"
    )
    return md
def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_markdown_report(model_output_md: str) -> str:
    """Ensure required disclaimers exist and section headings are present.

    We do not attempt to perfectly restructure the model output; we only ensure:
    - the two required disclaimer sentences appear
    - if headings are missing, we wrap content into the expected structure
    """
    text = (model_output_md or "").strip()

    # If the model forgot headings entirely, wrap with a minimal template.
    has_any_heading = bool(re.search(r"^##\s+", text, flags=re.MULTILINE))
    if not has_any_heading:
        text = (
            "## Executive summary\n" + "- (Model did not follow the required structure; raw output below.)\n\n" +
            "## Validity & red flags\n\n" +
            "## Mechanistic interpretation\n\n" +
            "## Treatment/severity observations\n\n" +
            "## Suggested follow-up experiments\n\n" +
            "## Appendix: Inputs used\n\n" +
            "### Raw model output\n\n" + text + "\n"
        )

    # Ensure disclaimers exist (exact sentences)
    if DISCLAIMER_1 not in text:
        text += "\n\n## Disclaimers\n" + DISCLAIMER_1 + "\n" + DISCLAIMER_2 + "\n"
    elif DISCLAIMER_2 not in text:
        # Add missing second disclaimer in-place or at end
        if "## Disclaimers" in text:
            text += "\n" + DISCLAIMER_2 + "\n"
        else:
            text += "\n\n## Disclaimers\n" + DISCLAIMER_2 + "\n"

    return text.strip() + "\n"


def parse_ai_report_markdown(markdown_text: str) -> Dict[str, Any]:
    """Best-effort parse into sections and bullets.

    Output schema:
    {
      "sections": {"Executive summary": {"bullets": [...], "text": "..."}, ...},
      "disclaimers": [...]
    }
    """
    md = markdown_text or ""
    sections: Dict[str, Dict[str, Any]] = {}

    # Split by H2 headings
    parts = re.split(r"^##\s+(.+?)\s*$", md, flags=re.MULTILINE)
    # parts = [preamble, heading1, body1, heading2, body2, ...]
    preamble = parts[0].strip() if parts else ""
    if preamble:
        sections["Preamble"] = {"text": preamble, "bullets": []}

    for i in range(1, len(parts), 2):
        heading = parts[i].strip()
        body = parts[i + 1] if i + 1 < len(parts) else ""
        bullets = _extract_bullets(body)
        sections[heading] = {"text": body.strip(), "bullets": bullets}

    disclaimers: List[str] = []
    if DISCLAIMER_1 in md:
        disclaimers.append(DISCLAIMER_1)
    if DISCLAIMER_2 in md:
        disclaimers.append(DISCLAIMER_2)

    return {"sections": sections, "disclaimers": disclaimers}


def _extract_bullets(text: str) -> List[str]:
    bullets: List[str] = []
    for line in (text or "").splitlines():
        m = re.match(r"^\s*[-*]\s+(.*)$", line)
        if m:
            b = m.group(1).strip()
            if b:
                bullets.append(b)
    return bullets
