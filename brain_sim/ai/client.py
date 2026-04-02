"""OpenAI API client for Reports.

Implements the OpenAI Responses API via direct HTTPS requests.
This avoids requiring a specific version of the OpenAI Python SDK.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict

import requests

from .config import load_openai_config
from .prompts import build_prompt


class AIAnalyzerError(RuntimeError):
    """Raised for user-facing Reports failures."""


def _extract_output_text(resp_json: dict) -> str:
    """Best-effort extraction of text from Responses API JSON."""
    # Preferred: response.output_text (some SDKs)
    if isinstance(resp_json.get("output_text"), str):
        return resp_json["output_text"]

    # Responses API: "output" is a list of items, each has content list
    out = resp_json.get("output")
    if isinstance(out, list):
        texts: list[str] = []
        for item in out:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if isinstance(content, list):
                for c in content:
                    if isinstance(c, dict) and c.get("type") == "output_text":
                        t = c.get("text")
                        if isinstance(t, str):
                            texts.append(t)
                    elif isinstance(c, dict) and c.get("type") == "text":
                        t = c.get("text")
                        if isinstance(t, str):
                            texts.append(t)
        if texts:
            return "\n".join(texts).strip()

    # Fallback: try common fields
    for k in ("text", "content", "message"):
        v = resp_json.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()

    return ""


def run_gpt_analysis(payload: dict, deep_dive: bool) -> Dict[str, Any]:
    """Call OpenAI Responses API and return a structured result dict.

    Returns:
      {
        "model": str,
        "input_chars": int,
        "output_text": str,
        "usage": dict,
        "warnings": [str, ...]
      }

    Raises AIAnalyzerError with user-friendly message on failure.
    """

    cfg = load_openai_config()
    if not cfg.api_key or not cfg.api_key.strip():
        raise AIAnalyzerError(
            "OPENAI_API_KEY is not set. Set it in your environment to enable AI analysis. "
            "Example (Windows PowerShell): $env:OPENAI_API_KEY='...'; then restart the app."
        )

    system_text, user_text = build_prompt(payload, deep_dive)

    # Build Responses API request
    url = "https://api.openai.com/v1/responses"
    headers = {
        "Authorization": f"Bearer {cfg.api_key}",
        "Content-Type": "application/json",
    }

    # Input can be a list of messages with typed content
    body = {
        "model": cfg.model,
        "input": [
            {
                "role": "system",
                "content": [{"type": "input_text", "text": system_text}],
            },
            {
                "role": "user",
                "content": [{"type": "input_text", "text": user_text}],
            },
        ],
        "max_output_tokens": cfg.max_output_tokens,
        "temperature": 0.2,
    }

    warnings: list[str] = []
    input_chars = len(system_text) + len(user_text)

    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            resp = requests.post(
                url,
                headers=headers,
                data=json.dumps(body),
                timeout=cfg.timeout_s,
            )
            if resp.status_code == 401:
                raise AIAnalyzerError(
                    "Authentication failed (401). Check that OPENAI_API_KEY is correct."
                )
            if resp.status_code == 429:
                # rate limit — retry with backoff
                warnings.append("Rate limited by OpenAI (429). Retrying...")
                raise requests.HTTPError("429 rate limited")
            if resp.status_code >= 400:
                # include short body snippet
                snippet = (resp.text or "").strip()
                if len(snippet) > 500:
                    snippet = snippet[:500] + "…"
                raise AIAnalyzerError(
                    f"OpenAI request failed (HTTP {resp.status_code}). {snippet}"
                )

            resp_json = resp.json()
            output_text = _extract_output_text(resp_json)
            usage = resp_json.get("usage", {}) if isinstance(resp_json.get("usage"), dict) else {}

            if not output_text:
                warnings.append("OpenAI response contained no extractable text.")

            return {
                "model": cfg.model,
                "input_chars": input_chars,
                "output_text": output_text,
                "usage": usage,
                "warnings": warnings,
            }

        except AIAnalyzerError:
            # do not retry AIAnalyzerError except for rate limiting handled above
            raise
        except Exception as e:
            last_err = e
            # Exponential backoff
            if attempt < 3:
                sleep_s = min(8.0, 0.8 * (2 ** (attempt - 1)))
                time.sleep(sleep_s)
                continue

    raise AIAnalyzerError(
        "Failed to contact OpenAI after multiple attempts. "
        "Check your internet connection, firewall/proxy settings, and try again. "
        f"Last error: {type(last_err).__name__}: {last_err}"
    )
