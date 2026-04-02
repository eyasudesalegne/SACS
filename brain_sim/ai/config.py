"""AI Analyzer configuration.

Configuration priority (highest -> lowest):
1) User settings file (saved from GUI; recommended for packaged .exe)
2) Environment variables (OPENAI_API_KEY, OPENAI_MODEL, ...)
3) Built-in defaults

Settings file location:
- Windows: %APPDATA%\GAD-Sim\settings.json  (preferred)
- Fallback: ~/.gad-sim/settings.json

The settings file schema is:

{
  "openai": {
    "api_key": "...",
    "model": "gpt-4.1-mini",
    "timeout_s": 60,
    "max_output_tokens": 1200
  }
}

We intentionally avoid writing the API key into run folders or reports.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict


DEFAULT_MODEL = "gpt-4.1-mini"
DEFAULT_TIMEOUT_S = 60
DEFAULT_MAX_OUTPUT_TOKENS = 1200

APP_DIR_NAME = "GAD-Sim"
SETTINGS_FILE_NAME = "settings.json"


class AIConfigError(RuntimeError):
    """Raised when AI config cannot be loaded/saved safely."""


@dataclass(frozen=True)
class OpenAIConfig:
    api_key: str | None
    model: str
    timeout_s: float
    max_output_tokens: int


def get_settings_path() -> Path:
    """Return the per-user settings.json path (for packaged .exe friendliness)."""
    appdata = os.getenv("APPDATA") or os.getenv("LOCALAPPDATA")
    if appdata:
        base = Path(appdata)
        return (base / APP_DIR_NAME / SETTINGS_FILE_NAME)
    # Cross-platform fallback
    return (Path.home() / ".gad-sim" / SETTINGS_FILE_NAME)


def _read_settings_file(path: Path) -> Dict[str, Any]:
    try:
        if not path.exists():
            return {}
        txt = path.read_text(encoding="utf-8")
        if not txt.strip():
            return {}
        return json.loads(txt)
    except Exception:  # noqa: BLE001
        return {}


def _write_settings_file(path: Path, data: Dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(path)
    except Exception as e:  # noqa: BLE001
        raise AIConfigError(f"Failed to save AI settings to {path}: {e}") from e


def load_openai_settings_file() -> Dict[str, Any]:
    """Load the raw settings dict from the user settings file."""
    return _read_settings_file(get_settings_path())


def save_openai_settings_file(*, api_key: str | None, model: str, timeout_s: float, max_output_tokens: int) -> Path:
    """Persist OpenAI settings into the user settings file and return its path."""
    path = get_settings_path()
    root = _read_settings_file(path)
    root = dict(root) if isinstance(root, dict) else {}
    root_openai = dict(root.get("openai") or {})
    if api_key is None or str(api_key).strip() == "":
        root_openai.pop("api_key", None)
    else:
        root_openai["api_key"] = str(api_key).strip()
    root_openai["model"] = str(model or DEFAULT_MODEL).strip()
    root_openai["timeout_s"] = float(timeout_s) if float(timeout_s) > 0 else float(DEFAULT_TIMEOUT_S)
    mot = int(max_output_tokens) if int(max_output_tokens) > 0 else int(DEFAULT_MAX_OUTPUT_TOKENS)
    root_openai["max_output_tokens"] = mot
    root["openai"] = root_openai
    _write_settings_file(path, root)
    return path


def _get_int_env(name: str, default: int) -> int:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    try:
        return int(val)
    except Exception:  # noqa: BLE001
        return default


def _get_float_env(name: str, default: float) -> float:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    try:
        return float(val)
    except Exception:  # noqa: BLE001
        return default


def load_openai_config() -> OpenAIConfig:
    """Load OpenAI configuration (settings file -> env -> defaults)."""
    settings = load_openai_settings_file()
    openai = settings.get("openai") if isinstance(settings, dict) else None
    openai = openai if isinstance(openai, dict) else {}

    api_key = (openai.get("api_key") or "").strip() or None
    model = (openai.get("model") or "").strip() or None
    timeout_s = openai.get("timeout_s")
    max_output_tokens = openai.get("max_output_tokens")

    # Env overrides if settings not set (lower priority than file)
    if api_key is None:
        api_key = os.getenv("OPENAI_API_KEY")
    if not model:
        model = os.getenv("OPENAI_MODEL", DEFAULT_MODEL)

    try:
        timeout_s = float(timeout_s) if timeout_s is not None else _get_float_env("OPENAI_TIMEOUT_S", float(DEFAULT_TIMEOUT_S))
    except Exception:  # noqa: BLE001
        timeout_s = _get_float_env("OPENAI_TIMEOUT_S", float(DEFAULT_TIMEOUT_S))

    try:
        max_output_tokens = int(max_output_tokens) if max_output_tokens is not None else _get_int_env("OPENAI_MAX_OUTPUT_TOKENS", DEFAULT_MAX_OUTPUT_TOKENS)
    except Exception:  # noqa: BLE001
        max_output_tokens = _get_int_env("OPENAI_MAX_OUTPUT_TOKENS", DEFAULT_MAX_OUTPUT_TOKENS)

    # Clamp to sane ranges
    if timeout_s <= 0:
        timeout_s = float(DEFAULT_TIMEOUT_S)
    if max_output_tokens <= 0:
        max_output_tokens = int(DEFAULT_MAX_OUTPUT_TOKENS)

    return OpenAIConfig(
        api_key=api_key,
        model=str(model or DEFAULT_MODEL),
        timeout_s=float(timeout_s),
        max_output_tokens=int(max_output_tokens),
    )
