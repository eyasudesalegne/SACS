"""Config-driven analytics.

The config format is TOML by default (stdlib `tomllib` in Python 3.11+).

Expected schema (example)::

    [analytics]
    metrics = [
      "simple_firing_rates",
      "intermediate_fano_factor",
    ]

    [analytics.params.intermediate_fano_factor]
    bin_s = 0.025
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence


@dataclass(frozen=True)
class AnalyticsConfig:
    """Configuration for running analytics."""

    metrics: Optional[list[str]] = None
    params: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def merged_params_for(self, metric_name: str, default: Mapping[str, Any] | None) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if default:
            out.update(dict(default))
        out.update(self.params.get(metric_name, {}))
        return out

    @classmethod
    def defaults(cls) -> "AnalyticsConfig":
        """Return a minimal default config.

        Some callers expect this helper to exist (e.g., headless runs and
        replay utilities). If a user provides a TOML config, it will override
        these defaults.
        """
        return cls(metrics=None, params={})

    @classmethod
    def from_toml_str(cls, text: str) -> "AnalyticsConfig":
        """Parse an :class:`AnalyticsConfig` from a TOML string."""
        import tomllib

        data = tomllib.loads(text or "")
        section = data.get("analytics", {}) or {}
        metrics = section.get("metrics", None)
        if metrics is not None:
            metrics = list(metrics)
        params = section.get("params", {}) or {}
        if params and not isinstance(params, dict):
            raise ValueError("[analytics.params] must be a table")
        out_params: Dict[str, Dict[str, Any]] = {}
        for k, v in (params or {}).items():
            if isinstance(v, dict):
                out_params[str(k)] = dict(v)
            else:
                raise ValueError(f"[analytics.params.{k}] must be a table")
        return cls(metrics=metrics, params=out_params)

    def to_toml(self) -> str:
        """Serialize this config to TOML.

        We intentionally keep this tiny and dependency-free (no external TOML writer).
        The output is suitable for human editing and for :func:`load_analytics_config`.
        """
        lines: list[str] = []
        lines.append("[analytics]")
        if self.metrics is None:
            lines.append("# metrics = [\"simple_firing_rates\", ...]")
        else:
            ms = ", ".join([f"\"{m}\"" for m in self.metrics])
            lines.append(f"metrics = [{ms}]")
        lines.append("")
        if self.params:
            lines.append("[analytics.params]")
            lines.append("# per-metric parameter tables follow")
            lines.append("")
            for m in sorted(self.params.keys()):
                lines.append(f"[analytics.params.{m}]")
                for k, v in sorted((self.params.get(m) or {}).items()):
                    if isinstance(v, str):
                        lines.append(f"{k} = \"{v}\"")
                    elif isinstance(v, bool):
                        lines.append(f"{k} = {str(v).lower()}")
                    else:
                        lines.append(f"{k} = {v}")
                lines.append("")
        return "\n".join(lines).rstrip() + "\n"


def load_analytics_config(path: str | Path) -> AnalyticsConfig:
    """Load an :class:`AnalyticsConfig` from a TOML file."""

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(str(p))

    if p.suffix.lower() not in {".toml", ".tml"}:
        raise ValueError("Analytics config must be a TOML file (*.toml)")

    import tomllib

    data = tomllib.loads(p.read_text(encoding="utf-8"))
    section = data.get("analytics", {})
    metrics = section.get("metrics", None)
    if metrics is not None:
        metrics = list(metrics)

    params = section.get("params", {}) or {}
    if not isinstance(params, dict):
        raise ValueError("[analytics.params] must be a table")

    # normalize nested dicts
    out_params: Dict[str, Dict[str, Any]] = {}
    for k, v in params.items():
        if isinstance(v, dict):
            out_params[str(k)] = dict(v)
        else:
            raise ValueError(f"[analytics.params.{k}] must be a table")

    return AnalyticsConfig(metrics=metrics, params=out_params)
