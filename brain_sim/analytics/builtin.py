from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np

from .registry import register
from .types import AnalysisSpec, Json


@register(
    AnalysisSpec(
        name="basic_summary",
        description="Basic summary stats for one or more time-series signals (proxy only).",
        required_signals=("t",),
        default_params={"signals": []},
    )
)
def basic_summary(ctx: Json) -> Json:
    records = ctx.get("records") or {}
    t = np.asarray(records.get("t", []), dtype=float)
    signals: List[str] = list(ctx.get("params", {}).get("signals") or [])
    if not signals:
        # choose a first numeric signal if present
        for k, v in records.items():
            if k == "t":
                continue
            try:
                arr = np.asarray(v, dtype=float)
                if arr.ndim == 1 and arr.size == t.size:
                    signals = [k]
                    break
            except Exception:
                continue

    out: Json = {"signals": {}, "n": int(t.size)}
    for name in signals:
        try:
            x = np.asarray(records.get(name, []), dtype=float)
            if x.size == 0:
                out["signals"][name] = {"status": "empty"}
                continue
            out["signals"][name] = {
                "status": "ok",
                "mean": float(np.nanmean(x)),
                "std": float(np.nanstd(x)),
                "min": float(np.nanmin(x)),
                "max": float(np.nanmax(x)),
                "auc": float(np.trapz(x, t)) if t.size == x.size and t.size > 1 else None,
                "units": "unitless/proxy",
                "interpretation": "Exploratory proxy statistic; not clinically validated.",
            }
        except Exception as e:
            out["signals"][name] = {"status": "error", "error": f"{type(e).__name__}: {e}"}
    return out


# Import additional families so they self-register when builtin is imported.
# These imports are intentionally placed at the end to avoid circular import issues.
from .family_comparison import comparison_effects  # noqa: E402,F401
from .family_dynamics import dynamics  # noqa: E402,F401
from .family_network import network  # noqa: E402,F401
from .family_treatment_phase import treatment_phase  # noqa: E402,F401
from .family_uncertainty import uncertainty  # noqa: E402,F401
from .family_proxies import proxy_indices  # noqa: E402,F401
from .family_events import event_analysis  # noqa: E402,F401
from .family_directed_influence import directed_influence  # noqa: E402,F401
from .family_calibration import calibration  # noqa: E402,F401
