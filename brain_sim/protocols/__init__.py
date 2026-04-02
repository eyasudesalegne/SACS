from __future__ import annotations

from typing import Any, Dict

from .phasic_threat import build_protocol as _phasic
from .sustained_threat import build_protocol as _sustained

_PROTOCOLS = {
    "phasic_threat": _phasic,
    "sustained_threat": _sustained,
}

def list_protocols() -> list[str]:
    return sorted(_PROTOCOLS.keys())

def get_protocol(name: str) -> Dict[str, Any]:
    if name not in _PROTOCOLS:
        raise ValueError(f"Unknown protocol '{name}'. Available: {', '.join(list_protocols())}")
    return _PROTOCOLS[name]()
