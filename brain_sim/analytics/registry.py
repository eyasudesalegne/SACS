from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from .types import AnalysisSpec, Json


@dataclass
class RegisteredAnalysis:
    spec: AnalysisSpec
    compute: Callable[[Json], Json]


_REGISTRY: Dict[str, RegisteredAnalysis] = {}


def register(spec: AnalysisSpec):
    """Decorator to register an analysis compute() callable."""

    def _wrap(fn: Callable[[Json], Json]) -> Callable[[Json], Json]:
        name = spec.name.strip()
        if not name:
            raise ValueError("AnalysisSpec.name must be non-empty")
        if name in _REGISTRY:
            # Be idempotent under module reloads / partial imports during test collection.
            existing = _REGISTRY[name]
            if getattr(existing.compute, "__code__", None) == getattr(fn, "__code__", None):
                return fn
            # If a different callable is attempting to register the same name, that is
            # a real bug and should be surfaced.
            raise ValueError(f"Analysis already registered with different implementation: {name}")
        _REGISTRY[name] = RegisteredAnalysis(spec=spec, compute=fn)
        return fn

    return _wrap


def get(name: str) -> RegisteredAnalysis:
    return _REGISTRY[name]


def list_names() -> list[str]:
    return sorted(_REGISTRY.keys())


def has(name: str) -> bool:
    return name in _REGISTRY
