from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


def _stable_hash(obj: Any) -> str:
    """Create a stable short hash for JSON-like objects."""
    try:
        import json

        s = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    except Exception:
        s = repr(obj)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:12]


@dataclass
class FigureRecipe:
    analysis: str
    output_path: str
    title: str
    plot_kind: str
    params: Dict[str, Any] = field(default_factory=dict)
    inputs: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def to_json(self) -> Dict[str, Any]:
        return {
            "analysis": self.analysis,
            "output_path": self.output_path,
            "title": self.title,
            "plot_kind": self.plot_kind,
            "params": self.params,
            "inputs": self.inputs,
            "notes": self.notes,
            "recipe_id": _stable_hash(
                {
                    "analysis": self.analysis,
                    "output_path": self.output_path,
                    "plot_kind": self.plot_kind,
                    "params": self.params,
                    "inputs": self.inputs,
                }
            ),
        }


class FigureRecipeRecorder:
    """Collect figure recipes during an analytics run."""

    def __init__(self, *, run_dir: str | Path) -> None:
        self.run_dir = str(Path(run_dir))
        self._recipes: List[FigureRecipe] = []

    def record(
        self,
        *,
        analysis: str,
        output_path: str | Path,
        title: str,
        plot_kind: str,
        params: Optional[Dict[str, Any]] = None,
        inputs: Optional[Dict[str, Any]] = None,
        notes: str = "",
    ) -> None:
        p = Path(output_path)
        try:
            rel = str(p.resolve().relative_to(Path(self.run_dir).resolve()))
        except Exception:
            rel = str(p)
        self._recipes.append(
            FigureRecipe(
                analysis=str(analysis),
                output_path=rel,
                title=str(title),
                plot_kind=str(plot_kind),
                params=dict(params or {}),
                inputs=dict(inputs or {}),
                notes=str(notes or ""),
            )
        )

    def to_json(self) -> Dict[str, Any]:
        return {"run_dir": self.run_dir, "recipes": [r.to_json() for r in self._recipes]}

    def has_any(self) -> bool:
        return bool(self._recipes)
