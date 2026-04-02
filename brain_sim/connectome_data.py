"""Handcrafted connectome used by the demo.

Set 1 change (Dale's law)
------------------------
The original demo connectome encoded inhibition by using negative numeric weights.
This is no longer allowed: synapse sign/type must be determined by the presynaptic
cell class (E vs I) instead of numeric sign.

This module now exposes a *typed* connectome as a list of ConnectomeEdge records.

Provenance/citations are provided in:
  - `docs/CONNECTOME_PROVENANCE.md`
  - `CONNECTOME_EDGE_GROUPS` and `CONNECTOME_CITATIONS` below (machine-readable)
"""

from __future__ import annotations

import math
from pathlib import Path
import os
from typing import Any, Dict, List, Tuple

import logging

import numpy as np

from .connectome_schema import ConnectomeEdge, infer_cell_type_from_region_key

logger = logging.getLogger(__name__)


# -------------------------
# Set 7: machine-readable connectome provenance (YAML)
# -------------------------

_DEFAULT_EDGES_YAML = Path(__file__).resolve().parent / "params" / "connectome_edges.yaml"


def load_connectome_edges_yaml(path: str | Path | None = None) -> Dict[str, Any]:
    """Load connectome edge definitions and provenance from YAML.

    Determinism: YAML is parsed deterministically; edge ordering is preserved.

    Override: if `path` is None, you may set env var `BRAIN_SIM_CONNECTOME_EDGES`
    to point to an alternate connectome YAML (used for probes/tests).
    """

    if path is None:
        ov = os.environ.get("BRAIN_SIM_CONNECTOME_EDGES")
        if ov:
            path = ov

    p = Path(path) if path is not None else _DEFAULT_EDGES_YAML
    if not p.exists():
        raise FileNotFoundError(str(p))
    try:
        import yaml  # type: ignore

        obj = yaml.safe_load(p.read_text(encoding="utf-8"))
    except Exception as e:
        raise ValueError(f"Failed to parse connectome YAML {p}: {e}") from e

    if not isinstance(obj, dict) or "edges" not in obj:
        raise ValueError(f"Connectome YAML {p} must be a mapping with an 'edges' list")
    if not isinstance(obj.get("edges"), list):
        raise ValueError(f"Connectome YAML {p} 'edges' must be a list")
    return obj


def save_edges_yaml(path: str | Path, edges: list[dict[str, Any]], *, meta: dict[str, Any] | None = None) -> Path:
    """Write a connectome edges YAML file.

    This is primarily used for validation probes and tests. The output preserves
    edge ordering and does not sort keys.
    """
    p = Path(path)
    obj: Dict[str, Any] = {"edges": edges}
    if meta:
        # Merge meta keys without overwriting 'edges'
        for k, v in dict(meta).items():
            if k == "edges":
                continue
            obj[k] = v
    try:
        import yaml  # type: ignore

        p.write_text(yaml.safe_dump(obj, sort_keys=False), encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"Failed to write connectome YAML {p}: {e}") from e
    return p


def _validate_yaml_edge(e: Dict[str, Any]) -> None:
    req = ["pre", "post", "sign", "weight"]
    missing = [k for k in req if k not in e]
    if missing:
        raise ValueError(f"Edge missing required keys {missing}: {e!r}")
    if str(e.get("sign")).strip() not in {"+", "-"}:
        raise ValueError(f"Edge sign must be '+' or '-', got {e.get('sign')!r} in {e!r}")
    # Optional but recommended provenance (warn only)
    if "rationale" not in e or not str(e.get("rationale") or "").strip():
        logger.warning("Connectome edge %s->%s lacks rationale provenance", e.get("pre"), e.get("post"))
    if "citations" not in e or not isinstance(e.get("citations"), list) or not e.get("citations"):
        logger.warning("Connectome edge %s->%s lacks citation tags", e.get("pre"), e.get("post"))
    try:
        c = float(e.get("confidence", 0.0))
        if not (0.0 <= c <= 1.0):
            raise ValueError
    except Exception:
        logger.warning(
            "Connectome edge %s->%s has invalid confidence=%r; expected [0,1]",
            e.get("pre"),
            e.get("post"),
            e.get("confidence"),
        )


def _typed_edges_from_yaml(obj: Dict[str, Any]) -> Tuple[List[ConnectomeEdge], Dict[str, Any]]:
    """Return (typed_edges, provenance_payload)."""

    edges_yaml = obj.get("edges") or []
    typed: List[ConnectomeEdge] = []
    prov_edges: List[Dict[str, Any]] = []

    for raw in edges_yaml:
        if not isinstance(raw, dict):
            raise ValueError(f"Edge entry must be a mapping, got {type(raw)}")
        _validate_yaml_edge(raw)

        pre = str(raw.get("pre"))
        post = str(raw.get("post"))
        pre_cell_type = infer_cell_type_from_region_key(pre)
        synapse_type = "AMPA_NMDA" if pre_cell_type == "E" else "GABA_A"

        # Provenance sign is display-only; simulation sign derives from cell type.
        expected_sign = "+" if pre_cell_type == "E" else "-"
        if str(raw.get("sign")).strip() != expected_sign:
            logger.warning(
                "Connectome YAML sign mismatch for %s->%s: sign=%r but pre cell type implies %r",
                pre,
                post,
                raw.get("sign"),
                expected_sign,
            )

        w_mean = float(raw.get("weight", 0.0))
        w_std = _weight_std_from_uniform(w_mean, 0.8, 1.2)
        jitter_ms = float(raw.get("delay_jitter_ms", raw.get("delay_jitter", 10.0)))
        d_mean, d_std = _delay_stats_ms(pre, post, jitter_std_ms=jitter_ms)

        plasticity_scale = float(raw.get("plasticity", 1.0))

        typed.append(
            ConnectomeEdge(
                pre_region=pre,
                post_region=post,
                pre_cell_type=pre_cell_type,
                synapse_type=synapse_type,
                w_mean=w_mean,
                w_std=w_std,
                p_conn=1.0,
                delay_ms_mean=d_mean,
                delay_ms_std=d_std,
                plasticity_scale=plasticity_scale,
            )
        )

        prov_edges.append(
            {
                "pre": pre,
                "post": post,
                "sign": str(raw.get("sign")),
                "weight": float(w_mean),
                "plasticity": float(plasticity_scale),
                "delay_jitter_ms": float(jitter_ms),
                "group": raw.get("group"),
                "confidence": float(raw.get("confidence", 0.0) or 0.0),
                "citations": list(raw.get("citations") or []),
                "rationale": str(raw.get("rationale") or ""),
            }
        )

    typed.sort(key=lambda e: (str(e.pre_region), str(e.post_region)))
    prov_edges.sort(key=lambda d: (str(d.get("pre")), str(d.get("post"))))
    provenance = {
        "schema_version": int(obj.get("schema_version", 1)),
        "notes": obj.get("notes", []),
        "edges": prov_edges,
    }
    return typed, provenance


# -------------------------
# Geometry + delay model parameters (mirrors brain_sim.simulation defaults)
# -------------------------

# NOTE: These constants duplicate the values in brain_sim.simulation to avoid circular imports.
# They must remain consistent with SimulationWithAnalytics._connect_block() delay computation.
CONDUCTION_VELOCITY_MPS = 50.0
MYEL_LOW = 0.8
MYEL_HIGH = 3.0
DELAY_MIN_MS = 1.0
DELAY_MAX_MS = 50.0

# Region centroids (MNI mm), duplicated from brain_sim.simulation.REGION_MNI_COORDS.
REGION_MNI_COORDS = {
    "LA": [-25, -5, -15],
    "BLA": [-30, -6, -20],
    "CeA": [-20, -4, -10],
    "DLPFC": [-40, 30, 30],
    "vmPFC": [0, 50, -10],
    "OFC": [25, 30, -15],
    "mPFC": [0, 50, 20],
    "dACC": [0, 20, 35],
    "rACC": [0, 40, 10],
    "DG": [-20, -40, -10],
    "CA3": [-30, -30, -10],
    "CA1": [-35, -25, -15],
    "CA2": [-32, -27, -12],
    "Subiculum": [-25, -35, -20],
    "AI": [32, 20, 0],
    "PI": [38, -10, 10],
    "dPAG": [0, -30, -20],
    "lPAG": [5, -32, -18],
    "vlPAG": [-5, -28, -22],
    "aBNST": [0, 0, -5],
    "pBNST": [0, -10, -5],
}

# -------------------------
# Region dynamics hints (S6)
# -------------------------
# These are *heuristic* region-level timescale multipliers intended to encode
# the qualitative distinction between phasic AMY responses vs more sustained BNST
# activity. They scale synaptic kinetics and firing-rate EMA timescales in the
# simulation (not anatomical volumes).
REGION_DYNAMICS = {
    # Amygdala subnuclei: relatively faster integration / decay.
    "LA": {"synapse_tau_scale": 1.0, "rate_tau_s": 0.5},
    "BLA": {"synapse_tau_scale": 1.0, "rate_tau_s": 0.5},
    "CeA": {"synapse_tau_scale": 1.0, "rate_tau_s": 0.5},
    # BNST: sustained anxiety proxy -> slower kinetics.
    "aBNST": {"synapse_tau_scale": 2.0, "rate_tau_s": 1.5},
    "pBNST": {"synapse_tau_scale": 2.0, "rate_tau_s": 1.5},
}



def _parse_base(node_key: str) -> str:
    try:
        base, _ = str(node_key).rsplit("_", 1)
        return base
    except ValueError:
        return str(node_key)


def _delay_stats_ms(pre_key: str, post_key: str, jitter_std_ms: float) -> Tuple[float, float]:
    """Compute (mean_ms, std_ms) for conduction delay.

    Grounding:
      - SimulationWithAnalytics._connect_block() computes:
          dist_m = ||centroid_pre - centroid_post|| / 1000
          myel ~ Uniform(0.8, 3.0)
          delay_ms = dist_m/(cv*myel) * 1000 + Normal(0, delay_jitter)
          delay_ms clipped to [1,50]

    Here we deterministically approximate the resulting distribution by:
      - Monte Carlo over the myelination term with a fixed seed
      - Combining with jitter via variance addition
      - Clipping the sampled myelination-only delays to the same [1,50] ms bounds

    This yields stable schema values while keeping the demo behavior close to the original.
    """

    pre_base = _parse_base(pre_key)
    post_base = _parse_base(post_key)

    c_pre = np.asarray(REGION_MNI_COORDS.get(pre_base, [0, 0, 0]), dtype=float)
    c_post = np.asarray(REGION_MNI_COORDS.get(post_base, [0, 0, 0]), dtype=float)

    dist_mm = float(np.linalg.norm(c_pre - c_post))
    dist_m = dist_mm / 1000.0

    # deterministic Monte Carlo for myelination-induced delay variability
    rng = np.random.default_rng(0)
    myel = rng.uniform(MYEL_LOW, MYEL_HIGH, size=4096)
    base_ms = (dist_m / (CONDUCTION_VELOCITY_MPS * myel + 1e-12)) * 1000.0
    base_ms = np.clip(base_ms, DELAY_MIN_MS, DELAY_MAX_MS)

    mu = float(np.mean(base_ms))
    sig_myel = float(np.std(base_ms))

    # independent jitter: Normal(0, jitter_std_ms)
    sig = float(math.sqrt(sig_myel * sig_myel + float(jitter_std_ms) ** 2))

    # Ensure strictly positive mean to satisfy validation and match simulation's clip-to-min.
    mu = float(max(DELAY_MIN_MS, mu))
    sig = float(max(0.0, sig))
    return mu, sig


def _weight_std_from_uniform(mean_w: float, low: float = 0.8, high: float = 1.2) -> float:
    """Match the legacy per-edge weight noise: w = w0 * Uniform(0.8, 1.2).

    For U~Uniform(a,b): Var(U) = (b-a)^2/12.
    If w = mean_w * U and mean_w corresponds to w0, then:
      std(w) = mean_w * (b-a)/sqrt(12).
    """

    span = float(high - low)
    return float(abs(mean_w) * (span / math.sqrt(12.0)))


# -------------------------
# Typed default connectome
# -------------------------

# Compact, sign-free magnitude specification. Synapse type is derived from pre_cell_type.
_CONNECTOME_MAGNITUDE_SPEC: Dict[str, Dict[str, Dict[str, float]]] = {
    "LA_E": {
        "BLA_E": {"weight": 0.8, "plasticity": 1.0, "delay_jitter": 5},
        "CeA_I": {"weight": 0.7, "plasticity": 1.0, "delay_jitter": 5},
        "vmPFC_E": {"weight": 0.4, "plasticity": 0.9, "delay_jitter": 3},
    },
    "BLA_E": {
        "CeA_I": {"weight": 0.9, "plasticity": 1.1, "delay_jitter": 4},
        "mPFC_E": {"weight": 0.6, "plasticity": 1.0, "delay_jitter": 4},
        "dACC_E": {"weight": 0.5, "plasticity": 0.95, "delay_jitter": 3},
    },
    "CeA_I": {
        "vmPFC_I": {"weight": 0.3, "plasticity": 1.0, "delay_jitter": 3},
        "mPFC_I": {"weight": 0.2, "plasticity": 1.0, "delay_jitter": 3},
    },
    "vmPFC_E": {
        "LA_E": {"weight": 0.5, "plasticity": 1.0, "delay_jitter": 4},
        "BLA_E": {"weight": 0.6, "plasticity": 1.0, "delay_jitter": 4},
        "CeA_I": {"weight": 0.7, "plasticity": 1.05, "delay_jitter": 5},
        "aBNST_E": {"weight": 0.5, "plasticity": 0.9, "delay_jitter": 3},
        "vmPFC_I": {"weight": 0.3, "plasticity": 1.0, "delay_jitter": 3},
    },
    "vmPFC_I": {
        "vmPFC_E": {"weight": 0.4, "plasticity": 1.0, "delay_jitter": 3},
        "vmPFC_I": {"weight": 0.2, "plasticity": 1.0, "delay_jitter": 3},
    },
    "mPFC_E": {
        "BLA_E": {"weight": 0.5, "plasticity": 1.0, "delay_jitter": 4},
        "CeA_I": {"weight": 0.6, "plasticity": 1.0, "delay_jitter": 4},
        "dACC_E": {"weight": 0.4, "plasticity": 1.0, "delay_jitter": 3},
    },
    "mPFC_I": {
        "mPFC_E": {"weight": 0.4, "plasticity": 1.0, "delay_jitter": 3},
        "mPFC_I": {"weight": 0.2, "plasticity": 1.0, "delay_jitter": 3},
    },
    "dACC_E": {
        "rACC_E": {"weight": 0.6, "plasticity": 1.0, "delay_jitter": 3},
        "mPFC_E": {"weight": 0.4, "plasticity": 1.0, "delay_jitter": 4},
        "vmPFC_E": {"weight": 0.5, "plasticity": 0.95, "delay_jitter": 3},
    },
    "dACC_I": {
        "dACC_E": {"weight": 0.4, "plasticity": 1.0, "delay_jitter": 3},
    },
    "rACC_E": {
        "DLPFC_E": {"weight": 0.5, "plasticity": 1.0, "delay_jitter": 3},
    },
    "DLPFC_E": {
        "mPFC_E": {"weight": 0.6, "plasticity": 1.0, "delay_jitter": 4},
        "OFC_E": {"weight": 0.7, "plasticity": 1.0, "delay_jitter": 4},
        "dACC_E": {"weight": 0.6, "plasticity": 0.95, "delay_jitter": 3},
    },
    "OFC_E": {
        "vmPFC_E": {"weight": 0.7, "plasticity": 1.0, "delay_jitter": 3},
        "BLA_E": {"weight": 0.4, "plasticity": 1.0, "delay_jitter": 4},
    },
    "DG_E": {
        "CA3_E": {"weight": 0.9, "plasticity": 1.1, "delay_jitter": 3},
    },
    "CA3_E": {
        "CA1_E": {"weight": 0.8, "plasticity": 1.0, "delay_jitter": 3},
    },
    "CA1_E": {
        "Subiculum_E": {"weight": 0.9, "plasticity": 1.0, "delay_jitter": 3},
        "mPFC_E": {"weight": 0.4, "plasticity": 1.0, "delay_jitter": 4},
    },
    "Subiculum_E": {
        "vmPFC_E": {"weight": 0.5, "plasticity": 0.9, "delay_jitter": 3},
        "BLA_E": {"weight": 0.3, "plasticity": 1.0, "delay_jitter": 4},
    },
    "aBNST_E": {
        "CeA_I": {"weight": 0.4, "plasticity": 1.0, "delay_jitter": 3},
        "vmPFC_E": {"weight": 0.5, "plasticity": 0.95, "delay_jitter": 3},
    },
    "pBNST_E": {
        "CeA_I": {"weight": 0.3, "plasticity": 1.0, "delay_jitter": 3},
    },
    "AI_E": {
        "PI_E": {"weight": 0.6, "plasticity": 1.0, "delay_jitter": 3},
        "vmPFC_E": {"weight": 0.4, "plasticity": 1.0, "delay_jitter": 4},
    },
    "PI_E": {
        "vmPFC_E": {"weight": 0.3, "plasticity": 1.0, "delay_jitter": 3},
    },
    "dPAG_E": {
        "vlPAG_E": {"weight": 0.7, "plasticity": 1.0, "delay_jitter": 3},
        "lPAG_E": {"weight": 0.6, "plasticity": 1.0, "delay_jitter": 3},
    },
    "vlPAG_E": {
        "CeA_I": {"weight": 0.5, "plasticity": 1.0, "delay_jitter": 3},
    },
    "lPAG_E": {
        "CeA_I": {"weight": 0.5, "plasticity": 1.0, "delay_jitter": 3},
    },
}


def _to_typed_edges(spec: Dict[str, Dict[str, Dict[str, float]]]) -> List[ConnectomeEdge]:
    edges: List[ConnectomeEdge] = []
    for pre, targets in spec.items():
        pre_cell_type = infer_cell_type_from_region_key(pre)
        synapse_type = "AMPA_NMDA" if pre_cell_type == "E" else "GABA_A"

        for post, params in targets.items():
            w_mean = float(params.get("weight", 0.0))
            w_std = _weight_std_from_uniform(w_mean, 0.8, 1.2)
            jitter_std_ms = float(params.get("delay_jitter", 10.0))
            d_mean, d_std = _delay_stats_ms(pre, post, jitter_std_ms=jitter_std_ms)

            _p_raw = params.get("plasticity", 1.0)
            try:
                plasticity_scale = float(_p_raw)
            except Exception:
                plasticity_scale = 1.0

            edges.append(
                ConnectomeEdge(
                    pre_region=str(pre),
                    post_region=str(post),
                    pre_cell_type=pre_cell_type,
                    synapse_type=synapse_type,
                    w_mean=w_mean,
                    w_std=w_std,
                    p_conn=1.0,
                    delay_ms_mean=d_mean,
                    delay_ms_std=d_std,
                    plasticity_scale=plasticity_scale,
                )
            )
    return edges


_TYPED_CONNECTOME_CACHE: List[ConnectomeEdge] | None = None
_PROVENANCE_CACHE: Dict[str, Any] | None = None


def _load_builtin_edges() -> Tuple[List[ConnectomeEdge], Dict[str, Any] | None]:
    """Load built-in connectome edges.

    Set 7 preference order:
      1) YAML in brain_sim/params/connectome_edges.yaml
      2) legacy hardcoded spec (back-compat)
    """

    try:
        obj = load_connectome_edges_yaml(_DEFAULT_EDGES_YAML)
        edges, prov = _typed_edges_from_yaml(obj)
        return edges, prov
    except Exception as e:
        logger.warning("Falling back to legacy hardcoded connectome (YAML unavailable): %s", e)
        return _to_typed_edges(_CONNECTOME_MAGNITUDE_SPEC), None


def get_builtin_typed_connectome() -> List[ConnectomeEdge]:
    """Return a shallow copy of the built-in typed connectome."""

    global _TYPED_CONNECTOME_CACHE, _PROVENANCE_CACHE
    if _TYPED_CONNECTOME_CACHE is None:
        edges, prov = _load_builtin_edges()
        _TYPED_CONNECTOME_CACHE = list(edges)
        _PROVENANCE_CACHE = prov
    return list(_TYPED_CONNECTOME_CACHE)


def get_builtin_connectome_provenance() -> Dict[str, Any] | None:
    """Return the parsed provenance payload for the built-in connectome."""

    global _TYPED_CONNECTOME_CACHE, _PROVENANCE_CACHE
    if _TYPED_CONNECTOME_CACHE is None:
        _ = get_builtin_typed_connectome()
    return dict(_PROVENANCE_CACHE) if isinstance(_PROVENANCE_CACHE, dict) else None


# Backwards-compatible public name (now typed).
connectome = get_builtin_typed_connectome()


# -------------------------
# Provenance (machine-readable)
# -------------------------

# Short citation keys used in docs and in the mapping below.
CONNECTOME_CITATIONS = {
    "Gold2014": (
        "Gold AL, Morey RA, McCarthy G. Amygdala–Prefrontal Cortex Functional Connectivity "
        "During Threat-Induced Anxiety and Goal Distraction. Biological Psychiatry. 2015;77(4):394–403. "
        "doi:10.1016/j.biopsych.2014.03.030"
    ),
    "Kredlow2022": (
        "Kredlow MA, Fenster RJ, Laurent ES, Ressler KJ, Phelps EA. Prefrontal cortex, amygdala, and threat "
        "processing: implications for posttraumatic stress disorder. Neuropsychopharmacology. 2022;47:247–259. "
        "doi:10.1038/s41386-021-01155-7"
    ),
    "Xie2024_BNST": (
        "Xie M, Xiong Y, Wang H. The regulative role and mechanism of BNST in anxiety disorder. "
        "Frontiers in Psychiatry. 2024. doi:10.3389/fpsyt.2024.1437476"
    ),
    "Ross2021_LCNE": (
        "Ross JA, Van Bockstaele EJ. The Locus Coeruleus–Norepinephrine System in Stress and Arousal: "
        "Unraveling Historical, Current, and Future Perspectives. Frontiers in Psychiatry. 2021;12:601519. "
        "doi:10.3389/fpsyt.2020.601519"
    ),
    "ArinoBrana2025_HPA": (
        "Ariño-Braña P, Zareba MR, Ibáñez Montolio M, Visser M, Picó-Pérez M. Influence of the HPA Axis on "
        "Anxiety-Related Processes: An RDoC Overview Considering Their Neural Correlates. Current Psychiatry Reports. "
        "2025;27:593–611. doi:10.1007/s11920-025-01633-5"
    ),
}

# Edge groups: each group is a motif-level statement that motivates why an edge exists.
CONNECTOME_EDGE_GROUPS = {
    # Amygdala microcircuit and outputs
    "amygdala_core": {
        "edges": [
            ("LA_E", "BLA_E"),
            ("LA_E", "CeA_I"),
            ("BLA_E", "CeA_I"),
        ],
        "citations": ["Gold2014", "Kredlow2022"],
        "notes": "Amygdala subnuclei interactions; simplified inhibitory gating via CeA_I.",
    },
    # Top-down regulation via vmPFC/mPFC/ACC
    "pfc_acc_regulation": {
        "edges": [
            ("LA_E", "vmPFC_E"),
            ("BLA_E", "mPFC_E"),
            ("BLA_E", "dACC_E"),
            ("vmPFC_E", "LA_E"),
            ("vmPFC_E", "BLA_E"),
            ("vmPFC_E", "CeA_I"),
            ("mPFC_E", "BLA_E"),
            ("mPFC_E", "CeA_I"),
            ("dACC_E", "mPFC_E"),
            ("dACC_E", "vmPFC_E"),
        ],
        "citations": ["Gold2014", "Kredlow2022"],
        "notes": "Captures PFC/ACC involvement in threat appraisal and (imperfect) top-down control.",
    },
    # BNST sustained anxiety / threat anticipation
    "bnst_sustained": {
        "edges": [
            ("vmPFC_E", "aBNST_E"),
            ("aBNST_E", "CeA_I"),
            ("pBNST_E", "CeA_I"),
        ],
        "citations": ["Xie2024_BNST"],
        "notes": "BNST as sustained anxiety hub; simplified projections into amygdala inhibitory gate.",
    },
    # Hippocampus contextual modulation
    "hippocampus_context": {
        "edges": [
            ("DG_E", "CA3_E"),
            ("CA3_E", "CA1_E"),
            ("CA1_E", "Subiculum_E"),
            ("CA1_E", "mPFC_E"),
            ("Subiculum_E", "vmPFC_E"),
            ("Subiculum_E", "BLA_E"),
        ],
        "citations": ["Kredlow2022"],
        "notes": "Minimal trisynaptic loop + outputs to PFC/amygdala for contextual gating.",
    },
    # Insula: interoception to appraisal
    "insula_interoception": {
        "edges": [
            ("AI_E", "PI_E"),
            ("AI_E", "vmPFC_E"),
            ("PI_E", "vmPFC_E"),
        ],
        "citations": ["Gold2014"],
        "notes": "Toy pathway from interoceptive cortex to vmPFC appraisal.",
    },
    # PAG: defensive output pathway
    "pag_output": {
        "edges": [
            ("dPAG_E", "vlPAG_E"),
            ("dPAG_E", "lPAG_E"),
            ("vlPAG_E", "CeA_I"),
            ("lPAG_E", "CeA_I"),
        ],
        "citations": ["Kredlow2022"],
        "notes": "Very simplified PAG branching with inhibitory influence on amygdala output gate.",
    },
}


def get_edge_group(src: str, tgt: str):
    """Return (group_name, group_dict) if the edge is in a provenance group."""
    for gname, g in CONNECTOME_EDGE_GROUPS.items():
        if (src, tgt) in set(map(tuple, g.get("edges", []))):
            return gname, g
    return None


def build_connectome_provenance_for_edges(edges: List[ConnectomeEdge]) -> Dict[str, Any]:
    """Build a machine-readable provenance payload for a concrete edge list.

    This is intended to be written as a run artifact (connectome_provenance.json).
    If YAML provenance is available, it is used as the primary source.
    Otherwise we fall back to CONNECTOME_EDGE_GROUPS and CONNECTOME_CITATIONS.
    """

    # Prefer YAML provenance if available.
    prov = get_builtin_connectome_provenance()
    yaml_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if isinstance(prov, dict):
        for e in prov.get("edges", []) or []:
            if isinstance(e, dict):
                yaml_map[(str(e.get("pre")), str(e.get("post")))] = e

    out_edges: List[Dict[str, Any]] = []
    for e in list(edges):
        key = (str(e.pre_region), str(e.post_region))
        y = yaml_map.get(key)
        if y is None:
            grp = get_edge_group(key[0], key[1])
            gname = grp[0] if grp else None
            g = grp[1] if grp else {}
            cit = list(g.get("citations", [])) if isinstance(g, dict) else []
            rationale = str(g.get("notes", "")) if isinstance(g, dict) else ""
            confidence = 0.0
        else:
            gname = y.get("group")
            cit = list(y.get("citations") or [])
            rationale = str(y.get("rationale") or "")
            try:
                confidence = float(y.get("confidence", 0.0) or 0.0)
            except Exception:
                confidence = 0.0

        out_edges.append(
            {
                "pre": str(e.pre_region),
                "post": str(e.post_region),
                "pre_cell_type": str(e.pre_cell_type),
                "synapse_type": str(e.synapse_type),
                "w_mean": float(e.w_mean),
                "w_std": float(e.w_std),
                "p_conn": float(e.p_conn),
                "delay_ms_mean": float(e.delay_ms_mean),
                "delay_ms_std": float(e.delay_ms_std),
                "plasticity_scale": float(e.plasticity_scale),
                "group": gname,
                "confidence": float(confidence),
                "citation_tags": cit,
                "citations_expanded": {k: CONNECTOME_CITATIONS.get(k) for k in cit if k in CONNECTOME_CITATIONS},
                "rationale": rationale,
            }
        )

    out_edges.sort(key=lambda d: (d.get("pre"), d.get("post")))
    return {
        "schema_version": 1,
        "notes": [
            "Connectome is schematic; provenance and confidence recorded per edge.",
            "Fitting adjusts weights within bounds to match targets; not a biological inference.",
        ],
        "edges": out_edges,
    }