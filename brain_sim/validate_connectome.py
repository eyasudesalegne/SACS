from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

from .connectome_schema import (
    ConnectomeEdge,
    EXCITATORY_SYNAPSE_TYPES,
    INHIBITORY_SYNAPSE_TYPES,
    is_excitatory_synapse,
    is_inhibitory_synapse,
)
from .logger import logger


def validate_loaded_connectome_rows(
    rows: Sequence[Dict],
    *,
    delay_ms_clip: Tuple[float, float] | None = None,
    emit_logs: bool = True,
) -> Tuple[List[str], List[str]]:
    """Validate raw connectome edge dicts from CSV/JSON ingestion (Set 7).

    This function validates presence and basic ranges for fields *before* converting into
    typed ConnectomeEdge objects.

    Required fields:
      - pre_region, post_region, pre_cell_type, synapse_type, w_mean, w_std, p_conn

    Delay fields:
      - either tract_length_mm (>0) OR delay_ms_mean (>0) (delay_ms_std >=0)

    If delay_ms_clip is provided, explicit delay_ms_mean must lie within [min,max].
    (Derived delays are clipped in the loader.)
    """

    errors: List[str] = []
    warnings: List[str] = []

    required = {"pre_region", "post_region", "pre_cell_type", "synapse_type", "w_mean", "w_std", "p_conn"}

    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            errors.append(f"Row {i}: expected dict, got {type(r)}")
            continue

        missing = [k for k in sorted(required) if k not in r or r.get(k) in (None, "")]
        if missing:
            errors.append(f"Row {i}: missing required field(s) {missing}")
            continue

        pre_ct = str(r.get("pre_cell_type")).upper()
        if pre_ct not in {"E", "I"}:
            errors.append(f"Row {i}: invalid pre_cell_type={r.get('pre_cell_type')!r} (expected 'E' or 'I')")

        syn = str(r.get("synapse_type"))
        if not (is_excitatory_synapse(syn) or is_inhibitory_synapse(syn)):
            errors.append(
                f"Row {i}: invalid synapse_type={syn!r} (allowed excitatory={sorted(EXCITATORY_SYNAPSE_TYPES)}, inhibitory={sorted(INHIBITORY_SYNAPSE_TYPES)})"
            )

        try:
            p = float(r.get("p_conn"))
            if not (0.0 <= p <= 1.0):
                errors.append(f"Row {i}: p_conn={p} outside [0,1]")
        except Exception:
            errors.append(f"Row {i}: p_conn not a number: {r.get('p_conn')!r}")

        try:
            w_std = float(r.get("w_std"))
            if w_std < 0.0:
                errors.append(f"Row {i}: w_std={w_std} must be >=0")
        except Exception:
            errors.append(f"Row {i}: w_std not a number: {r.get('w_std')!r}")

        # Delay or tract length
        has_delay = r.get("delay_ms_mean") not in (None, "")
        has_tract = r.get("tract_length_mm") not in (None, "")
        if not has_delay and not has_tract:
            errors.append(f"Row {i}: must provide tract_length_mm or delay_ms_mean")
        if has_tract:
            try:
                tl = float(r.get("tract_length_mm"))
                if tl <= 0.0:
                    errors.append(f"Row {i}: tract_length_mm={tl} must be >0")
            except Exception:
                errors.append(f"Row {i}: tract_length_mm not a number: {r.get('tract_length_mm')!r}")
        if has_delay:
            try:
                dm = float(r.get("delay_ms_mean"))
                if dm <= 0.0:
                    errors.append(f"Row {i}: delay_ms_mean={dm} must be >0")
                ds = r.get("delay_ms_std")
                if ds not in (None, "") and float(ds) < 0.0:
                    errors.append(f"Row {i}: delay_ms_std={float(ds)} must be >=0")
                if delay_ms_clip is not None:
                    dmin, dmax = float(delay_ms_clip[0]), float(delay_ms_clip[1])
                    if dm < dmin or dm > dmax:
                        errors.append(f"Row {i}: delay_ms_mean={dm} outside [{dmin},{dmax}]")
            except Exception:
                errors.append(f"Row {i}: delay_ms_mean not a number: {r.get('delay_ms_mean')!r}")

    if emit_logs:
        for m in errors:
            logger.error(m)
        for m in warnings:
            logger.warning(m)

    return errors, warnings


def validate_connectome(
    connectome: Dict,
    valid_regions: Optional[Set[str]] = None,
    require_bidirectional: bool = False,
    emit_logs: bool = True,
) -> Tuple[List[str], List[str]]:
    """Validate basic legacy connectome consistency.

    Legacy connectomes were encoded as nested dictionaries.
    Returns (errors, warnings). By default, issues are also sent to the project logger.
    """
    errors: List[str] = []
    warnings: List[str] = []

    if valid_regions is None:
        valid_regions = set(connectome.keys())

    for src in connectome:
        if src not in valid_regions:
            errors.append(f"Source region '{src}' is not in valid_regions")
        targets = connectome[src]
        if not isinstance(targets, dict):
            errors.append(f"Connectome entry for '{src}' must be a dict of targets, got {type(targets)}")
            continue
        for tgt in targets:
            if tgt not in valid_regions:
                errors.append(f"Target region '{tgt}' from '{src}' is not in valid_regions")

    if require_bidirectional:
        for src, targets in connectome.items():
            for tgt in targets:
                if tgt not in connectome or src not in connectome.get(tgt, {}):
                    warnings.append(f"Missing bidirectional connection: {tgt} -> {src}")

    if emit_logs:
        for e in errors:
            logger.error(e)
        for w in warnings:
            logger.warning(w)

    return errors, warnings


def validate_typed_connectome(
    edges: Sequence[ConnectomeEdge],
    valid_regions: Optional[Set[str]] = None,
    delay_ms_clip: Tuple[float, float] | None = None,
    emit_logs: bool = True,
) -> Tuple[List[str], List[str]]:
    """Validate typed connectome and enforce Dale's law.

    Returns (errors, warnings). If emit_logs=True, logs are emitted via project logger.

    Dale enforcement (Set 1):
      - pre_cell_type=='E' => synapse_type must be excitatory (AMPA_NMDA)
      - pre_cell_type=='I' => synapse_type must be inhibitory (GABA_A)

    Range checks:
      - 0 <= p_conn <= 1
      - w_std >= 0
      - delay_ms_mean > 0
      - delay_ms_std >= 0

    Optional bounds:
      - if delay_ms_clip=(min_ms,max_ms) is provided, delay_ms_mean must lie within [min_ms,max_ms]
    """

    errors: List[str] = []
    warnings: List[str] = []

    if valid_regions is None:
        valid_regions = {e.pre_region for e in edges} | {e.post_region for e in edges}

    if not edges:
        errors.append("Typed connectome has no edges")

    for e in edges:
        if e.pre_region not in valid_regions:
            errors.append(f"Edge pre_region '{e.pre_region}' not in valid_regions")
        if e.post_region not in valid_regions:
            errors.append(f"Edge post_region '{e.post_region}' not in valid_regions")

        # pre_cell_type domain
        if e.pre_cell_type not in {"E", "I"}:
            errors.append(
                f"Edge {e.pre_region} -> {e.post_region} has invalid pre_cell_type='{e.pre_cell_type}' (expected 'E' or 'I')"
            )

        # Dale's law enforcement
        if e.pre_cell_type == "E" and not is_excitatory_synapse(e.synapse_type):
            errors.append(
                f"Dale's law violation: pre_cell_type='E' but synapse_type='{e.synapse_type}' for edge {e.pre_region} -> {e.post_region}. "
                f"Allowed excitatory types: {sorted(EXCITATORY_SYNAPSE_TYPES)}"
            )
        if e.pre_cell_type == "I" and not is_inhibitory_synapse(e.synapse_type):
            errors.append(
                f"Dale's law violation: pre_cell_type='I' but synapse_type='{e.synapse_type}' for edge {e.pre_region} -> {e.post_region}. "
                f"Allowed inhibitory types: {sorted(INHIBITORY_SYNAPSE_TYPES)}"
            )

        # Range checks
        if not (0.0 <= float(e.p_conn) <= 1.0):
            errors.append(
                f"Invalid p_conn={e.p_conn} for edge {e.pre_region} -> {e.post_region} (expected 0..1)"
            )
        if float(e.w_std) < 0.0:
            errors.append(
                f"Invalid w_std={e.w_std} for edge {e.pre_region} -> {e.post_region} (expected >=0)"
            )
        if float(e.delay_ms_mean) <= 0.0:
            errors.append(
                f"Invalid delay_ms_mean={e.delay_ms_mean} for edge {e.pre_region} -> {e.post_region} (expected >0)"
            )
        if float(e.delay_ms_std) < 0.0:
            errors.append(
                f"Invalid delay_ms_std={e.delay_ms_std} for edge {e.pre_region} -> {e.post_region} (expected >=0)"
            )

        if delay_ms_clip is not None:
            dmin, dmax = float(delay_ms_clip[0]), float(delay_ms_clip[1])
            if float(e.delay_ms_mean) < dmin or float(e.delay_ms_mean) > dmax:
                errors.append(
                    f"delay_ms_mean={e.delay_ms_mean} for edge {e.pre_region} -> {e.post_region} outside clip bounds [{dmin},{dmax}]"
                )

        # Sanity warnings
        if not (e.w_mean > 0.0):
            warnings.append(f"Non-positive w_mean={e.w_mean} for edge {e.pre_region} -> {e.post_region}")

    if emit_logs:
        for m in errors:
            logger.error(m)
        for m in warnings:
            logger.warning(m)

    return errors, warnings
