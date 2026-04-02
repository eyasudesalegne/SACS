"""Lightweight directed weighted graph metrics and path queries (no deps).

This module is intentionally dependency-free (no networkx) to remain Windows/
Anaconda friendly.

Conventions
-----------
Graphs are represented by a dense adjacency matrix ``w`` (shape NxN) where
``w[i, j]`` is the signed weight for edge i->j.

For hubness/degree metrics we typically use magnitude ``abs(w)``.
For path queries we optimize max-product(|w|) by minimizing -log(|w|).
"""

from __future__ import annotations

from typing import List, Literal, Optional, Sequence, Tuple

import numpy as np


def _to_array(w: np.ndarray) -> np.ndarray:
    a = np.asarray(w, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("Adjacency must be square")
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def weighted_in_out_degree(w: np.ndarray, *, use_abs: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Return (in_degree, out_degree) for directed weighted adjacency."""
    a = _to_array(w)
    m = np.abs(a) if use_abs else a
    out_deg = np.sum(m, axis=1)
    in_deg = np.sum(m, axis=0)
    return in_deg.astype(np.float64), out_deg.astype(np.float64)


def hub_score(out_degree: np.ndarray) -> np.ndarray:
    """Normalize an out-degree vector into a 0..1 hub score."""
    out = np.asarray(out_degree, dtype=np.float64)
    mx = float(np.max(out)) if out.size else 0.0
    if mx <= 0.0:
        return np.zeros_like(out)
    return (out / mx).astype(np.float64)


def top_k_indices(values: np.ndarray, k: int = 10) -> List[int]:
    """Return indices of the top-k values (descending), stable tie-breaking."""
    v = np.asarray(values, dtype=np.float64)
    k = int(max(0, min(int(k), v.size)))
    if k == 0:
        return []
    # Stable: argsort on (-v, idx)
    idx = np.arange(v.size, dtype=np.int64)
    order = np.lexsort((idx, -v))
    return [int(i) for i in order[:k]]


def top_incoming_to(w: np.ndarray, target: int, k: int = 10, *, use_abs: bool = True) -> List[Tuple[int, float]]:
    """Return top-k incoming edges to ``target`` as (src, weight)."""
    a = _to_array(w)
    t = int(target)
    if t < 0 or t >= a.shape[0]:
        return []
    col = a[:, t].copy()
    col[t] = 0.0
    score = np.abs(col) if use_abs else col
    idxs = top_k_indices(score, k=k)
    out: List[Tuple[int, float]] = []
    for i in idxs:
        if score[i] <= 0.0:
            continue
        out.append((int(i), float(col[i])))
    return out


SignFilter = Literal["all", "exc", "inh"]


def _edge_ok(wij: float, sign_filter: SignFilter) -> bool:
    if sign_filter == "all":
        return True
    if sign_filter == "exc":
        return wij > 0.0
    if sign_filter == "inh":
        return wij < 0.0
    return True


def _dijkstra_min_cost(cost: np.ndarray, allowed: np.ndarray, src: int, dst: int) -> Optional[List[int]]:
    """Dijkstra on dense matrix of costs; returns path node indices."""
    n = int(cost.shape[0])
    src = int(src)
    dst = int(dst)
    if src == dst:
        return [src]

    dist = np.full(n, np.inf, dtype=np.float64)
    prev = np.full(n, -1, dtype=np.int64)
    visited = np.zeros(n, dtype=bool)
    dist[src] = 0.0

    for _ in range(n):
        # pick next
        u = int(np.argmin(np.where(visited, np.inf, dist)))
        if not np.isfinite(dist[u]):
            break
        if u == dst:
            break
        visited[u] = True
        # relax neighbors
        nbrs = np.where(allowed[u, :])[0]
        for v in nbrs:
            v = int(v)
            if visited[v]:
                continue
            alt = dist[u] + float(cost[u, v])
            if alt < dist[v]:
                dist[v] = alt
                prev[v] = u

    if prev[dst] < 0:
        return None
    path = [dst]
    cur = dst
    while cur != src:
        cur = int(prev[cur])
        if cur < 0:
            return None
        path.append(cur)
    path.reverse()
    return path


def _path_score(w: np.ndarray, path: Sequence[int]) -> float:
    if not path or len(path) < 2:
        return 0.0
    prod = 1.0
    for a, b in zip(path[:-1], path[1:]):
        prod *= max(0.0, abs(float(w[int(a), int(b)])))
    return float(prod)


def top_k_paths(
    w: np.ndarray,
    src: int,
    dst: int,
    k: int = 3,
    *,
    sign_filter: SignFilter = "all",
    eps: float = 1e-12,
) -> List[Tuple[List[int], float]]:
    """Compute top-k loopless paths by max product(|w|).

    Uses a small Yen-style enumeration over a Dijkstra shortest path on
    transformed costs: cost = -log(max(|w|, eps)).
    """
    a = _to_array(w)
    n = int(a.shape[0])
    src = int(src)
    dst = int(dst)
    k = int(max(0, min(int(k), 20)))
    if k == 0 or src < 0 or dst < 0 or src >= n or dst >= n:
        return []

    mag = np.abs(a)
    allowed = (mag > float(eps))
    # apply sign filter
    if sign_filter != "all":
        mask = np.zeros_like(allowed)
        for i in range(n):
            for j in range(n):
                if allowed[i, j] and _edge_ok(float(a[i, j]), sign_filter):
                    mask[i, j] = True
        allowed = mask

    cost = -np.log(np.maximum(mag, float(eps)))
    base = _dijkstra_min_cost(cost, allowed, src, dst)
    if base is None:
        return []

    results: List[Tuple[List[int], float]] = [(list(map(int, base)), _path_score(a, base))]
    if k == 1:
        return results

    # Candidates: (total_cost, path_nodes)
    candidates: List[Tuple[float, List[int]]] = []

    def path_cost(p: Sequence[int]) -> float:
        c = 0.0
        for u, v in zip(p[:-1], p[1:]):
            c += float(cost[int(u), int(v)])
        return float(c)

    A = [base]
    for kth in range(1, k):
        prev_path = A[kth - 1]
        for i in range(len(prev_path) - 1):
            spur_node = int(prev_path[i])
            root_path = list(map(int, prev_path[: i + 1]))

            # temporarily remove edges that would recreate previous root
            allowed_tmp = allowed.copy()
            for p in A:
                p = list(map(int, p))
                if len(p) > i and p[: i + 1] == root_path:
                    u = int(p[i])
                    v = int(p[i + 1])
                    allowed_tmp[u, v] = False

            # remove nodes in root_path except spur_node to keep loopless
            for rn in root_path[:-1]:
                allowed_tmp[int(rn), :] = False
                allowed_tmp[:, int(rn)] = False

            spur_path = _dijkstra_min_cost(cost, allowed_tmp, spur_node, dst)
            if spur_path is None:
                continue
            total_path = root_path[:-1] + list(map(int, spur_path))
            total_cost = path_cost(total_path)
            candidates.append((total_cost, total_path))

        if not candidates:
            break

        # pick best candidate (min cost), stable tie-break by node sequence
        candidates.sort(key=lambda x: (x[0], x[1]))
        best = candidates.pop(0)[1]
        A.append(best)
        results.append((list(map(int, best)), _path_score(a, best)))

    return results
