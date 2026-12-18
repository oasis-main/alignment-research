"""AR-015: is the asymmetry of semantic similarity a potential, local cycles, or global cycles?

Pre-registration draft: hodge_preference_geometry/PREREG_DRAFT_H_ASYMMETRY_2026-12-18.md.
Author: Claude Code, 2026-12-18. Not locked. No data pulled, no scored run.

Input: a directed score s(a, b) on a set of observed ordered pairs. The flow on the undirected
edge {a, b} (a < b) is f(a, b) = s(a, b) - s(b, a). On the clique complex of the observed graph
(every 3-clique of observed edges is a triangle), the flow splits into three orthogonal parts:

    f = B0 phi  (gradient)  +  B1^T psi  (curl)  +  h  (harmonic)

B0 is the edge-vertex incidence matrix and B1 the triangle-edge incidence matrix. This module
computes each part as an exact orthogonal projection with dense least squares. It does not use
`DiscreteHodgeRank.decompose`, for two reasons found on 2026-12-18:
  1. That method calls scipy `cg(..., tol=...)`, which fails under the pinned scipy 1.18.
  2. Its harmonic part is projected on at most 10 eigenvectors of L1, so it under-counts the
     harmonic share on any graph with more than 10 independent cycles (6 x 6 grid: 0.186 against
     the exact 0.419, with 0.233 wrongly put in curl although the grid has no triangles).

A complete graph has no harmonic part (its clique complex has no holes). H2 can only be tested
on a sparse graph, for example the observed cue-response pairs of a free-association norm.

Nulls (the graph, and so B0 and B1, stay fixed unless stated):
  sign_flip   each edge's flow sign is flipped with probability 1/2
  rewire      the same number of edges is redrawn at random over the same vertices (degree
              sequence not kept), with the observed |f| values reassigned at random
  density     the flow of a scalar potential alone: f = d(b) - d(a) with d a k-NN density score
              (the dumbest baseline for neighbour-rank asymmetry; see the hubness literature)
"""
from __future__ import annotations

import numpy as np


def edges_from_scores(scores: dict) -> tuple[list, np.ndarray]:
    """scores: {(a, b): s(a, b)}. Keeps pairs observed in both directions. A pair seen in one
    direction only counts the missing direction as 0 if `scores` holds it explicitly; otherwise
    the pair is dropped. Returns (edges (a, b) with a < b, flow f)."""
    edges, f = [], []
    for (a, b), s in scores.items():
        if a < b and (b, a) in scores:
            edges.append((a, b))
            f.append(s - scores[(b, a)])
    return edges, np.array(f, float)


def triangles(n: int, edges: list) -> list:
    adj = [set() for _ in range(n)]
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    out = []
    for a, b in edges:
        for c in adj[a] & adj[b]:
            if c > b:
                out.append((a, b, c))
    return out


def incidence(n: int, edges: list, tris: list) -> tuple[np.ndarray, np.ndarray]:
    m = len(edges)
    B0 = np.zeros((m, n))
    idx = {}
    for e, (a, b) in enumerate(edges):
        B0[e, a], B0[e, b] = -1.0, 1.0      # (B0 phi)[a, b] = phi[b] - phi[a]
        idx[(a, b)] = e
    B1 = np.zeros((len(tris), m))
    for t, (a, b, c) in enumerate(tris):    # boundary (a,b) + (b,c) - (a,c)
        B1[t, idx[(a, b)]] = 1.0
        B1[t, idx[(b, c)]] = 1.0
        B1[t, idx[(a, c)]] = -1.0
    return B0, B1


def project(A: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Orthogonal projection of f onto the column space of A."""
    if A.size == 0:
        return np.zeros_like(f)
    x = np.linalg.lstsq(A, f, rcond=None)[0]
    return A @ x


def decompose(n: int, edges: list, f: np.ndarray) -> dict:
    tris = triangles(n, edges)
    B0, B1 = incidence(n, edges, tris)
    grad = project(B0, f)
    curl = project(B1.T, f) if tris else np.zeros_like(f)
    harm = f - grad - curl
    E = float(f @ f)
    m, c = len(edges), n_components(n, edges)
    rank_b1 = int(np.linalg.matrix_rank(B1)) if tris else 0
    return {
        "gradient": grad, "curl": curl, "harmonic": harm,
        "shares": {k: (float(v @ v) / E if E > 0 else 0.0)
                   for k, v in (("gradient", grad), ("curl", curl), ("harmonic", harm))},
        "n_vertices": n, "n_edges": m, "n_triangles": len(tris),
        "dim_harmonic": m - (n - c) - rank_b1,   # first Betti number of the clique complex
    }


def n_components(n: int, edges: list) -> int:
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        parent[find(a)] = find(b)
    used = {v for e in edges for v in e}
    return len({find(v) for v in used}) + (n - len(used))


# ---------------------------------------------------------------------------
# Nulls and baselines
# ---------------------------------------------------------------------------


def sign_flip_null(n, edges, f, rng, n_draws=1000) -> dict:
    """Distribution of the three shares when each edge sign is flipped at random. Graph fixed."""
    out = {"gradient": [], "curl": [], "harmonic": []}
    tris = triangles(n, edges)
    B0, B1 = incidence(n, edges, tris)
    P0 = B0 @ np.linalg.pinv(B0)
    P1 = B1.T @ np.linalg.pinv(B1.T) if tris else np.zeros((len(edges), len(edges)))
    E = float(f @ f)
    for _ in range(n_draws):
        g = f * rng.choice([-1.0, 1.0], len(f))
        gr, cu = P0 @ g, P1 @ g
        ha = g - gr - cu
        out["gradient"].append(gr @ gr / E)
        out["curl"].append(cu @ cu / E)
        out["harmonic"].append(ha @ ha / E)
    return {k: np.array(v) for k, v in out.items()}


def rewire_null(n, edges, f, rng, n_draws=200) -> dict:
    """Same vertex count and edge count; edges redrawn uniformly; |f| values reassigned with
    random signs. Tests whether the observed edge pattern itself drives the shares."""
    all_pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    out = {"gradient": [], "curl": [], "harmonic": []}
    for _ in range(n_draws):
        pick = rng.choice(len(all_pairs), len(edges), replace=False)
        e2 = [all_pairs[i] for i in sorted(pick)]
        g = rng.permutation(np.abs(f)) * rng.choice([-1.0, 1.0], len(f))
        s = decompose(n, e2, g)["shares"]
        for k in out:
            out[k].append(s[k])
    return {k: np.array(v) for k, v in out.items()}


def knn_density(X: np.ndarray, k: int = 10) -> np.ndarray:
    """Mean cosine similarity of each item to its k nearest neighbours."""
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    S = Xn @ Xn.T
    np.fill_diagonal(S, -np.inf)
    return np.sort(S, axis=1)[:, -k:].mean(1)


def neighbour_rank_scores(X: np.ndarray, pairs: list) -> dict:
    """s(a, b) = - rank of b among a's neighbours by cosine (1 = nearest). Directional."""
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    S = Xn @ Xn.T
    np.fill_diagonal(S, -np.inf)
    order = np.argsort(-S, axis=1)
    rank = np.empty_like(order)
    rows = np.arange(len(X))[:, None]
    rank[rows, order] = np.arange(1, len(X) + 1)[None, :]
    out = {}
    for a, b in pairs:
        out[(a, b)] = -float(rank[a, b])
        out[(b, a)] = -float(rank[b, a])
    return out


def density_flow(edges: list, d: np.ndarray) -> np.ndarray:
    """Flow of the density potential alone: pure gradient by construction."""
    return np.array([d[b] - d[a] for a, b in edges])


def potential_correlation(phi: np.ndarray, covariate: np.ndarray) -> float:
    """Spearman correlation between the fitted potential and a covariate (frequency, norm,
    hubness, density)."""
    from scipy.stats import spearmanr
    return float(spearmanr(phi, covariate).statistic)


def fitted_potential(n: int, edges: list, f: np.ndarray) -> np.ndarray:
    B0, _ = incidence(n, edges, [])
    phi = np.linalg.lstsq(B0, f, rcond=None)[0]
    return phi - phi.mean()
