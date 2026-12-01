"""Dark-store siting models, solved exactly with HiGHS (scipy.optimize.milp).

Notation
  i in I : demand cells (H3 hexagons) with daily demand w_i
  j in J : candidate store sites
  N_i    : sites that can reach cell i within the ride-time budget
  x_j    : 1 if a store opens at site j          (binary)
  y_i    : share of cell i that is covered        (continuous 0..1, integral at optimum)
  a_ij   : orders/day of cell i served by store j (continuous, capacitated model)

Models
  max_coverage(p)            maximise covered demand with exactly p stores            (MCLP)
  min_stores(target)         fewest stores that cover >= target share of demand       (set covering)
  capacitated(p, cap)        like MCLP, but each store serves at most `cap` orders/day
  profit(fixed, margin, cap) choose the number AND location of stores to maximise daily profit
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, hstack, vstack, csr_matrix


@dataclass
class Solution:
    open_sites: np.ndarray          # indices of opened sites
    covered: float                  # demand covered (orders/day)
    share: float                    # covered / total demand
    objective: float
    status: str
    assignment: dict | None = None  # (i, j) -> orders/day, capacitated models only


def _incidence(N: list[np.ndarray], n_sites: int) -> csr_matrix:
    """Sparse matrix A (|I| x |J|) with A[i, j] = 1 if site j covers cell i."""
    rows = np.concatenate([np.full(len(s), i) for i, s in enumerate(N)]) if N else np.array([], int)
    cols = np.concatenate(N) if N else np.array([], int)
    return coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(N), n_sites)).tocsr()


def _solve(c, A, lb, ub, integrality, bounds, time_limit):
    res = milp(c=c, constraints=LinearConstraint(A, lb, ub), integrality=integrality, bounds=bounds,
               options={"time_limit": time_limit, "mip_rel_gap": 1e-6, "disp": False})
    if res.x is None:
        raise RuntimeError(f"solver failed: {res.message}")
    return res


def max_coverage(w: np.ndarray, N: list[np.ndarray], n_sites: int, p: int, time_limit: float = 120) -> Solution:
    I, J = len(w), n_sites
    A = _incidence(N, J)
    # variables [x (J), y (I)];  maximise w.y  ->  minimise -w.y
    c = np.concatenate([np.zeros(J), -w])
    link = hstack([-A, coo_matrix(np.eye(I))])                 # y_i - sum_j A_ij x_j <= 0
    card = hstack([csr_matrix(np.ones((1, J))), csr_matrix((1, I))])
    Acon = vstack([link, card]).tocsr()
    lb = np.concatenate([np.full(I, -np.inf), [p]])
    ub = np.concatenate([np.zeros(I), [p]])
    integ = np.concatenate([np.ones(J), np.zeros(I)])
    res = _solve(c, Acon, lb, ub, integ, Bounds(0, 1), time_limit)
    x = np.round(res.x[:J]).astype(int)
    cov = float((w * np.minimum(1, A @ x)).sum())
    return Solution(np.flatnonzero(x), cov, cov / w.sum(), -res.fun, res.message)


def min_stores(w: np.ndarray, N: list[np.ndarray], n_sites: int, target: float,
               time_limit: float = 120) -> Solution:
    I, J = len(w), n_sites
    A = _incidence(N, J)
    c = np.concatenate([np.ones(J), np.zeros(I)])               # minimise number of stores
    link = hstack([-A, coo_matrix(np.eye(I))])
    demand = hstack([csr_matrix((1, J)), csr_matrix(w.reshape(1, -1))])   # w.y >= target * W
    Acon = vstack([link, demand]).tocsr()
    lb = np.concatenate([np.full(I, -np.inf), [target * w.sum() - 1e-6]])
    ub = np.concatenate([np.zeros(I), [np.inf]])
    integ = np.concatenate([np.ones(J), np.zeros(I)])
    res = _solve(c, Acon, lb, ub, integ, Bounds(0, 1), time_limit)
    x = np.round(res.x[:J]).astype(int)
    cov = float((w * np.minimum(1, A @ x)).sum())
    return Solution(np.flatnonzero(x), cov, cov / w.sum(), res.fun, res.message)


def _capacitated(w, N, n_sites, cap, p=None, fixed=None, margin=None, time_limit=300):
    """Shared builder. Variables [x (J), a (pairs)]."""
    I, J = len(w), n_sites
    pairs = [(i, j) for i, s in enumerate(N) for j in s]
    P = len(pairs)
    pi = np.array([i for i, _ in pairs], dtype=int)
    pj = np.array([j for _, j in pairs], dtype=int)
    k = np.arange(P)
    # sum_j a_ij <= w_i
    demand = hstack([csr_matrix((I, J)), coo_matrix((np.ones(P), (pi, k)), shape=(I, P))])
    # sum_i a_ij - cap * x_j <= 0
    capc = hstack([coo_matrix(-cap * np.eye(J)), coo_matrix((np.ones(P), (pj, k)), shape=(J, P))])
    # a_ij - w_i x_j <= 0   (strengthening: no flow to closed sites)
    link = hstack([coo_matrix((-w[pi], (k, pj)), shape=(P, J)), coo_matrix(np.eye(P))])
    blocks, lb, ub = [demand, capc, link], [np.full(I, -np.inf), np.full(J, -np.inf), np.full(P, -np.inf)], \
        [w.copy(), np.zeros(J), np.zeros(P)]
    if p is not None:
        blocks.append(hstack([csr_matrix(np.ones((1, J))), csr_matrix((1, P))]))
        lb.append([p]); ub.append([p])
    Acon = vstack(blocks).tocsr()
    if fixed is None:
        c = np.concatenate([np.zeros(J), -np.ones(P)])                      # max served orders
    else:
        c = np.concatenate([np.full(J, fixed), -margin * np.ones(P)])       # max margin*orders - fixed*stores
    integ = np.concatenate([np.ones(J), np.zeros(P)])
    ubnd = np.concatenate([np.ones(J), w[pi]])
    res = _solve(c, Acon, np.concatenate(lb), np.concatenate(ub), integ, Bounds(0, ubnd), time_limit)
    x = np.round(res.x[:J]).astype(int)
    a = res.x[J:]
    assign = {(int(pi[t]), int(pj[t])): float(a[t]) for t in np.flatnonzero(a > 1e-6)}
    served = float(a.sum())
    return Solution(np.flatnonzero(x), served, served / w.sum(), -res.fun, res.message, assign)


def capacitated(w, N, n_sites, p: int, cap: float, time_limit: float = 300) -> Solution:
    return _capacitated(w, N, n_sites, cap, p=p, time_limit=time_limit)


def profit(w, N, n_sites, fixed_per_day: float, margin_per_order: float, cap: float,
           time_limit: float = 300) -> Solution:
    return _capacitated(w, N, n_sites, cap, fixed=fixed_per_day, margin=margin_per_order, time_limit=time_limit)


# --- reference implementations (for tests and for the "greedy vs optimal" comparison) -------------
def greedy_coverage(w, N, n_sites, p):
    """Classic greedy heuristic: repeatedly open the site adding the most uncovered demand."""
    A = _incidence(N, n_sites).tocsc()
    covered = np.zeros(len(w), bool)
    chosen = []
    for _ in range(p):
        gains = np.array([w[A[:, j].indices[~covered[A[:, j].indices]]].sum() for j in range(n_sites)])
        gains[chosen] = -1
        j = int(gains.argmax())
        chosen.append(j)
        covered[A[:, j].indices] = True
    cov = float(w[covered].sum())
    return Solution(np.array(sorted(chosen)), cov, cov / w.sum(), cov, "greedy")


def greedy_path(w, N, n_sites, p_max) -> np.ndarray:
    """Covered demand after each greedy step 1..p_max (greedy is nested, so one run gives the whole curve)."""
    A = _incidence(N, n_sites).tocsc()
    covered = np.zeros(len(w), bool)
    chosen, out = [], []
    for _ in range(p_max):
        gains = np.array([w[A[:, j].indices[~covered[A[:, j].indices]]].sum() for j in range(n_sites)])
        gains[chosen] = -1
        j = int(gains.argmax())
        chosen.append(j)
        covered[A[:, j].indices] = True
        out.append(float(w[covered].sum()))
    return np.array(out)


def brute_force_coverage(w, N, n_sites, p):
    A = _incidence(N, n_sites).toarray()
    best = (-1, None)
    for combo in combinations(range(n_sites), p):
        cov = (w * (A[:, combo].sum(1) > 0)).sum()
        if cov > best[0]:
            best = (cov, combo)
    return best
