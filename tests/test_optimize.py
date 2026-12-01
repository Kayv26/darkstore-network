"""The MILP models must match brute-force enumeration on small random instances.

    python -m pytest -q
"""
import numpy as np
import pytest

from dsn import optimize as O


def instance(seed, I=14, J=8, density=0.3):
    rng = np.random.default_rng(seed)
    w = rng.integers(10, 200, I).astype(float)
    N = []
    for _ in range(I):
        s = np.flatnonzero(rng.random(J) < density)
        N.append(s if len(s) else np.array([rng.integers(J)]))
    return w, N, J


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("p", [1, 2, 3])
def test_max_coverage_equals_brute_force(seed, p):
    w, N, J = instance(seed)
    sol = O.max_coverage(w, N, J, p)
    best, _ = O.brute_force_coverage(w, N, J, p)
    assert len(sol.open_sites) == p
    assert sol.covered == pytest.approx(best)


@pytest.mark.parametrize("seed", range(8))
def test_greedy_never_beats_optimal(seed):
    w, N, J = instance(seed)
    for p in (1, 2, 3):
        assert O.greedy_coverage(w, N, J, p).covered <= O.max_coverage(w, N, J, p).covered + 1e-6


@pytest.mark.parametrize("seed", range(4))
def test_greedy_path_matches_single_greedy_runs(seed):
    w, N, J = instance(seed)
    path = O.greedy_path(w, N, J, 4)
    for p in range(1, 5):
        assert path[p - 1] == pytest.approx(O.greedy_coverage(w, N, J, p).covered)


@pytest.mark.parametrize("seed", range(6))
def test_min_stores_meets_target_with_fewest_sites(seed):
    w, N, J = instance(seed)
    target = 0.7
    sol = O.min_stores(w, N, J, target)
    assert sol.share >= target - 1e-9
    k = len(sol.open_sites)
    if k > 1:   # one fewer store cannot reach the target
        best, _ = O.brute_force_coverage(w, N, J, k - 1)
        assert best / w.sum() < target


@pytest.mark.parametrize("seed", range(6))
def test_capacitated_respects_capacity_and_demand(seed):
    w, N, J = instance(seed)
    cap = w.sum() / 5
    sol = O.capacitated(w, N, J, p=3, cap=cap)
    load = np.zeros(J)
    served = np.zeros(len(w))
    for (i, j), v in sol.assignment.items():
        assert j in N[i] and j in sol.open_sites
        load[j] += v
        served[i] += v
    assert (load <= cap + 1e-6).all() and (served <= w + 1e-6).all()
    # capacity can only reduce what is served vs the uncapacitated optimum
    assert sol.covered <= O.max_coverage(w, N, J, 3).covered + 1e-6


def test_profit_opens_nothing_when_stores_cannot_pay_back():
    w, N, J = instance(1)
    sol = O.profit(w, N, J, fixed_per_day=1e9, margin_per_order=1.0, cap=1e9)
    assert len(sol.open_sites) == 0


def test_profit_opens_store_when_it_pays():
    w, N, J = instance(2)
    sol = O.profit(w, N, J, fixed_per_day=1.0, margin_per_order=100.0, cap=1e9)
    assert sol.share > 0.99
