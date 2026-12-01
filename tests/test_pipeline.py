"""Tests for the pieces of the pipeline that turn travel times into coverage."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import run_network as RN  # noqa: E402


def test_coverage_sets_respect_budget_and_are_nested():
    tt = {(0, 0): 0.0, (1, 0): 300.0, (1, 1): 500.0, (2, 1): 420.0, (2, 0): 421.0}
    n5 = RN.coverage_sets(tt, 3, 5 * 60)
    n7 = RN.coverage_sets(tt, 3, 7 * 60)
    assert [list(x) for x in n5] == [[0], [0], []]
    assert [list(x) for x in n7] == [[0], [0], [1]]          # 420 s is inside a 7-minute budget, 421 s is not
    for a, b in zip(n5, n7):                                   # a looser budget never covers less
        assert set(a) <= set(b)


def test_offpeak_scaling_only_relaxes_coverage():
    tt = {(0, 0): 400.0, (1, 0): 560.0, (2, 0): 700.0}
    peak = RN.coverage_sets(tt, 3, 420)
    off = RN.coverage_sets({k: v / 1.45 for k, v in tt.items()}, 3, 420)
    assert sum(len(x) for x in off) >= sum(len(x) for x in peak)
    assert [len(x) for x in off] == [1, 1, 0]                 # 560/1.45 = 386 s in; 700/1.45 = 483 s out


def test_covered_mask():
    N = [np.array([0, 2]), np.array([1]), np.array([], dtype=int)]
    assert RN.covered_mask(N, [2]).tolist() == [True, False, False]
