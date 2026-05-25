"""Tests for the statistical analysis primitives."""

import numpy as np
import pytest

from driveeval.stats.bootstrap import bootstrap_ci, cis_overlap
from driveeval.stats.mann_whitney import mann_whitney_u
from driveeval.stats.regression import detect_regressions


def test_bootstrap_ci_recovers_median():
    rng = np.random.default_rng(0)
    data = rng.normal(loc=5.0, scale=1.0, size=200)
    result = bootstrap_ci(data, n_resamples=1000, rng=rng)
    assert abs(result.point_estimate - 5.0) < 0.2
    assert result.lower < result.point_estimate < result.upper


def test_bootstrap_ci_empty():
    result = bootstrap_ci(np.array([]), n_resamples=100)
    assert np.isnan(result.point_estimate)
    assert np.isnan(result.lower)


def test_cis_overlap():
    rng = np.random.default_rng(0)
    a = bootstrap_ci(rng.normal(0, 1, 200), rng=rng)
    b = bootstrap_ci(rng.normal(0, 1, 200), rng=rng)
    assert cis_overlap(a, b)

    c = bootstrap_ci(rng.normal(10, 1, 200), rng=rng)
    assert not cis_overlap(a, c)


def test_mann_whitney_detects_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 100)
    b = rng.normal(1, 1, 100)
    result = mann_whitney_u(a, b)
    assert result.is_significant
    # b is stochastically larger → effect_size should be negative (a < b).
    assert result.effect_size < 0


def test_mann_whitney_no_shift():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 100)
    b = rng.normal(0, 1, 100)
    result = mann_whitney_u(a, b)
    assert not result.is_significant
    assert abs(result.effect_size) < 0.3


def test_detect_regressions_basic():
    rng = np.random.default_rng(0)
    a_samples = {("ttc", "highway_cruise"): rng.normal(5.0, 0.5, 100)}
    b_samples = {("ttc", "highway_cruise"): rng.normal(3.0, 0.5, 100)}  # TTC dropped → regression

    reports = detect_regressions(a_samples, b_samples)
    assert len(reports) == 1
    # TTC is "higher is better" → drop should flag a regression.
    assert reports[0].flagged
    assert reports[0].direction == "regression"
