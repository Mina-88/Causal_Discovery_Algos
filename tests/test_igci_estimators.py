import numpy as np
import pytest

from src.igci import *

def test_monotone_returns_finite():
    rng = np.random.default_rng(0)
    x = rng.random(600)
    y = x**2 + rng.normal(0, 0.05, size=x.size)
    s = slope_integral_estimator(x, y)
    assert np.isfinite(s)

def test_antitone_returns_finite():
    rng = np.random.default_rng(1)
    x = rng.random(600)
    y = -np.exp(x) + rng.normal(0, 0.05, size=x.size)
    s = slope_integral_estimator(x, y)
    assert np.isfinite(s)

def test_permutation_invariance():
    rng = np.random.default_rng(2)
    x = rng.random(500)
    y = x**2 + rng.normal(0, 0.02, size=x.size)
    idx = rng.permutation(x.size)
    s1 = slope_integral_estimator(x, y)
    s2 = slope_integral_estimator(x[idx], y[idx])
    assert np.isclose(s1, s2, rtol=0, atol=1e-10)

def test_zero_dx_handling_no_crash():
    # duplicate some x values to create zero diffs
    rng = np.random.default_rng(3)
    x = np.concatenate([np.zeros(5), np.linspace(0, 1, 100)])
    y = x + rng.normal(0, 1e-3, size=x.size)
    s = slope_integral_estimator(x, y)
    # Either finite or NaN if all segments dropped; but no exception.
    assert (np.isfinite(s)) or np.isnan(s)

def test_constant_x_yields_nan():
    x = np.ones(50)
    y = np.linspace(0, 1, 50)
    s = slope_integral_estimator(x, y)
    assert np.isnan(s)
