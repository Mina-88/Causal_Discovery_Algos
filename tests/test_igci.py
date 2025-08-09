import numpy as np
import pytest

from src.igci.igci import x_to_y_direction

def _quad_pair(seed=0, n=600, sigma=0.05):
    rng = np.random.default_rng(seed)
    x = rng.random(n)
    y = x**2 + rng.normal(0, sigma, size=n)
    return x, y

def _antitone_pair(seed=0, n=600, sigma=0.05):
    rng = np.random.default_rng(seed)
    x = rng.random(n)
    y = -np.exp(x) + rng.normal(0, sigma, size=n)
    return x, y

def test_quadratic_prefers_x_to_y_majority():
    wins = 0
    for s in range(5):
        x, y = _quad_pair(seed=s, sigma=0.05)
        decision = x_to_y_direction(x, y)
        wins += bool(decision)  # True means X->Y
    assert wins >= 4  # majority over 5 seeds

def test_antitone_prefers_x_to_y_majority():
    wins = 0
    for s in range(5):
        x, y = _antitone_pair(seed=s, sigma=0.05)
        decision = x_to_y_direction(x, y)
        wins += bool(decision)
    assert wins >= 4

def test_permutation_invariance_decision():
    rng = np.random.default_rng(42)
    x, y = _quad_pair(seed=7, sigma=0.03)
    idx = rng.permutation(x.size)
    d1 = x_to_y_direction(x, y)
    d2 = x_to_y_direction(x[idx], y[idx])
    assert d1 == d2

def test_constant_x_raises():
    x = np.ones(100)
    y = np.linspace(0, 1, 100)
    with pytest.raises(Exception):
        _ = x_to_y_direction(x, y)
