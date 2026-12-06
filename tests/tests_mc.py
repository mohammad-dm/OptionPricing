import numpy as np
import pytest

from optlib.mc import mc_european, simulate_paths
from optlib.model import black_scholes


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("K", [40, 52, 70])
@pytest.mark.parametrize("q", [0.0, 0.03])
def test_within_3_standard_errors_of_black_scholes(kind, K, q):
    res = mc_european(50, K, 2, 0.05, 0.30, kind, q, n_paths=200_000, seed=1)
    bs = black_scholes(50, K, 2, 0.05, 0.30, kind, q)
    assert abs(res.price - bs) < 3 * res.std_error


def test_standard_error_halves_when_paths_quadruple():
    se1 = mc_european(50, 52, 2, 0.05, 0.30, "put", n_paths=100_000, seed=2).std_error
    se4 = mc_european(50, 52, 2, 0.05, 0.30, "put", n_paths=400_000, seed=3).std_error
    assert se4 / se1 == pytest.approx(0.5, rel=0.05)


def test_same_seed_same_answer():
    a = mc_european(50, 52, 2, 0.05, 0.30, "call", seed=42).price
    b = mc_european(50, 52, 2, 0.05, 0.30, "call", seed=42).price
    assert a == b


def test_discounted_stock_is_a_martingale():
    # risk-neutral world: E[e^{-(r-q)T} S_T] = S_0
    ST = simulate_paths(50, 2, 0.05, 0.30, 200_000, 1, q=0.02, rng=np.random.default_rng(4))[:, -1]
    x = np.exp(-(0.05 - 0.02) * 2) * ST
    assert abs(x.mean() - 50) < 3 * x.std(ddof=1) / np.sqrt(len(x))


def test_number_of_steps_does_not_matter_for_european():
    one = mc_european(50, 52, 2, 0.05, 0.30, "put", n_paths=100_000, n_steps=1, seed=5)
    many = mc_european(50, 52, 2, 0.05, 0.30, "put", n_paths=100_000, n_steps=50, seed=6)
    bs = black_scholes(50, 52, 2, 0.05, 0.30, "put")
    assert abs(one.price - bs) < 3 * one.std_error
    assert abs(many.price - bs) < 3 * many.std_error