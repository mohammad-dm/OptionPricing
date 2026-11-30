import numpy as np

from optlib.market import PricingResult


def simulate_paths(S, T, r, sigma, n_paths, n_steps, q=0.0, mu=None, rng=None):
    """Stock paths on [0, T] with the exact lognormal step (Hull Ch 14).

    Drift r - q (risk-neutral world, for pricing) unless mu is given
    (real world, for 'where could the stock be' charts only).
    Returns an array of shape (n_paths, n_steps + 1); column 0 is S.
    """
    rng = rng or np.random.default_rng()
    dt = T / n_steps
    drift = (r - q) if mu is None else mu
    eps = rng.standard_normal((n_paths, n_steps))          # all random numbers at once
    log_inc = (drift - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * eps
    log_paths = np.cumsum(log_inc, axis=1)                  # add up along each path
    log_paths = np.hstack([np.zeros((n_paths, 1)), log_paths])
    return S * np.exp(log_paths)


def mc_european(S, K, T, r, sigma, option_type="call", q=0.0,
                n_paths=100_000, n_steps=1, seed=None):
    """European option by Monte Carlo: price and its standard error (Hull Ch 21)."""
    rng = np.random.default_rng(seed)
    ST = simulate_paths(S, T, r, sigma, n_paths, n_steps, q, rng=rng)[:, -1]
    payoff = np.maximum(ST - K, 0.0) if option_type == "call" else np.maximum(K - ST, 0.0)
    pv = np.exp(-r * T) * payoff                             # discounted payoff per path
    return PricingResult(price=float(pv.mean()),
                         std_error=float(pv.std(ddof=1) / np.sqrt(n_paths)))