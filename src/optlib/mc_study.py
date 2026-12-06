"""Phase 4: speed of the vectorized engine, and how the error shrinks with paths.

Run from the project folder:  py scripts/mc_study.py
Saves mc_error.png next to where you run it.
"""
import time

import numpy as np
import matplotlib.pyplot as plt

from optlib.mc import mc_european, simulate_paths
from optlib.model import Stock, black_scholes, monte_carlo

S, K, T, r, sigma = 50, 52, 2, 0.05, 0.30

# 1. Speed: your old per-path loop vs the vectorized engine (same work: 2,000 paths x 252 steps)
t0 = time.perf_counter()
monte_carlo(Stock(S), sigma=sigma, r=r, delta_t=T / 252, n_steps=252, n_simulations=2000)
t_loop = time.perf_counter() - t0

t0 = time.perf_counter()
simulate_paths(S, T, r, sigma, 2000, 252, rng=np.random.default_rng(0))
t_vec = time.perf_counter() - t0
print(f"old loop: {t_loop:.3f} s   vectorized: {t_vec:.4f} s   speed-up: {t_loop / t_vec:.0f}x")

# 2. Standard error and actual error against Black-Scholes, as paths grow
bs = black_scholes(S, K, T, r, sigma, "put")
ns = np.array([1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000])
se, err = [], []
for n in ns:
    res = mc_european(S, K, T, r, sigma, "put", n_paths=n, seed=int(n))
    se.append(res.std_error)
    err.append(abs(res.price - bs))
    print(f"n = {n:>9,}  price {res.price:.4f}  SE {res.std_error:.4f}  |error| {abs(res.price - bs):.4f}")

plt.figure(figsize=(7, 4.5))
plt.loglog(ns, se, "o-", label="standard error")
plt.loglog(ns, err, "s:", label="|MC - Black-Scholes|")
plt.loglog(ns, se[0] * np.sqrt(ns[0] / ns), "k--", lw=0.8, label="1/sqrt(n) reference")
plt.xlabel("number of paths n"); plt.ylabel("dollars"); plt.legend()
plt.title("Monte Carlo error falls like 1/sqrt(n)")
plt.tight_layout(); plt.savefig("mc_error.png", dpi=120)
print("saved mc_error.png")