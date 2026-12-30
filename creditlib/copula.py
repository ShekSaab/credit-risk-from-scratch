"""One-factor Gaussian copula: simulate default times for many companies that share one economy."""

import numpy as np
from scipy.stats import norm, t as student_t


def build_danger_meter(maturities, hazards):
    """Running total of 'danger' (hazard x time) at the start of the curve and at each maturity.

    Returns (times, danger): both arrays start at 0.
    """
    times = np.array([0.0] + list(maturities))
    danger = np.concatenate([[0.0], np.cumsum(np.array(hazards) * np.diff(times))])
    return times, danger


def default_time(u, times, danger):
    """Turn a percentile u (between 0 and 1) into a default time, using the danger meter.

    Default times beyond the last maturity are reported as that last maturity.
    """
    needed = -np.log(1 - u)                  # the random trigger level
    return np.interp(needed, danger, times)  # the time the meter reaches it


def simulate_default_times(maturities, hazards, n_names, n_sims, rho, seed=42):
    """Simulate default times: array of shape (n_sims, n_names).

    rho : how much of each company's health comes from the shared economy (0 to 1)
    """
    rng = np.random.default_rng(seed)
    Y = rng.standard_normal((n_sims, 1))             # the economy: one number per scenario
    eps = rng.standard_normal((n_sims, n_names))     # each company's own luck
    A = np.sqrt(rho) * Y + np.sqrt(1 - rho) * eps    # health score
    u = norm.cdf(A)                                  # percentile
    times, danger = build_danger_meter(maturities, hazards)
    return default_time(u, times, danger)


def simulate_default_times_t(maturities, hazards, n_names, n_sims, rho, nu, seed=42):
    """Same as above, but with a heavier-tailed link between companies (Student-t copula).

    nu : 'degrees of freedom'. Small nu (like 4) = heavy tails, big nu (like 1000) = almost the normal case.
    """
    rng = np.random.default_rng(seed)
    Y = rng.standard_normal((n_sims, 1))
    eps = rng.standard_normal((n_sims, n_names))
    A = np.sqrt(rho) * Y + np.sqrt(1 - rho) * eps    # same health score as before
    W = rng.chisquare(nu, size=(n_sims, 1))          # one 'panic level' per scenario, shared by everyone
    X = A / np.sqrt(W / nu)                          # small W (panic) magnifies every score
    u = student_t.cdf(X, df=nu)                      # percentile
    times, danger = build_danger_meter(maturities, hazards)
    return default_time(u, times, danger)