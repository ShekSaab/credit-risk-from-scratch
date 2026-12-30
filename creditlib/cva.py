"""CVA: the price of the risk that a trading partner defaults while owing us money."""

import numpy as np
from scipy.stats import norm
from creditlib.hazard import survival
from creditlib.copula import build_danger_meter, default_time


def simulate_exposure_paths(sigma, times, n_paths, seed=1):
    """Simulate how the value of our trades moves over time (a random walk).

    sigma : size of the yearly swings in value (e.g. 10 = typical move of 10 per sqrt-year)
    times : the dates we look at, e.g. monthly dates up to 5 years
    Returns an array of shape (n_paths, len(times)).
    """
    rng = np.random.default_rng(seed)
    steps = np.diff(np.concatenate([[0.0], times]))                    # time between dates
    shocks = rng.standard_normal((n_paths, len(times))) * np.sqrt(steps)
    return sigma * np.cumsum(shocks, axis=1)


def expected_exposure(paths):
    """Average of 'what the other side owes us' (value if positive, otherwise zero), at each date."""
    return np.maximum(paths, 0.0).mean(axis=0)


def analytic_expected_exposure(sigma, t):
    """The same thing worked out exactly with maths: sigma * sqrt(t) / sqrt(2 * pi)."""
    return sigma * np.sqrt(t) / np.sqrt(2 * np.pi)


def cva_independent(ee, times, maturities, hazards, r, R, ee_start=0.0):
    """CVA when default and exposure are unrelated.

    For each period: loss if default = (1 - R) x average exposure, weighted by the chance of
    defaulting in that period, and discounted back to today.
    """
    grid = np.concatenate([[0.0], times])
    ee_all = np.concatenate([[ee_start], ee])
    alive = np.array([survival(t, maturities, hazards) for t in grid])
    default_prob = alive[:-1] - alive[1:]                  # chance of defaulting in each period
    mid = 0.5 * (grid[:-1] + grid[1:])                     # middle of each period
    avg_ee = 0.5 * (ee_all[:-1] + ee_all[1:])              # average exposure in each period
    return (1 - R) * np.sum(np.exp(-r * mid) * avg_ee * default_prob)


def cva_wrong_way(paths, times, sigma, w, maturities, hazards, r, R, seed=2):
    """CVA when the counterparty is more likely to default when we are owed more.

    w : strength of the link (0 = none, 0.6 = strong)
    Returns (CVA, chance the counterparty defaults before the last date).
    """
    n = paths.shape[0]
    T = times[-1]
    rng = np.random.default_rng(seed)

    Z = paths[:, -1] / (sigma * np.sqrt(T))                # where the exposure ends up (bell-curve scale)
    eps = rng.standard_normal(n)                           # the counterparty's own luck
    A = -w * Z + np.sqrt(1 - w ** 2) * eps                 # health score: high exposure -> low health
    u = norm.cdf(A)
    knots, danger = build_danger_meter(maturities, hazards)
    tau = default_time(u, knots, danger)                   # default times from the CDS curve

    hit = tau <= T                                         # defaults before the last date

    grid = np.concatenate([[0.0], times])                  # value of our trades at the moment of default
    vals = np.concatenate([np.zeros((n, 1)), paths], axis=1)
    idx = np.clip(np.searchsorted(grid, tau, side="right") - 1, 0, len(grid) - 2)
    rows = np.arange(n)
    weight = np.clip((tau - grid[idx]) / (grid[idx + 1] - grid[idx]), 0.0, 1.0)
    V_tau = vals[rows, idx] + weight * (vals[rows, idx + 1] - vals[rows, idx])

    loss = hit * (1 - R) * np.exp(-r * tau) * np.maximum(V_tau, 0.0)
    return loss.mean(), hit.mean()