"""Hazard-curve tools: turn CDS spreads (insurance prices) into default probabilities."""

import numpy as np
from scipy.optimize import brentq


def par_spread_curve(end_times, hazards, T, r, R):
    """Fair yearly CDS price for a contract of length T.

    end_times : end of each period, e.g. [1, 3, 5]
    hazards   : yearly default rate in each period, e.g. [0.01, 0.018, 0.029]
    T         : length of the contract in years
    r         : risk-free interest rate (e.g. 0.03)
    R         : recovery rate (e.g. 0.40)
    """
    start = 0.0          # where the current period starts
    alive = 1.0          # chance the company is still alive at that start
    total_premium_value = 0.0
    total_protection_value = 0.0

    for end, lam in zip(end_times, hazards):
        if start >= T:               # the whole contract is already covered
            break
        end = min(end, T)            # do not go past the contract's maturity
        k = r + lam
        # value today of $1 per year in this period (paid only while alive)
        annuity = alive * np.exp(-r * start) * (1 - np.exp(-k * (end - start))) / k
        total_premium_value += annuity
        total_protection_value += (1 - R) * lam * annuity
        alive = alive * np.exp(-lam * (end - start))   # alive at the end of the period?
        start = end

    return total_protection_value / total_premium_value


def bootstrap_hazards(maturities, market_spreads, r, R):
    """Find one hazard rate per period so that every market spread is matched."""
    hazards = []                     # filled in one period at a time

    for i in range(len(maturities)):
        T = maturities[i]
        target = market_spreads[i]

        def gap(lam):
            trial = hazards + [lam]
            return par_spread_curve(maturities[:i + 1], trial, T, r, R) - target

        hazards.append(brentq(gap, 1e-8, 1.0))

    return hazards


def survival(t, end_times, hazards):
    """Chance the company is still alive at time t."""
    start = 0.0
    prob = 1.0
    for end, lam in zip(end_times, hazards):
        if t <= end:
            return prob * np.exp(-lam * (t - start))
        prob = prob * np.exp(-lam * (end - start))
        start = end
    return prob * np.exp(-hazards[-1] * (t - start))