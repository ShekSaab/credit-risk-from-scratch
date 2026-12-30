"""Merton model: treat a company's shares as a call option on its assets, and read default risk from it."""

import numpy as np
from scipy.stats import norm
from scipy.optimize import fsolve


def merton_values(V0, D, r, sigma_V, T, mu=None):
    """Everything the Merton model says about a company.

    V0      : value of the company's assets today
    D       : face value of the debt, due at time T
    r       : risk-free interest rate
    sigma_V : yearly volatility of the assets
    T       : years until the debt is due
    mu      : real-world yearly growth of the assets (optional)
    """
    d1 = (np.log(V0 / D) + (r + 0.5 * sigma_V ** 2) * T) / (sigma_V * np.sqrt(T))
    d2 = d1 - sigma_V * np.sqrt(T)
    equity = V0 * norm.cdf(d1) - D * np.exp(-r * T) * norm.cdf(d2)    # shares = call option
    debt = V0 - equity                                                # what the lenders' claim is worth
    out = {
        "d1": d1,
        "d2": d2,
        "equity": equity,
        "debt": debt,
        "pd_risk_neutral": norm.cdf(-d2),
        "spread": -np.log(debt / D) / T - r,                          # bond yield minus risk-free
    }
    if mu is not None:
        dd = (np.log(V0 / D) + (mu - 0.5 * sigma_V ** 2) * T) / (sigma_V * np.sqrt(T))
        out["distance_to_default"] = dd
        out["pd_real_world"] = norm.cdf(-dd)
    return out


def calibrate(E0, sigma_E, D, r, T):
    """Find asset value V0 and asset volatility sigma_V from the share price and share volatility."""
    def equations(x):
        V0, sigma_V = x
        m = merton_values(V0, D, r, sigma_V, T)
        return [
            m["equity"] - E0,                                         # shares must be worth E0
            norm.cdf(m["d1"]) * sigma_V * V0 - sigma_E * E0,          # share volatility must match
        ]

    guess = [E0 + D, sigma_E * E0 / (E0 + D)]
    V0, sigma_V = fsolve(equations, guess)
    return V0, sigma_V