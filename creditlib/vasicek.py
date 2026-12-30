"""Vasicek formulas: what a huge pool of companies sharing one economy does, in closed form."""

import numpy as np
from scipy.stats import norm


def conditional_default_prob(p, rho, y):
    """Default probability of each company if the economy is at level y (low y = bad economy)."""
    c = norm.ppf(p)                                    # default threshold for the health score
    return norm.cdf((c - np.sqrt(rho) * y) / np.sqrt(1 - rho))


def loss_rate_cdf(x, p, rho):
    """Chance that the share of companies defaulting is at most x (huge pool)."""
    c = norm.ppf(p)
    return norm.cdf((np.sqrt(1 - rho) * norm.ppf(x) - c) / np.sqrt(rho))


def loss_rate_quantile(q, p, rho):
    """The default share that is exceeded only with probability 1 - q (huge pool)."""
    c = norm.ppf(p)
    return norm.cdf((c + np.sqrt(rho) * norm.ppf(q)) / np.sqrt(1 - rho))