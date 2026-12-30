"""Tranches: slices of a portfolio's losses, and how correlation changes the risk of each slice."""

import numpy as np
from scipy.stats import norm
from creditlib.vasicek import conditional_default_prob


def tranche_loss(L, a, d):
    """Share of a tranche [a, d] that is lost when the portfolio loses a share L of its value."""
    return np.minimum(np.maximum(L - a, 0.0), d - a) / (d - a)


def expected_tranche_loss_sim(default_times, horizon, lgd, a, d):
    """Average tranche loss over simulated scenarios."""
    L = lgd * (default_times <= horizon).mean(axis=1)     # portfolio loss in each scenario
    return tranche_loss(L, a, d).mean()


def expected_tranche_loss_vasicek(p, rho, lgd, a, d):
    """Same thing for a huge pool, using the Vasicek formula (adds up over every possible economy)."""
    y = np.linspace(-8, 8, 16001)                          # a fine grid of economies
    dy = y[1] - y[0]
    L = lgd * conditional_default_prob(p, rho, y)          # portfolio loss in each economy
    return np.sum(tranche_loss(L, a, d) * norm.pdf(y)) * dy