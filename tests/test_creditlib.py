"""Checks: each one re-runs a piece of the project and compares it with the number we saw in the notebooks."""

import numpy as np

from creditlib.hazard import bootstrap_hazards, par_spread_curve, survival
from creditlib.copula import simulate_default_times, simulate_default_times_t
from creditlib.vasicek import conditional_default_prob, loss_rate_quantile
from creditlib.tranches import tranche_loss, expected_tranche_loss_vasicek
from creditlib.merton import merton_values, calibrate
from creditlib.cva import (analytic_expected_exposure, cva_independent,
                           simulate_exposure_paths, cva_wrong_way)

# The same inputs as in the notebooks
r, R = 0.03, 0.40
MATURITIES = [1, 3, 5, 7, 10]
SPREADS = [0.0060, 0.0090, 0.0120, 0.0140, 0.0150]
HAZARDS = bootstrap_hazards(MATURITIES, SPREADS, r, R)
P5 = 1 - survival(5, MATURITIES, HAZARDS)        # 5-year default probability


def test_hazards_match_the_notebook():
    assert np.allclose(HAZARDS, [0.01000, 0.01767, 0.02853, 0.03353, 0.03025], atol=2e-5)


def test_curve_reprices_every_market_spread():
    for T, s in zip(MATURITIES, SPREADS):
        assert abs(par_spread_curve(MATURITIES, HAZARDS, T, r, R) - s) < 1e-9


def test_five_year_default_probability():
    assert round(P5, 4) == 0.0973


def test_copula_keeps_each_companys_default_chance():
    tau = simulate_default_times(MATURITIES, HAZARDS, 125, 20000, 0.3, seed=42)
    assert abs((tau <= 5).mean() - P5) < 0.005


def test_correlation_spreads_out_defaults_but_keeps_the_average():
    count_0 = (simulate_default_times(MATURITIES, HAZARDS, 125, 20000, 0.0) <= 5).sum(axis=1)
    count_3 = (simulate_default_times(MATURITIES, HAZARDS, 125, 20000, 0.3) <= 5).sum(axis=1)
    assert abs(count_0.mean() - count_3.mean()) < 0.5       # same average number of defaults
    assert count_3.std() > 3 * count_0.std()                # much more spread out


def test_t_copula_with_huge_nu_is_the_normal_copula():
    normal = (simulate_default_times(MATURITIES, HAZARDS, 125, 20000, 0.3) <= 5).sum(axis=1)
    t_big = (simulate_default_times_t(MATURITIES, HAZARDS, 125, 20000, 0.3, 1000) <= 5).sum(axis=1)
    assert abs(normal.std() - t_big.std()) < 0.5


def test_vasicek_numbers():
    assert round(float(conditional_default_prob(P5, 0.3, 0)), 4) == 0.0606
    assert round(float(loss_rate_quantile(0.99, P5, 0.3)), 4) == 0.4892


def test_tranche_loss_one_third():
    assert abs(tranche_loss(0.15, 0.10, 0.25) - 1 / 3) < 1e-12


def test_tranche_losses_add_up_to_portfolio_loss():
    tranches = [(0.0, 0.10), (0.10, 0.25), (0.25, 1.0)]
    total = sum((d - a) * expected_tranche_loss_vasicek(P5, 0.7, 1 - R, a, d) for a, d in tranches)
    assert abs(total - P5 * (1 - R)) < 1e-3


def test_merton_calibration():
    V0, sigma_V = calibrate(50.0, 0.35, 50.0, 0.03, 5)
    assert abs(V0 - 92.62) < 0.01
    assert abs(sigma_V - 0.1935) < 0.0005
    m = merton_values(V0, 50.0, 0.03, sigma_V, 5)
    assert abs(m["equity"] - 50.0) < 1e-6                   # reproduces the share price
    assert round(float(m["pd_risk_neutral"]), 4) == 0.0599


def test_cva_and_collateral():
    fine = np.linspace(5 / 4000, 5, 4000)
    cva = cva_independent(analytic_expected_exposure(10.0, fine), fine, MATURITIES, HAZARDS, r, R)
    assert abs(cva - 0.3476) < 1e-3
    times = np.linspace(5 / 60, 5, 60)
    ee_c = analytic_expected_exposure(10.0, 10 / 252)
    cva_c = cva_independent(np.full(60, ee_c), times, MATURITIES, HAZARDS, r, R, ee_start=ee_c)
    assert 0.85 < 1 - cva_c / cva < 0.91                    # collateral cuts CVA by about 88%


def test_wrong_way_risk_raises_cva():
    times = np.linspace(5 / 60, 5, 60)
    paths = simulate_exposure_paths(10.0, times, 20000)
    values = [cva_wrong_way(paths, times, 10.0, w, MATURITIES, HAZARDS, r, R)[0] for w in (0.0, 0.3, 0.6)]
    assert values[0] < values[1] < values[2]