# Credit Risk from Scratch

A small Python library that builds the core of credit-risk modelling from first principles:
hazard curves, correlated defaults, loan-portfolio tranches, the Merton model and CVA.
Wherever an exact formula exists, the simulation is checked against it.
All inputs are illustrative (synthetic spreads, a made-up pool of 125 identical companies), not market data.

## What is inside

| Module | What it does |
|---|---|
| `creditlib/hazard.py` | Bootstraps a default-rate (hazard) curve from CDS spreads |
| `creditlib/copula.py` | Simulates correlated default times (Gaussian and Student-t copulas) |
| `creditlib/vasicek.py` | Vasicek large-portfolio formula: conditional default probability, loss distribution |
| `creditlib/tranches.py` | Expected loss of equity, mezzanine and senior slices |
| `creditlib/merton.py` | Infers asset value and volatility from share data; default probability and spread |
| `creditlib/cva.py` | CVA of a derivative, the effect of collateral, and wrong-way risk |
| `tests/test_creditlib.py` | 12 checks that reproduce the numbers below |

## Results reproduced by the checks

- **Hazard curve.** Spreads of 60/90/120/140/150bp at 1/3/5/7/10 years (recovery 40%, rate 3%) give hazard
  rates of 1.00%, 1.77%, 2.85%, 3.35%, 3.03% per period, a 5-year default probability of 9.73%, and the curve reprices every input spread.
- **Vasicek formula.** With asset correlation 0.3, a company's default probability given a normal economy is 6.06%,
  and the 99th percentile of the share of defaults in a large pool is 48.9%.
- **Tranches.** The expected losses of the equity, mezzanine and senior slices always add back up to the portfolio's expected loss.
- **Merton.** A company with equity 50, share volatility 35%, debt 50 and 5 years to maturity has asset value 92.6 and asset volatility 19.4%; the calibrated model reproduces the share price.
- **CVA.** The example trade has CVA of about 0.35. Daily collateral with a 10-day close-out window cuts it by about 88%. Stronger links between exposure and default raise it.
- **Student-t copula.** With a very large degrees-of-freedom parameter it matches the normal copula.

## How to run

```
pip install -r requirements.txt
python -m pytest
```

## Limitations

- Flat risk-free rate; CDS premiums are paid continuously (real contracts pay quarterly with accrued premium).
- Recovery is an assumption, not something the model derives (except in the Merton model).
- One-factor copulas with identical companies and one correlation number.
- Exposure is a driftless random walk (similar to an FX forward). Interest-rate swaps have a different, hump-shaped profile.
- The wrong-way link between exposure and default is a simple illustration, not a calibrated model.
- Merton model: a single zero-coupon debt, no jumps, no default before maturity.

## References

- Merton, R. (1974). On the Pricing of Corporate Debt: The Risk Structure of Interest Rates. *Journal of Finance* 29(2), 449-470.
- Duffie, D. and Singleton, K. (1999). Modeling Term Structures of Defaultable Bonds. *Review of Financial Studies* 12(4), 687-720.
- Li, D. (2000). On Default Correlation: A Copula Function Approach. *Journal of Fixed Income* 9(4), 43-54.
- Gordy, M. (2003). A Risk-Factor Model Foundation for Ratings-Based Bank Capital Rules. *Journal of Financial Intermediation* 12(3), 199-232.
- - Vasicek, O. A. (2002). The Distribution of Loan Portfolio Value. *Risk* 15(12).
- Lando, D. (2004). *Credit Risk Modeling: Theory and Applications*. Princeton University Press.