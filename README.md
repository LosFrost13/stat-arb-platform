# Multi-Asset Statistical Arbitrage Platform

A complete relative-value trading desk, simulated end to end. The platform:

* screens a 192-stock universe every month for cointegrated pairs and baskets, with multiple-testing control;
* estimates hedge ratios with static OLS, rolling OLS and a Kalman filter;
* models spreads as Ornstein-Uhlenbeck processes;
* generates entry and exit signals with a state machine;
* allocates capital across spreads with a mean-variance optimizer;
* executes both legs with partial fills, costs and borrow;
* gates trading with a model-validity risk engine;
* reconciles every dollar of P&L.

Institutional references (Magnetar, the A&Q Multi-Strategy Fund) motivate the workflow only. Every model and parameter here is an educational implementation.

![NAV](reports/figures/nav.png)

## Results: four hedge/signal variants, walk-forward 2016–2024, net of all costs

$10m NAV. Thresholds, pair selection and allocation are refit monthly on trailing data only. **2023–2024 is a locked holdout.** The primary variant was chosen on 2016–2022 Sharpe.

| Variant | Net Sharpe (full) | Dev 2016–22 | Holdout 2023–24 | CAGR | Max DD | Convergence rate | Avg hold (days) | Hedge effectiveness |
|---|---|---|---|---|---|---|---|---|
| Static OLS + z-score | 2.73 | 2.61 | 3.11 | 7.7% | −2.1% | 56% | 11.4 | 0.50 |
| Rolling OLS + z-score | 2.19 | 2.13 | 2.40 | 6.3% | −0.9% | 61% | 10.7 | 0.47 |
| Kalman + z-score | 2.25 | 2.13 | 2.68 | 6.0% | −1.4% | 68% | 9.7 | 0.53 |
| **Kalman + OU thresholds (primary)** | **2.70** | **2.67** | **2.82** | 7.7% | −1.8% | **71%** | 9.4 | 0.52 |

CAGR includes about 2% a year of interest on cash. Sharpe is measured in excess of it. Market beta is 0.00 for every variant.

> **About the data.** The default run uses a synthetic universe whose true cointegrated pairs, baskets, structural breaks and drifting hedge ratios are known (details below). This makes the selection and risk stages gradable. Synthetic Sharpe ratios are not a forecast of live performance. `python scripts/run_all.py --source yahoo` runs the same desk on real US stocks, including the pairs named in the brief (KO/PEP, GS/MS, V/MA, XOM/CVX, HD/LOW, AMD/NVDA, T/VZ, FDX/UPS).

### What the numbers show
* **The Kalman + OU rule converts the most trades.** 71% of positions close because the spread actually converged, against 56% for static OLS with fixed z thresholds. The OU rule enters only when the expected convergence over the holding window beats a cost-aware hurdle. It produced the best development-period Sharpe and held up in the holdout (2.82).
* **Static OLS is a strong baseline.** Refit monthly, it matched Kalman+OU on full-period Sharpe, but with the deepest drawdown and the most time stops (17%). Rolling OLS adds estimation noise (see the hedge-ratio chart) and was the weakest variant.
* **Pair selection is precise but conservative.** About 149 candidates are tested each month. Benjamini-Hochberg FDR control plus an out-of-sample stability check keeps about 8. **97% of selected pairs are truly cointegrated, but only 19% of the live true pairs are found.** Multiple-testing control buys precision at the cost of recall, and this run shows the trade-off with real numbers.
* **Capital is under-deployed.** Average gross is about 24% of NAV, or 12% of the 200% limit: 2.6 spreads open on average, against a 30-spread cap. Volatility (2%) is low for the same reason. The obvious next step is a volatility-targeted leverage overlay or a larger universe.
* **The risk engine works without choking the book.** It disabled new entries on 1.1% of spread-days, all from a failed rolling ADF stationarity test.

| | |
|---|---|
| ![Signals](reports/figures/signal_example.png) | ![Two-leg economics](reports/figures/trade_economics.png) |
| ![Hedge ratio](reports/figures/hedge_ratio.png) | ![Exit reasons](reports/figures/exit_reasons.png) |

![Selection quality](reports/figures/selection_quality.png)

## Architecture

```mermaid
flowchart LR
    U[Universe & liquidity<br/>price, ADV, shortability] --> S[Pair selection<br/>corr + clustering + PCA screen<br/>Engle-Granger, BH-FDR,<br/>half-life, OOS stability,<br/>Johansen baskets]
    S --> H[Hedge ratio & spread<br/>static OLS / rolling OLS / Kalman]
    H --> O[OU calibration<br/>κ, θ, σ, half-life]
    O --> G[Signal engine<br/>z or OU rule, stops,<br/>holding limit]
    G --> P[Portfolio<br/>MV allocation xᵀμ − λ/2 xᵀΣx − C<br/>gross, sector, duplicate limits]
    P --> E[Two-leg execution<br/>next-close fills, partial fills,<br/>spread, impact, borrow]
    E --> M[P&L, ledger reconciliation,<br/>risk engine, monitoring]
    M -. disables entries .-> G
```

## How the brief maps to the code

| Brief section | Implementation |
|---|---|
| 01 Universe | `data/synthetic.py`, `data/yahoo.py`, `universe.py`: price ≥ $5, 63d ADV ≥ $10m, full formation history, shortable |
| 02 Pair selection | `selection.py`: return-correlation and PCA-loading screen, hierarchical clustering (cross-industry candidates), Engle-Granger both directions (MacKinnon p-values), **Benjamini-Hochberg FDR**, half-life 2–40d, **stability check on a held-back validation window**, **Johansen trace test** for 3-stock baskets (99% critical value) |
| 03 Dynamic hedge ratios | `hedge.py`: static OLS, rolling OLS (120d, excludes day *t*), Kalman filter with random-walk [α, β] state. Log-price spread S = ln P_A − α − β ln P_B. Hedges converted to share quantities and re-hedged when β moves > 10% |
| 04 OU model | `hedge.fit_ou`: exact AR(1) discretization → κ, θ, σ, half-life = ln 2/κ, stationary σ |
| 05 Signal engine | `signals.py`: entry at \|z\| ≥ threshold (fit on training data from {1.5, 2, 2.5}), exit at zero cross, stop at \|z\| ≥ 3.5, 20-day holding limit. OU variant enters when expected convergence × (1 − e^(−κH)) ≥ k·σ_eq + round-trip cost |
| 06 Portfolio | `portfolio.py`: CVXPY maximizes xᵀμ − (λ/2)xᵀΣx − C(x) from in-sample spread returns. ≤ 5% NAV per spread (first-leg notional basis), ≤ 30 spreads, gross ≤ 200%, sector ≤ 25% of the gross budget, a stock in ≤ 2 spreads, aggregated stock net ≤ 6% NAV |
| 07 Execution | `backtest.py`: signal at close *t*, fill at close *t+1*. 5% chance a leg half-fills, with the rest filled next day (legging risk). Half-spread, sqrt impact, commission, borrow fees (hard-to-borrow names up to 10%), cash financing |
| 08 Risk engine | `risk.py`: rolling 126-day ADF, half-life drift > 3×, autocorrelation-corrected CUSUM break test → new entries disabled. Stops, holding limits and portfolio limits as above |
| 09 Backtest & monitoring | `scripts/run_all.py`: four variants, Sharpe, max DD, convergence rate, holding periods, costs, hedge effectiveness, capital utilization, selection precision/recall, risk-engine log |

## Acceptance checks

| Check | Result |
|---|---|
| Reconciled P&L | `reconcile.py` rebuilds NAV from the fill ledger alone. Max difference 4×10⁻⁸ USD across all four variants |
| No look-ahead | Hedge estimates at *t* use data ≤ *t−1* (unit-tested by shocking future prices). Thresholds and allocations are fit on the formation window. Next-close execution. Locked holdout |
| Multiple testing | BH-FDR at q = 10% across about 149 tests a month. Johansen at the 99% level |
| Deterministic | Same seed gives an identical NAV path (tested) |

## The synthetic ground-truth universe

8 industries × 24 stocks, 2014–2024, with market and industry factors. Each industry has:

* **5 true pairs.** log A = a + β_t·log B + S, where S is OU with a 4–20 day half-life and 2.5–6% volatility, plus a slow random walk so relationships wander.
  * 25% have a **structural break**: the spread becomes a random walk at a random date.
  * 30% have a **drifting β**.
* **1 true basket** of three stocks.
* **11 decoys** that are correlated through common factors but not cointegrated.

Spreads, ADV and borrow fees scale with size. 2% of names cannot be shorted.

## Running it

```bash
pip install -r requirements.txt
python scripts/run_all.py            # ~4 min; writes reports/ and figures
pytest -q                            # 11 tests
streamlit run dashboard/app.py
python scripts/run_all.py --source yahoo --refresh
```

All parameters live in `src/statarb/config.py`.

## Limitations
* Daily bars only. Intraday fills, queue position and borrow recalls are not modelled. Legging risk is represented by random partial fills.
* Real-data mode uses today's tickers (survivorship bias) and a flat general-collateral borrow fee.
* Low capital utilization (above) means the absolute return is small for the risk budget. The Sharpe ratio is the relevant number.
* The basket path is implemented, but at the strict 99% Johansen level baskets are rarely selected.

## Tech stack
Python · NumPy · pandas · SciPy (hierarchical clustering) · statsmodels (MacKinnon p-values, Johansen) · CVXPY · Matplotlib · Plotly · Streamlit · pytest
