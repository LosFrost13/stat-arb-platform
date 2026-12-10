# Multi-Asset Statistical Arbitrage Platform

A complete relative-value trading desk, simulated end to end. The platform:

* screens a universe of stocks every month for cointegrated pairs and baskets, with multiple-testing control;
* estimates hedge ratios with static OLS, rolling OLS and a Kalman filter;
* models spreads as Ornstein-Uhlenbeck processes;
* generates entry and exit signals with a state machine;
* allocates capital across spreads with a mean-variance optimizer;
* executes both legs with partial fills, costs and borrow;
* gates trading with a model-validity risk engine;
* reconciles every dollar of P&L.

Institutional references (Magnetar, the A&Q Multi-Strategy Fund) motivate the workflow only. Every model and parameter here is an educational implementation.

It runs on **real daily prices** (Yahoo Finance) for **193 liquid US stocks in 17 industry groups**, Dec 2016 – Dec 2026 (10 years). The universe includes every pair named in the brief. Each month a stock must pass these filters, using data known at the time:
* price ≥ $5;
* average daily value traded ≥ $10m;
* market cap ≥ $5bn, from SEC-reported share counts;
* shortable.

## Results on real data: four hedge/signal variants, walk-forward 2019–2026, net of all costs

$10m NAV. Pair selection, thresholds and allocation are refit monthly on the trailing two years only. Selection controls the false-discovery rate (Benjamini-Hochberg, q = 10%) and re-checks every pair on a validation window. **2025–2026 is a locked holdout.** The primary variant was chosen on its 2019–2024 Sharpe.

| Variant | Net Sharpe (full) | Dev 2019–24 | Holdout 2025–26 | Max DD | Round trips | Convergence rate | Avg hold (days) | Hedge effectiveness |
|---|---|---|---|---|---|---|---|---|
| Static OLS + z-score | −0.39 | −0.30 | −1.19 | −2.5% | 237 | 24% | 11.4 | 0.34 |
| **Rolling OLS + z-score (primary)** | **−0.12** | **0.06** | **−1.21** | −1.4% | 221 | 27% | 11.4 | 0.38 |
| Kalman + z-score | −0.02 | 0.02 | −0.28 | −1.3% | 227 | 30% | 10.9 | 0.37 |
| Kalman + OU thresholds | −0.55 | −0.48 | −1.05 | −3.4% | 220 | 22% | 12.1 | 0.37 |

Sharpe is measured in excess of the ~2% cash rate. Every variant's NAV reconciles to the fill ledger (max difference 8×10⁻⁸ USD). Market beta is 0.00.

![NAV](reports/figures/nav.png)

### What the real data says
This is a negative result, and the platform shows why.

* **Real cointegration is rare and unstable.** About 1,140 candidate pairs are tested each month. After FDR control and the validation check, about 7 survive, and on average only 1.3 spreads are open. The risk engine blocked new entries on 12% of spread-days, mostly because a rolling ADF test showed the spread was no longer stationary. Only 22–30% of trades close because the spread converged. The rest hit stops or time limits, or are dropped at the monthly review.
* **Most of the brief's pairs are correlated, not cointegrated.** All eight move together (return correlation 0.61–0.90). Over 2017–2024 only V/MA is clearly cointegrated, with a 21-day half-life and cointegration in about half of rolling 2-year windows. HD/LOW passes at 5% but reverts slowly. KO/PEP, GS/MS, XOM/CVX, AMD/NVDA, T/VZ and FDX/UPS do not pass:

| Pair | Return corr. | EG p-value 2017–24 | Half-life (days) | Share of 2-year windows cointegrated |
|---|---|---|---|---|
| V/MA | 0.90 | **<0.001** | 21 | 49% |
| HD/LOW | 0.82 | **0.023** | 55 | 1% |
| KO/PEP | 0.74 | 0.18 | 73 | 0% |
| XOM/CVX | 0.84 | 0.18 | 94 | 22% |
| GS/MS | 0.86 | 0.27 | 115 | 3% |
| T/VZ | 0.66 | 0.54 | 114 | 16% |
| FDX/UPS | 0.61 | 0.68 | 202 | 8% |
| AMD/NVDA | 0.67 | 0.92 | 583 | 2% |

* **Loosening the multiple-testing control makes it worse.** With an uncorrected screen (p < 0.05 plus the same validation check), about 24 pairs pass each month and the desk trades three times as often. Most of the extra pairs are false discoveries, though, and every variant does worse:

| Variant | BH-FDR (headline): Sharpe, dev / holdout | Uncorrected p < 0.05: Sharpe, dev / holdout |
|---|---|---|
| Static OLS + z | −0.39 (−0.30 / −1.19) | −0.66 (−0.72 / −0.44) |
| Rolling OLS + z | −0.12 (0.06 / −1.21) | −0.41 (−0.56 / 0.46) |
| Kalman + z | −0.02 (0.02 / −0.28) | 0.02 (0.03 / 0.02) |
| Kalman + OU | −0.55 (−0.48 / −1.05) | −0.43 (−0.59 / 0.39) |

* **Capital is barely used.** Average gross exposure is about 5% of NAV, so most of the NAV growth in the chart is interest on cash. With so few valid spreads, the 20–30-pair book in the brief never fills.
* **Honest bottom line:** daily-bar pairs trading in US large caps does not survive costs in this period. The platform's value is in showing *why*: careful selection, three hedge estimators, OU-based signals, two-leg execution, a model-validity risk engine and exact P&L reconciliation.

The same code on a **simulated universe with known true pairs** earns a Sharpe of about 2.7 and finds pairs with 97% precision. That shows the machinery works, and that the weak real result reflects the market ([pipeline validation](#pipeline-validation-on-a-simulated-universe)).

| | |
|---|---|
| ![Signals](reports/figures/signal_example.png) | ![Two-leg economics](reports/figures/trade_economics.png) |
| ![Hedge ratio](reports/figures/hedge_ratio.png) | ![Exit reasons](reports/figures/exit_reasons.png) |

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
| Reconciled P&L | `reconcile.py` rebuilds NAV from the fill ledger alone. Max difference 8×10⁻⁸ USD across all four real-data variants |
| No look-ahead | Hedge estimates at *t* use data ≤ *t−1* (unit-tested by shocking future prices). Thresholds and allocations are fit on the formation window. Next-close execution. Locked holdout |
| Multiple testing | BH-FDR at q = 10% across about 1,140 tests a month (`--selection fdr`, the default), compared with an uncorrected p < 0.05 screen (`--selection pvalue`, results in `reports/variant_comparison_pvalue_screen.csv`). Johansen at the 99% level |
| Deterministic | Same seed gives an identical NAV path (tested) |

## Pipeline validation on a simulated universe

Real data can't tell you whether a weak result is the market or a bug. So the same code also runs on a simulated universe where the true pairs are known (`--source synthetic`, outputs in [`reports/synthetic/`](reports/synthetic/)). It has 8 industries × 24 stocks, 2014–2024, with market and industry factors. Each industry has:

* **5 true pairs.** log A = a + β_t·log B + S, where S is OU with a 4–20 day half-life and 2.5–6% volatility, plus a slow random walk so relationships wander.
  * 25% have a **structural break**: the spread becomes a random walk at a random date.
  * 30% have a **drifting β**.
* **1 true basket** of three stocks.
* **11 decoys** that are correlated through common factors but not cointegrated.

Spreads, ADV and borrow fees scale with size. 2% of names cannot be shorted.

| Simulated run, 2016–2024 | Net Sharpe (full) | Dev 2016–22 | Holdout 2023–24 | Convergence rate |
|---|---|---|---|---|
| Static OLS + z-score | 2.73 | 2.61 | 3.11 | 56% |
| Rolling OLS + z-score | 2.19 | 2.13 | 2.40 | 61% |
| Kalman + z-score | 2.25 | 2.13 | 2.68 | 68% |
| **Kalman + OU thresholds (primary)** | **2.70** | **2.67** | **2.82** | **71%** |

* **Selection is precise but conservative.** About 149 candidates are tested each month and about 7 are kept. **97% of selected pairs are truly cointegrated, but only 19% of live true pairs are found.** FDR control buys precision at the cost of recall.
* **The Kalman + OU rule converts the most trades** when real mean reversion exists. On real data, with slow and unstable spreads, that advantage disappears.

![Selection quality](reports/synthetic/figures/selection_quality.png)

## Running it

```bash
pip install -r requirements.txt
SEC_USER_AGENT="Your Name you@email.com" python scripts/fetch_real_data.py   # prices + SEC share counts -> data/real/
python scripts/run_all.py                              # real data, BH-FDR selection, ~6 min; writes reports/
python scripts/run_all.py --selection pvalue           # uncorrected p < 0.05 comparison
python scripts/run_all.py --source synthetic           # simulated validation -> reports/synthetic/
python scripts/named_pairs.py                          # the brief's eight pairs -> reports/named_pairs.csv
pytest -q
streamlit run dashboard/app.py
```

All parameters live in `src/statarb/config.py`.

## Limitations
* Daily bars only. Intraday fills, queue position and borrow recalls are not modelled. Legging risk is represented by random partial fills.
* **Survivorship bias.** The universe is today's listed stocks. Pairs broken by a merger or delisting are missing (for example, Hess and Discover were acquired in 2025, and Coterra has no Yahoo history).
* Borrow uses a flat general-collateral fee, since stock-loan data is not public.
* Daily closes only. Intraday data would allow faster-reverting spreads and better fills.
* The basket path is implemented, but at the strict 99% Johansen level baskets are rarely selected.

## Tech stack
Python · NumPy · pandas · SciPy (hierarchical clustering) · statsmodels (MacKinnon p-values, Johansen) · CVXPY · Matplotlib · Plotly · Streamlit · pytest
