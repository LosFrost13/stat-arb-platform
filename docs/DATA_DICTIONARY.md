# Data dictionary

## Raw inputs (`statarb.data.load_data`)
| Table | Key | Fields |
|---|---|---|
| prices | date × ticker | Adjusted close (USD) |
| volume | date × ticker | Shares traded |
| meta | ticker | industry, mcap (USD), borrow_fee (annual), shortable (bool), spread_bps (quoted spread estimate) |
| truth (synthetic only) | relationship | leg_a, leg_b, leg_c, type (pair/basket), kind (stable/drifting_beta/break), half_life, spread_sd, beta0, break_date. Used only to grade selection |
| true_beta (synthetic only) | date × pair | True hedge ratio path. Used only for the hedge-ratio figure |

## Derived quantities
| Name | Definition |
|---|---|
| Spread S_t | Σ wᵢ log Pᵢ,t − α (pairs: log P_A − α − β log P_B), with α, β known at t−1 |
| z-score | (S_t − rolling mean₆₀)/rolling sd₆₀ |
| OU parameters | AR(1) on S: κ = −ln φ, θ = c/(1−φ), σ_eq = sd(ε)/√(1−φ²), half-life = ln 2/κ |
| Capital basis | First-leg notional / NAV (max 5% per spread) |
| Hedge effectiveness | 1 − Var(daily P&L of hedged book)/Var(daily P&L of first legs alone) |
| Convergence rate | Share of round trips closed because the spread crossed its mean |
| Capital utilisation | Average gross exposure / (200% × NAV) |

## Output files (`reports/`)
| File | Content |
|---|---|
| variant_comparison.csv | Performance and trade statistics per variant and period |
| nav_daily.csv | Daily NAV per variant |
| trade_ledger_primary.csv.gz | Every fill: date, spread, ticker, shares, price, commission, spread cost, impact, reason |
| round_trips_primary.csv | Entry/exit dates, holding days, exit reason per trade |
| reviews_primary.csv | Monthly review: candidates tested, FDR passes, selected, allocated, fitted threshold |
| selection_quality.csv | Precision/recall of selection against ground truth per review |
| spread_attribution_primary.csv | Gross P&L, costs and net P&L per spread |
| signals_primary.csv.gz | Daily signal value and risk-engine entry permission per spread |
| results.json | Summary, reconciliation, risk-engine flags |
