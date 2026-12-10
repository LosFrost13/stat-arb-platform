# Walkthrough: explaining this project in an interview

**One-line pitch.** "I built a simulated stat-arb desk. Every month it finds stocks whose prices are tied together, works out how much of one to hedge with the other, trades when the gap between them is unusually wide, and checks every day that the relationship hasn't broken."

## The idea
Two stocks such as Coca-Cola and PepsiCo face the same economics, so their prices tend to move together. If the gap (the *spread*) between them widens unusually, you buy the cheap one and short the expensive one, then profit if the gap closes. The market direction mostly cancels out because you are long one stock and short the other.

## Step by step
1. **Finding pairs.** Highly correlated returns are not enough. Two stocks can move together day to day and still drift apart for good. Cointegration asks whether some combination of the two prices is stationary, meaning it keeps returning to a mean. I use the Engle-Granger test: regress one log price on the other, then test whether the leftover gap is stationary (ADF test).
2. **Multiple testing.** I test about 150 candidate pairs a month. At a 5% significance level, about 7 would pass by luck alone. Benjamini-Hochberg false-discovery-rate control fixes this. I also re-check each pair on a later "validation" window it wasn't selected on. On the synthetic data, 97% of selected pairs are real.
3. **Hedge ratio.** How many dollars of B to short per dollar of A. Static OLS uses one number per month. Rolling OLS re-estimates over the last 120 days. The Kalman filter treats the hedge ratio as something that drifts slowly and updates it each day. All three use only data up to yesterday.
4. **Ornstein-Uhlenbeck model.** The spread is modelled as dS = κ(θ − S)dt + σdW: it is pulled back to its mean θ at speed κ. Half-life = ln 2/κ is how many days it takes to close half the gap. That gives a better entry rule than "z > 2": enter only if the *expected* convergence over the holding window beats trading costs.
5. **Signals.** Short the spread when z ≥ +threshold and go long when z ≤ −threshold. Exit when z crosses zero. Stop out at |z| ≥ 3.5 (the relationship may be breaking). Force an exit after 20 days.
6. **Portfolio.** Capital per spread comes from a mean-variance optimizer, with limits: 5% of NAV per spread, 200% gross, 25% per sector, a stock in at most two spreads.
7. **Execution.** Two legs means *legging risk*: one leg can fill and the other not. The simulator half-fills a leg 5% of the time. Every fill pays commission, half the bid-ask spread and square-root market impact. Shorts pay borrow fees.
8. **Risk engine.** Every day it re-tests whether each spread is still stationary (rolling ADF), whether its half-life has blown out, and whether its mean has shifted (CUSUM). If any check fails, new trades in that spread stop.
9. **Reconciliation.** A separate script rebuilds NAV from the trade ledger alone and agrees to a fraction of a cent.

## Likely questions
* *Correlation vs cointegration?* Correlation is about returns moving together. Cointegration is about price levels staying tied. Pairs trading needs the second.
* *Why did Kalman + OU win?* It closes 71% of trades by convergence (vs 56% for static OLS), because it waits for gaps that are large relative to costs and the spread's speed of mean reversion.
* *Biggest weakness?* Capital utilization. Only about 2–3 spreads are open on average, so the strategy uses about 12% of its gross budget. Next steps: a larger universe or a volatility-target leverage overlay. On real data, relationships also break more often than in the simulation.
