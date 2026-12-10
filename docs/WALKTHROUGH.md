# Walkthrough: explaining this project in an interview

**One-line pitch.** "I built a stat-arb desk and ran it on real US stock prices from 2014 to 2026. Every month it finds stocks whose prices are tied together, works out how much of one to hedge with the other, trades when the gap between them is unusually wide, and checks every day that the relationship hasn't broken."

## The idea
Two stocks such as Coca-Cola and PepsiCo face the same economics, so their prices tend to move together. If the gap (the *spread*) between them widens unusually, you buy the cheap one and short the expensive one, then profit if the gap closes. The market direction mostly cancels out because you are long one stock and short the other.

## Step by step
1. **Finding pairs.** Highly correlated returns are not enough. Two stocks can move together day to day and still drift apart for good. Cointegration asks whether some combination of the two prices is stationary, meaning it keeps returning to a mean. I use the Engle-Granger test: regress one log price on the other, then test whether the leftover gap is stationary (ADF test).
2. **Multiple testing.** I test about 150 candidate pairs a month. At a 5% significance level, about 7 would pass by luck alone. Benjamini-Hochberg false-discovery-rate control fixes this. I also re-check each pair on a later "validation" window it wasn't selected on. On a simulated market where I know the true pairs, 97% of selected pairs are real. On real data the strict rule leaves less than one pair a month, so I also run the practitioner rule (p < 0.05 plus the validation check) and report both.
3. **Hedge ratio.** How many dollars of B to short per dollar of A. Static OLS uses one number per month. Rolling OLS re-estimates over the last 120 days. The Kalman filter treats the hedge ratio as something that drifts slowly and updates it each day. All three use only data up to yesterday.
4. **Ornstein-Uhlenbeck model.** The spread is modelled as dS = κ(θ − S)dt + σdW: it is pulled back to its mean θ at speed κ. Half-life = ln 2/κ is how many days it takes to close half the gap. That gives a better entry rule than "z > 2": enter only if the *expected* convergence over the holding window beats trading costs.
5. **Signals.** Short the spread when z ≥ +threshold and go long when z ≤ −threshold. Exit when z crosses zero. Stop out at |z| ≥ 3.5 (the relationship may be breaking). Force an exit after 20 days.
6. **Portfolio.** Capital per spread comes from a mean-variance optimizer, with limits: 5% of NAV per spread, 200% gross, 25% per sector, a stock in at most two spreads.
7. **Execution.** Two legs means *legging risk*: one leg can fill and the other not. The simulator half-fills a leg 5% of the time. Every fill pays commission, half the bid-ask spread and square-root market impact. Shorts pay borrow fees.
8. **Risk engine.** Every day it re-tests whether each spread is still stationary (rolling ADF), whether its half-life has blown out, and whether its mean has shifted (CUSUM). If any check fails, new trades in that spread stop.
9. **Reconciliation.** A separate script rebuilds NAV from the trade ledger alone and agrees to a fraction of a cent.

## Likely questions
* *Correlation vs cointegration?* Correlation is about returns moving together. Cointegration is about price levels staying tied. Pairs trading needs the second.
* *What were the real results?* Weak. Net Sharpe about 0.2 over 2014–2026 and negative in the 2025–26 holdout for most variants. Only V/MA and KO/PEP of the brief's eight pairs are cointegrated over 2014–2024, and both revert slowly (half-lives of 50–65 days).
* *So why should I believe the code works?* The same code earns a Sharpe of about 2.7 on a simulated market with known pairs, finds those pairs with 97% precision, and every NAV reconciles to the ledger. The weak real result is the market: US large-cap pairs are crowded and relationships break often. The risk engine blocked new entries on 12% of spread-days.
* *Why did Kalman + OU win in simulation but not on real data?* It waits for gaps that are large relative to costs and the speed of mean reversion. That works when spreads revert in 5–20 days. Real large-cap spreads revert over months, so its edge disappears.
* *Biggest weakness?* Capital utilization: gross exposure is only 3–4% of NAV on real data. The fix is a much larger universe (hundreds of stocks, ETFs, futures) to find enough valid spreads.
