"""Synthetic equity universe with a known set of cointegrated relationships.

Each of 8 industries holds 24 stocks:
  * 5 genuinely cointegrated pairs   log A = a + b_t log B + S,  S ~ OU
  * 1 cointegrated triple (basket)   log C = a + w1 log A' + w2 log B' + S
  * the rest: correlated through market/industry factors but NOT cointegrated
    (these are the decoys that naive correlation screens pick up)
Realism knobs:
  * ~25% of true pairs suffer a structural break (spread turns into
    a random walk) at a random date - the risk engine must notice
  * ~30% have a slowly drifting hedge ratio b_t - rolling OLS / Kalman should
    beat a static OLS hedge on these
  * half-lives 4-20 days, spread volatility 2.5-6%, a slow random-walk
    component in every spread (relationships wander), realistic spreads, ADV and
    a few hard-to-borrow / non-shortable names
The ground-truth table is returned so pair selection can be graded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import INDUSTRIES, DataConfig


def _ou(rng, T, half_life, sd_eq):
    kappa = np.log(2) / half_life
    phi = np.exp(-kappa)
    sig = sd_eq * np.sqrt(1 - phi**2)
    s = np.empty(T)
    s[0] = rng.normal(0, sd_eq)
    eps = rng.normal(0, sig, T)
    for t in range(1, T):
        s[t] = phi * s[t - 1] + eps[t]
    return s, sig


def generate_market(cfg: DataConfig = DataConfig()) -> dict:
    rng = np.random.default_rng(cfg.seed)
    dates = pd.bdate_range(cfg.start, cfg.end)
    T = len(dates)
    k = cfg.stocks_per_industry
    mkt = rng.normal(0.08 / 252, 0.16 / np.sqrt(252), T)
    logp, meta, truth, true_beta = {}, [], [], {}

    def factor_stock(ind_ret, beta):
        idio = rng.normal(0, rng.uniform(0.15, 0.30) / np.sqrt(252), T)
        r = beta * mkt + ind_ret + idio
        return np.log(rng.uniform(20, 200)) + np.cumsum(r)

    for g, ind in enumerate(INDUSTRIES):
        ind_ret = rng.normal(0, 0.12 / np.sqrt(252), T)
        names = [f"{ind[:3].upper()}{i:02d}" for i in range(k)]
        for nm in names:
            logp[nm] = factor_stock(ind_ret, rng.uniform(0.7, 1.3))
        # --- true pairs: overwrite A as a cointegrated function of B ------
        for p in range(5):
            a_nm, b_nm = names[2 * p], names[2 * p + 1]
            hl = rng.uniform(4, 20)
            sd = rng.uniform(0.025, 0.06)
            s, _ = _ou(rng, T, hl, sd)
            # real relationships are never perfectly stable: a slow random
            # walk in the intercept (~0.8% a year) erodes static hedges
            s += np.cumsum(rng.normal(0, 0.0005, T))
            beta0 = rng.uniform(0.7, 1.3)
            kind = rng.choice(["stable", "drifting_beta", "break"], p=[0.45, 0.30, 0.25])
            beta = np.full(T, beta0)
            brk = None
            if kind == "drifting_beta":
                beta = beta0 + np.cumsum(rng.normal(0, 0.0012, T))
            if kind == "break":
                brk = int(rng.integers(int(0.35 * T), int(0.85 * T)))
                s[brk:] = s[brk] + np.cumsum(rng.normal(0, sd * 0.25, T - brk))
            lb = logp[b_nm]
            alpha = rng.normal(0, 0.3)
            logp[a_nm] = alpha + beta * (lb - lb[0]) + lb[0] + s
            true_beta[f"{a_nm}/{b_nm}"] = beta
            truth.append({"leg_a": a_nm, "leg_b": b_nm, "leg_c": "", "industry": ind,
                          "type": "pair", "kind": kind, "half_life": hl, "spread_sd": sd,
                          "beta0": beta0, "break_date": dates[brk] if brk else pd.NaT})
        # --- true basket: C = w1 A' + w2 B' + OU ----------------------------
        c_nm, a2, b2 = names[10], names[11], names[12]
        hl = rng.uniform(5, 25)
        sd = rng.uniform(0.02, 0.05)
        s, _ = _ou(rng, T, hl, sd)
        w1, w2 = rng.uniform(0.3, 0.7), rng.uniform(0.3, 0.7)
        logp[c_nm] = (np.log(rng.uniform(30, 150)) + w1 * (logp[a2] - logp[a2][0])
                      + w2 * (logp[b2] - logp[b2][0]) + s)
        truth.append({"leg_a": c_nm, "leg_b": a2, "leg_c": b2, "industry": ind, "type": "basket",
                      "kind": "stable", "half_life": hl, "spread_sd": sd, "beta0": w1,
                      "break_date": pd.NaT})
        for nm in names:
            size = rng.lognormal(np.log(3e10), 1.0)
            meta.append({"ticker": nm, "industry": ind, "mcap": size})

    prices = pd.DataFrame(np.exp(np.column_stack(list(logp.values()))), index=dates,
                          columns=list(logp))
    meta = pd.DataFrame(meta).set_index("ticker").reindex(prices.columns).rename_axis("ticker").reset_index()
    turnover = rng.lognormal(np.log(0.006), 0.3, len(meta))
    shares = meta["mcap"].values / prices.iloc[0].values
    vol = shares * turnover * rng.lognormal(0, 0.3, prices.shape)
    volume = pd.DataFrame(np.round(vol), index=dates, columns=prices.columns)
    u = rng.random(len(meta))
    meta["borrow_fee"] = np.where(u < 0.07, rng.uniform(0.02, 0.10, len(meta)), 0.0030)
    meta["shortable"] = u >= 0.02
    meta["spread_bps"] = np.clip(2 + 15 / np.sqrt(meta["mcap"] / 1e10), 1.5, 25)
    return {"prices": prices, "volume": volume, "meta": meta, "truth": pd.DataFrame(truth),
            "true_beta": pd.DataFrame(true_beta, index=dates)}
