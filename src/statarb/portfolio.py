"""Capital allocation across spreads (CVXPY).

    maximise  x'mu - (lambda/2) x' Sigma x - C(dx)
    s.t.      0 <= x_i <= 5% NAV           (basis: first-leg notional)
              sum_i x_i * gross_i <= 200% (gross_i = sum |leg weights|)
              industry gross <= 25% of the 200% gross budget
              at most 30 spreads, a stock in at most 2 spreads
mu and Sigma come from each spread's *in-sample* strategy returns on the
formation window (training data); C is the one-off cost of opening.
"""
from __future__ import annotations

import warnings

import cvxpy as cp
import numpy as np


def allocate(spreads, rets: dict, paths, form_end, cfg) -> dict:
    pc = cfg.portfolio
    names = [s.name for s in spreads if s.name in rets]
    if not names:
        return {}
    R = np.column_stack([rets[n] for n in names])
    sr = R.mean(0) / (R.std(0) + 1e-12)
    # pre-select: best in-sample Sharpe first, at most 2 spreads per stock, max_active
    order = np.argsort(-sr)
    keep, uses = [], {}
    sp_by = {s.name: s for s in spreads}
    for i in order:
        if sr[i] <= 0 or len(keep) >= pc.max_active:
            continue
        legs = sp_by[names[i]].legs
        if any(uses.get(t, 0) >= pc.max_names_per_stock for t in legs):
            continue
        keep.append(i)
        for t in legs:
            uses[t] = uses.get(t, 0) + 1
    if not keep:
        return {}
    R = R[:, keep] * 21                      # monthly units
    names = [names[i] for i in keep]
    mu = R.mean(0)
    Sig = np.cov(R.T) if len(keep) > 1 else np.array([[R.var()]])
    Sig = 0.5 * Sig + 0.5 * np.diag(np.diag(Sig))           # shrink correlations
    gross = np.array([np.abs(paths[n].beta[form_end - 1]).sum() for n in names])
    inds = sorted({sp_by[n].industry for n in names})
    x = cp.Variable(len(names))
    cons = [x >= 0, x <= pc.max_capital_per_spread, gross @ x <= pc.max_gross]
    for ind in inds:
        m = np.array([sp_by[n].industry == ind for n in names], float)
        cons.append((m * gross) @ x <= pc.max_sector_share_of_gross * pc.max_gross)
    open_cost = 0.0005 * gross                # one-off cost of building the position
    obj = cp.Maximize(mu @ x - pc.risk_aversion / 2 * cp.quad_form(x, cp.psd_wrap(Sig)) - open_cost @ x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cp.Problem(obj, cons).solve(solver="CLARABEL")
    if x.value is None:
        xv = np.full(len(names), pc.max_capital_per_spread / 2)
    else:
        xv = np.clip(x.value, 0, pc.max_capital_per_spread)
    return {n: float(v) for n, v in zip(names, xv) if v > 0.005}
