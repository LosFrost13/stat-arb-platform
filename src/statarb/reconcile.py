"""Independent P&L reconciliation from the trade ledger.

Positions, cash and NAV are rebuilt from the ledger, prices, borrow fees and
the cash rate only (no simulator state) and compared with the simulator."""
from __future__ import annotations

import numpy as np
import pandas as pd


def reconcile(res, prices: pd.DataFrame, meta: pd.DataFrame, cfg) -> dict:
    days = res.daily.index
    px = prices.reindex(days)
    cols = prices.columns
    tr = res.trades
    fee = meta.set_index("ticker")["borrow_fee"].reindex(cols).fillna(cfg.costs.gc_borrow_fee).values
    flows = tr.pivot_table(index="date", columns="ticker", values="shares", aggfunc="sum")
    flows = flows.reindex(index=days, columns=cols).fillna(0.0).values
    cash_flow = (-(tr["notional"] + tr["commission"] + tr["spread_cost"] + tr["impact"])
                 .groupby(tr["date"]).sum().reindex(days).fillna(0.0).values)
    pos = np.zeros(len(cols))
    cash = res.initial_nav
    navs = []
    P = px.values
    for t in range(len(days)):
        mv = np.nan_to_num(pos * P[t])
        cash += cash * cfg.costs.cash_rate / 252 - (np.where(mv < 0, -mv, 0) * fee).sum() / 252
        cash += cash_flow[t]
        pos = pos + flows[t]
        navs.append(cash + np.nansum(pos * P[t]))
    diff = np.abs(np.array(navs) - res.daily["nav"].values)
    return {"max_nav_diff_usd": float(diff.max()),
            "max_nav_diff_bps": float((diff / res.daily["nav"].values).max() * 1e4),
            "n_fills": int(len(tr)), "passed": bool((diff / res.daily["nav"].values).max() < 1e-9)}
