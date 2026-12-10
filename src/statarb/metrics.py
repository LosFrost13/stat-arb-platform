"""Performance, trade and desk statistics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def performance(daily: pd.DataFrame, nav0: float, rf: float = 0.02, max_gross: float = 2.0) -> dict:
    r = daily["ret"]
    ex = r - rf / 252
    nav = daily["nav"]
    years = len(r) / 252
    total = nav.iloc[-1] / nav0 - 1
    costs = daily[["commission", "spread_cost", "impact"]].sum().sum()
    return {
        "cagr": (1 + total) ** (1 / years) - 1,
        "ann_vol": r.std() * np.sqrt(252),
        "sharpe": ex.mean() / ex.std() * np.sqrt(252) if ex.std() > 0 else np.nan,
        "max_drawdown": float((nav / nav.cummax() - 1).min()),
        "total_return": total,
        "trading_costs_usd": costs,
        "borrow_usd": daily["borrow"].sum(),
        "capital_utilisation": float((daily["gross"] / daily["nav"]).mean() / max_gross),
        "avg_active_spreads": daily["n_active"].mean(),
    }


def trade_stats(res) -> dict:
    rt = res.round_trips
    if rt is None or len(rt) == 0:
        return {}
    sp = res.meta["spread_pnl"]
    # hedge effectiveness: variance reduction of the hedged book vs leg A alone
    g = sp.groupby("date")[["pnl", "pnl_leg_a"]].sum()
    he = 1 - g["pnl"].var() / g["pnl_leg_a"].var() if g["pnl_leg_a"].var() > 0 else np.nan
    reasons = rt["exit_reason"].value_counts(normalize=True)
    return {
        "n_round_trips": int(len(rt)),
        "convergence_rate": float(reasons.get("converged", 0.0)),
        "stop_loss_rate": float(reasons.get("stop_loss", 0.0)),
        "time_stop_rate": float(reasons.get("time_stop", 0.0)),
        "deselected_rate": float(reasons.get("deselected", 0.0)),
        "avg_holding_days": float(rt["holding_days"].mean()),
        "hedge_effectiveness": float(he),
    }


def market_beta(daily: pd.DataFrame, prices: pd.DataFrame) -> float:
    mkt = prices.pct_change(fill_method=None).mean(axis=1).reindex(daily.index)   # equal-weight market
    r = daily["ret"]
    return float(r.cov(mkt) / mkt.var())


def spread_attribution(res, ledger_costs: bool = True) -> pd.DataFrame:
    sp = res.meta["spread_pnl"]
    by = sp.groupby(["spread_id", "industry"])["pnl"].sum().rename("gross_pnl").reset_index()
    tr = res.trades
    if len(tr):
        c = tr.assign(cost=tr["commission"] + tr["spread_cost"] + tr["impact"]).groupby("spread_id")["cost"].sum()
        by["costs"] = by["spread_id"].map(c).fillna(0.0)
    else:
        by["costs"] = 0.0
    by["net_pnl"] = by["gross_pnl"] - by["costs"]
    return by.sort_values("net_pnl", ascending=False)
