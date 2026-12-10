"""Trading-desk simulator: ledger reconciliation, limits, determinism."""
import numpy as np

from statarb.backtest import Desk
from statarb.reconcile import reconcile


def test_ledger_reconciles(desk_run, data, cfg):
    _, res = desk_run
    rec = reconcile(res, data["prices"], data["meta"], cfg)
    assert rec["passed"], rec
    assert rec["n_fills"] > 0


def test_portfolio_limits(desk_run, cfg):
    _, res = desk_run
    d = res.daily
    assert (d["n_active"] <= cfg.portfolio.max_active).all()
    # gross may drift above the entry-time cap only by price moves
    assert (d["gross"] / d["nav"]).max() <= cfg.portfolio.max_gross * 1.05


def test_no_trades_before_first_signal(desk_run):
    _, res = desk_run
    first_trade = res.trades["date"].min()
    assert first_trade > res.daily.index[0]       # decisions at close t execute at t+1


def test_fills_at_recorded_market_close(desk_run, data):
    _, res = desk_run
    tr = res.trades
    px = data["prices"].stack()
    mkt = px.reindex(list(zip(tr["date"], tr["ticker"]))).values
    assert np.allclose(tr["price"].values, mkt)
    assert (tr[["commission", "spread_cost", "impact"]] >= 0).all().all()


def test_deterministic(data, cfg):
    a = Desk(data, cfg, seed=7).run("static_ols_z", end="2016-09-30")
    b = Desk(data, cfg, seed=7).run("static_ols_z", end="2016-09-30")
    assert np.allclose(a.daily["nav"].values, b.daily["nav"].values)
