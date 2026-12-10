"""End-to-end run of the statistical-arbitrage platform.

    python scripts/run_all.py                  # synthetic ground-truth universe
    python scripts/run_all.py --source yahoo   # real US equities (internet needed)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from statarb import reporting as R  # noqa: E402
from statarb.backtest import Desk  # noqa: E402
from statarb.config import FIG_DIR, REPORTS_DIR, Config, DataConfig  # noqa: E402
from statarb.data import load_data  # noqa: E402
from statarb.hedge import kalman, rolling_ols  # noqa: E402
from statarb.metrics import market_beta, performance, spread_attribution, trade_stats  # noqa: E402
from statarb.reconcile import reconcile  # noqa: E402
from statarb.signals import VARIANTS  # noqa: E402

LABEL = {"static_ols_z": "Static OLS + z-score", "rolling_ols_z": "Rolling OLS + z-score",
         "kalman_z": "Kalman + z-score", "kalman_ou": "Kalman + OU thresholds"}


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.1f}s] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="real", choices=["real", "synthetic"])
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--selection", default="fdr", choices=["fdr", "pvalue"],
                    help="fdr = Benjamini-Hochberg (strict); pvalue = p < 0.05 per pair (practitioner)")
    args = ap.parse_args()
    if args.source == "real":
        cfg = Config(data=replace(DataConfig(), source="yahoo", start="2016-12-01", end="2026-12-10"),
                     backtest_start="2019-01-02", holdout_start="2025-01-01")
    else:
        cfg = Config(data=replace(DataConfig(), source="synthetic"))
    if args.selection == "pvalue":
        cfg = replace(cfg, selection=replace(cfg.selection, fdr_q=None))
    REP = REPORTS_DIR / "synthetic" if args.source == "synthetic" else REPORTS_DIR
    FIG = REP / "figures"
    FIG.mkdir(parents=True, exist_ok=True)
    data = load_data(cfg.data, refresh=args.refresh)
    sel = "BH-FDR selection" if cfg.selection.fdr_q is not None else "p < 0.05 + validation selection"
    tag = ("Synthetic universe with known cointegrated pairs (see README)." if args.source == "synthetic"
           else f"Real Yahoo Finance prices, {data['prices'].shape[1]} US stocks; {sel}; "
                "today's constituents (survivorship bias).")
    desk = Desk(data, cfg)
    hold = pd.Timestamp(cfg.holdout_start)

    results, perf, tstats, recon = {}, {}, {}, {}
    for v in VARIANTS:
        log(f"walk-forward backtest: {v}")
        res = desk.run(v)
        results[v] = res
        d = res.daily
        perf[v] = {
            "full": performance(d, res.initial_nav, max_gross=cfg.portfolio.max_gross),
            "development": performance(d[d.index < hold], res.initial_nav, max_gross=cfg.portfolio.max_gross),
            "locked_holdout": performance(d[d.index >= hold], d[d.index < hold]["nav"].iloc[-1],
                                          max_gross=cfg.portfolio.max_gross),
        }
        perf[v]["full"]["market_beta"] = market_beta(d, data["prices"])
        tstats[v] = trade_stats(res)
        recon[v] = reconcile(res, data["prices"], data["meta"], cfg)
        log(f"  Sharpe {perf[v]['full']['sharpe']:.2f}  reconciled={recon[v]['passed']}")

    primary = max(VARIANTS, key=lambda v: perf[v]["development"]["sharpe"])
    log(f"primary variant (best development Sharpe): {primary}")
    main_res = results[primary]

    # ------------------------------------------------------------ tables
    rows = []
    for v in VARIANTS:
        for per, p in perf[v].items():
            rows.append({"variant": v, "period": per, **p, **(tstats[v] if per == "full" else {})})
    pd.DataFrame(rows).round(5).to_csv(REP / "variant_comparison.csv", index=False)
    pd.DataFrame({v: r.daily["nav"] for v, r in results.items()}).to_csv(REP / "nav_daily.csv")
    main_res.trades.to_csv(REP / "trade_ledger_primary.csv.gz", index=False)
    main_res.round_trips.to_csv(REP / "round_trips_primary.csv", index=False)
    main_res.reviews.to_csv(REP / "reviews_primary.csv", index=False)
    att = spread_attribution(main_res)
    att.round(2).to_csv(REP / "spread_attribution_primary.csv", index=False)
    main_res.meta["z"].to_csv(REP / "signals_primary.csv.gz", index=False)
    risk_log = pd.DataFrame(main_res.meta["risk_log"], columns=["spread_id", "k", "reason"])
    risk_counts = risk_log["reason"].value_counts().to_dict()
    z = main_res.meta["z"]
    blocked_share = float(1 - z["entry_allowed"].mean()) if len(z) else 0.0

    # ------------------------------------------------------------ selection grading (synthetic)
    sel_summary = {}
    if data.get("truth") is not None:
        truth = data["truth"]
        rows = []
        for r, (spreads, diag) in sorted(desk._selection_cache.items()):
            dte = data["prices"].index[r]
            live = {tuple(sorted([t.leg_a, t.leg_b])) for t in truth.itertuples()
                    if t.type == "pair" and (pd.isna(t.break_date) or t.break_date > dte)}
            sel = {tuple(sorted(s.legs)) for s in spreads if s.kind == "pair"}
            rows.append({"date": dte, "n_tested": len(diag), "n_selected": len(sel),
                         "true_positive": len(sel & live), "false_positive": len(sel - live),
                         "live_true_pairs": len(live),
                         "precision": len(sel & live) / len(sel) if sel else np.nan,
                         "recall": len(sel & live) / len(live) if live else np.nan,
                         "baskets_selected": sum(s.kind == "basket" for s in spreads)})
        selq = pd.DataFrame(rows)
        selq.to_csv(REP / "selection_quality.csv", index=False)
        sel_summary = {"mean_precision": float(selq["precision"].mean()),
                       "mean_recall": float(selq["recall"].mean()),
                       "avg_tested_per_review": float(selq["n_tested"].mean()),
                       "avg_selected_per_review": float(selq["n_selected"].mean())}
        R.fig_selection_quality(selq, FIG / "selection_quality.png",
                                tag + " Broken pairs count as false after their break date.")

    # ------------------------------------------------------------ figures
    R.fig_nav({LABEL[v]: r.daily["nav"] for v, r in results.items()}, FIG / "nav.png", tag, cfg.holdout_start)
    ex = pd.DataFrame({LABEL[v]: pd.Series({k: tstats[v].get(f"{k}_rate", 0) for k in
                                            ["convergence", "time_stop", "stop_loss", "deselected"]})
                       for v in VARIANTS}).T
    ex.columns = ["converged", "time stop", "stop-loss", "pair dropped at review"]
    R.fig_exit_reasons(ex, FIG / "exit_reasons.png", tag)

    zres = results["static_ols_z"]          # fixed-threshold variant illustrates the z rule
    rt = zres.round_trips
    top = rt["spread_id"].value_counts().index[0]
    zdf = zres.meta["z"]
    zz = zdf[zdf["spread_id"] == top].drop_duplicates("date").set_index("date")["z"]
    zz = zz.reindex(data["prices"].index[(data["prices"].index >= zz.index[0]) & (data["prices"].index <= zz.index[-1])])
    ev = [(d, "entry") for d in rt[rt.spread_id == top]["entry_date"]] + \
         [(d, "exit") for d in rt[rt.spread_id == top]["exit_signal_date"]]
    first_entry = rt[rt.spread_id == top]["entry_date"].min()
    win = zz.loc[first_entry - pd.Timedelta(days=20):].iloc[:130]
    thr = zres.reviews.loc[zres.reviews["date"] <= win.index[-1], "threshold"].iloc[-1]
    R.fig_signal_example(list(win.index), win.values, ev, float(thr), top, FIG / "signal_example.png",
                         tag + " Static OLS variant. Gaps: spread not allocated. Orders execute at the next close.")

    # two-leg economics of the most profitable completed pair trade
    sp = main_res.meta["spread_pnl"]
    tr = main_res.trades
    best = None
    for t in rt[rt["exit_reason"] == "converged"].itertuples():
        if "/" not in t.spread_id or t.spread_id.count("/") != 1:
            continue
        m = (sp["spread_id"] == t.spread_id) & (sp["date"] > t.entry_date) & \
            (sp["date"] <= t.exit_signal_date + pd.Timedelta(days=5))
        pnl = sp[m]
        if len(pnl) == 0:
            continue
        mt = (tr["spread_id"] == t.spread_id) & (tr["date"] > t.entry_date) & \
             (tr["date"] <= t.exit_signal_date + pd.Timedelta(days=5))
        costs = float((tr[mt]["commission"] + tr[mt]["spread_cost"] + tr[mt]["impact"]).sum())
        net = float(pnl["pnl"].sum()) - costs
        if best is None or net > best[0]:
            legs = t.spread_id.split("/")
            a = float(pnl["pnl_leg_a"].sum())
            best = (net, t, {f"{legs[0]} leg": a, f"{legs[1]} leg": float(pnl["pnl"].sum()) - a,
                             "Costs": -costs, "Net P&L": net})
    if best:
        R.fig_trade_economics(best[2], f"Two-leg trade economics: {best[1].spread_id}, "
                                       f"{best[1].entry_date:%b %Y}", FIG / "trade_economics.png",
                              tag + " Both legs contribute; costs = commission + half-spread + impact.")

    if data.get("true_beta") is not None:
        tb = data["true_beta"]
        drifting = data["truth"].query("kind == 'drifting_beta'")
        pick = f"{drifting.iloc[0].leg_a}/{drifting.iloc[0].leg_b}"
        a_, b_ = pick.split("/")
        y, x = np.log(data["prices"][a_].values), np.log(data["prices"][b_].values)
        _, rb = rolling_ols(y, x, cfg.signal.rolling_ols_window)
        n0 = cfg.selection.formation_days
        X0 = np.column_stack([np.ones(n0), x[:n0]])
        a0, b0 = np.linalg.lstsq(X0, y[:n0], rcond=None)[0]
        _, kb, _, _ = kalman(y, x, cfg.signal.kalman_q_alpha, cfg.signal.kalman_q_beta,
                             obs_var=np.var(y[:n0] - a0 - b0 * x[:n0]), init=(a0, b0))
        static = np.full(len(y), np.nan)
        F = cfg.selection.formation_days
        for r in range(F, len(y), cfg.portfolio.review_every_days):
            X = np.column_stack([np.ones(F), x[r - F:r]])
            static[r:r + cfg.portfolio.review_every_days] = np.linalg.lstsq(X, y[r - F:r], rcond=None)[0][1]
        dts = data["prices"].index
        s = slice(F, None)
        R.fig_hedge_ratio(dts[s], {"Static OLS (refit monthly)": static[s], "Rolling OLS 120d": rb[s],
                                   "Kalman filter": kb[s], "true": tb[pick].values[s]},
                          FIG / "hedge_ratio.png", f"Hedge-ratio estimates on {pick} (drifting true beta)",
                          tag + " All estimates use data up to t-1 only.")

    summary = {"source": args.source, "primary_variant": primary, "performance": perf,
               "trade_stats": tstats, "reconciliation": recon, "selection": sel_summary,
               "risk_engine_flags": risk_counts, "share_of_spread_days_entry_blocked": blocked_share,
               "n_reviews": int(len(main_res.reviews))}
    with open(REP / "results.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    log("done -> reports/")
    for v in VARIANTS:
        p = perf[v]
        print(f"  {v:15s} full SR {p['full']['sharpe']:.2f} | dev {p['development']['sharpe']:.2f} | "
              f"holdout {p['locked_holdout']['sharpe']:.2f} | MaxDD {p['full']['max_drawdown']:.2%}")


if __name__ == "__main__":
    main()
