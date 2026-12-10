"""Risk & performance dashboard for the stat-arb desk.

    streamlit run dashboard/app.py
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

REP = Path(__file__).resolve().parents[1] / "reports"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

st.set_page_config(page_title="Stat-Arb Desk", layout="wide")
if not (REP / "results.json").exists():
    st.error("Run `python scripts/run_all.py` first.")
    st.stop()
res = json.loads((REP / "results.json").read_text())
nav = pd.read_csv(REP / "nav_daily.csv", index_col=0, parse_dates=True)
comp = pd.read_csv(REP / "variant_comparison.csv")
att = pd.read_csv(REP / "spread_attribution_primary.csv")
trips = pd.read_csv(REP / "round_trips_primary.csv", parse_dates=["entry_date", "exit_signal_date"])
sig = pd.read_csv(REP / "signals_primary.csv.gz", parse_dates=["date"])
rev = pd.read_csv(REP / "reviews_primary.csv", parse_dates=["date"])

st.title("Multi-asset statistical arbitrage desk")
st.caption(f"Source: {res['source']} · primary variant: {res['primary_variant']} · {res['n_reviews']} monthly reviews")
variant = st.selectbox("Variant", list(res["performance"]), index=list(res["performance"]).index(res["primary_variant"]))
period = st.radio("Period", ["full", "development", "locked_holdout"], horizontal=True)
p = res["performance"][variant][period]
c = st.columns(5)
c[0].metric("Net Sharpe", f"{p['sharpe']:.2f}")
c[1].metric("CAGR", f"{p['cagr']:.1%}")
c[2].metric("Max drawdown", f"{p['max_drawdown']:.1%}")
c[3].metric("Capital utilisation", f"{p['capital_utilisation']:.0%}")
c[4].metric("Ledger reconciled", "yes" if res["reconciliation"][variant]["passed"] else "NO")

t1, t2, t3, t4 = st.tabs(["Performance", "Spreads & signals", "Risk monitor", "Selection"])
with t1:
    st.plotly_chart(px.line(nav / nav.iloc[0] * 100, color_discrete_sequence=SERIES,
                            labels={"value": "NAV (start=100)", "index": ""}), width="stretch")
    st.dataframe(comp)
with t2:
    st.subheader("P&L by spread (primary variant)")
    st.dataframe(att)
    sid = st.selectbox("Spread", sig["spread_id"].value_counts().index.tolist())
    s = sig[sig["spread_id"] == sid].drop_duplicates("date").set_index("date")
    fig = px.line(s["z"], color_discrete_sequence=SERIES, labels={"value": "signal (z / OU deviation)"})
    for d in trips[trips.spread_id == sid]["entry_date"]:
        fig.add_vline(x=d, line_color=SERIES[1], line_width=1)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(trips[trips.spread_id == sid])
with t3:
    st.write("Risk-engine flags (new entries disabled):", res["risk_engine_flags"])
    st.write(f"Share of spread-days with entries blocked: {res['share_of_spread_days_entry_blocked']:.1%}")
    st.plotly_chart(px.histogram(trips, x="holding_days", color="exit_reason",
                                 color_discrete_sequence=SERIES), width="stretch")
with t4:
    st.plotly_chart(px.line(rev.set_index("date")[["n_candidates", "n_fdr_pass", "n_selected", "n_allocated"]],
                            color_discrete_sequence=SERIES), width="stretch")
    if (REP / "selection_quality.csv").exists():
        st.dataframe(pd.read_csv(REP / "selection_quality.csv"))
