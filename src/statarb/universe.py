"""Universe filters applied at each review date (data up to that day)."""
from __future__ import annotations

import pandas as pd


def eligible(prices: pd.DataFrame, adv_usd: pd.DataFrame, meta: pd.DataFrame, t: int, cfg,
             mcap: pd.DataFrame | None = None) -> list:
    """Tickers passing price, liquidity, market-cap, history and short-availability
    filters on day index t (market cap only when point-in-time caps are supplied).  Both legs of a spread may need to be shorted
    (the trade direction flips), so non-shortable names are excluded."""
    F = cfg.selection.formation_days
    px = prices.iloc[t]
    hist = prices.iloc[max(0, t - F + 1):t + 1].notna().all()
    ok = (px >= cfg.data.min_price) & (adv_usd.iloc[t] >= cfg.data.min_adv_usd) & hist
    if mcap is not None:
        m = mcap.iloc[t].reindex(prices.columns)
        ok &= ((m >= cfg.data.min_mcap_usd) | m.isna()).values   # no SEC share data -> not filtered
    ok &= meta["shortable"].reindex(prices.columns).fillna(False).astype(bool)
    return list(prices.columns[ok.values])
