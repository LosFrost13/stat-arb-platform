"""Universe filters applied at each review date (data up to that day)."""
from __future__ import annotations

import pandas as pd


def eligible(prices: pd.DataFrame, adv_usd: pd.DataFrame, meta: pd.DataFrame, t: int, cfg) -> list:
    """Tickers passing price, liquidity, history and short-availability
    filters on day index t.  Both legs of a spread may need to be shorted
    (the trade direction flips), so non-shortable names are excluded."""
    F = cfg.selection.formation_days
    px = prices.iloc[t]
    hist = prices.iloc[max(0, t - F + 1):t + 1].notna().all()
    ok = (px >= cfg.data.min_price) & (adv_usd.iloc[t] >= cfg.data.min_adv_usd) & hist
    ok &= meta["shortable"].reindex(prices.columns).fillna(False).astype(bool)
    return list(prices.columns[ok.values])
