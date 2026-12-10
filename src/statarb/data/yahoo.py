"""Real-data loader (Yahoo Finance). Includes the candidate pairs named in
the brief (KO/PEP, GS/MS, V/MA, XOM/CVX, HD/LOW, AMD/NVDA, T/VZ, FDX/UPS)
plus industry peers so the automated selection has something to choose from.
Borrow fees are not public: every name gets general-collateral cost and is
assumed shortable. Today's ticker list -> survivorship bias (disclosed)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import DataConfig

UNIVERSE = {
    "ConsumerStaples": ["KO", "PEP", "PG", "CL", "KMB", "MDLZ", "GIS", "KHC", "HSY", "MO", "PM", "STZ"],
    "Banking": ["GS", "MS", "JPM", "BAC", "C", "WFC", "USB", "PNC", "TFC", "SCHW", "BK", "STT"],
    "Payments": ["V", "MA", "AXP", "PYPL", "FIS", "FI", "GPN", "COF"],
    "Energy": ["XOM", "CVX", "COP", "EOG", "OXY", "PSX", "VLO", "MPC", "SLB", "HAL", "DVN"],
    "Retail": ["HD", "LOW", "WMT", "TGT", "COST", "TJX", "ROST", "DG", "DLTR", "BBY"],
    "Technology": ["AMD", "NVDA", "INTC", "QCOM", "TXN", "AVGO", "MU", "AMAT", "LRCX", "KLAC", "ADI"],
    "Telecom": ["T", "VZ", "TMUS", "CMCSA", "CHTR"],
    "Logistics": ["FDX", "UPS", "CHRW", "EXPD", "JBHT", "ODFL", "UNP", "CSX", "NSC"],
}


def load_yahoo(cfg: DataConfig = DataConfig()) -> dict:
    """Dividend-adjusted daily closes and volume. Uses data/real/prices.pkl when present
    (written by scripts/fetch_real_data.py), otherwise downloads with yfinance."""
    from ..config import DATA_DIR
    cache = DATA_DIR / "real" / "prices.pkl"
    tickers = [t for v in UNIVERSE.values() for t in v]
    if cache.exists():
        import pickle
        with open(cache, "rb") as fh:
            raw = pickle.load(fh)
        close, vol = raw["Adj Close"], raw["Volume"]
    else:
        import yfinance as yf
        raw = yf.download(tickers, start=cfg.start, end=cfg.end, auto_adjust=True,
                          progress=False, group_by="column")
        close, vol = raw["Close"], raw["Volume"]
    close = close.loc[cfg.start:cfg.end]
    prices = close.reindex(columns=[t for t in tickers if t in close.columns]).dropna(how="all", axis=1)
    prices = prices.loc[:, prices.notna().sum() > 750].ffill()
    volume = vol.reindex(index=prices.index, columns=prices.columns).fillna(0)
    ind = {t: k for k, v in UNIVERSE.items() for t in v}
    meta = pd.DataFrame({"ticker": prices.columns, "industry": [ind[t] for t in prices.columns]})
    meta["mcap"] = (prices * volume).mean().values * 150     # dollar-volume size proxy
    meta["borrow_fee"] = 0.0030
    meta["shortable"] = True
    meta["spread_bps"] = np.clip(2 + 15 / np.sqrt(meta["mcap"] / 1e10), 1.0, 25)
    return {"prices": prices, "volume": volume, "meta": meta, "truth": None}
