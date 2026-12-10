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
    # the brief's eight candidate pairs are in the first eight groups
    "ConsumerStaples": ["KO", "PEP", "PG", "CL", "KMB", "MDLZ", "GIS", "KHC", "HSY", "MO", "PM", "STZ",
                        "CHD", "CLX", "SJM", "CPB", "CAG", "KDP", "MNST", "KR", "SYY"],
    "Banking": ["GS", "MS", "JPM", "BAC", "C", "WFC", "USB", "PNC", "TFC", "SCHW", "STT", "NTRS",
                "MTB", "FITB", "RF", "KEY", "HBAN", "CFG"],
    "Payments": ["V", "MA", "AXP", "PYPL", "FIS", "GPN", "COF", "SYF", "ALLY"],
    "Energy": ["XOM", "CVX", "COP", "EOG", "OXY", "PSX", "VLO", "MPC", "SLB", "HAL", "DVN", "FANG",
               "APA", "BKR"],
    "Retail": ["HD", "LOW", "WMT", "TGT", "COST", "TJX", "ROST", "DG", "DLTR", "BBY", "ORLY", "AZO", "ULTA"],
    "Semiconductors": ["AMD", "NVDA", "INTC", "QCOM", "TXN", "AVGO", "MU", "AMAT", "LRCX", "KLAC", "ADI",
                       "MCHP", "NXPI", "ON", "MRVL"],
    "Telecom": ["T", "VZ", "TMUS", "CMCSA", "CHTR", "DIS"],
    "Logistics": ["FDX", "UPS", "CHRW", "EXPD", "JBHT", "ODFL", "UNP", "CSX", "NSC"],
    "Insurance": ["CB", "TRV", "ALL", "PGR", "AIG", "MET", "PRU", "AFL", "HIG"],
    "Utilities": ["NEE", "DUK", "SO", "D", "AEP", "EXC", "XEL", "SRE", "ED", "PEG", "WEC", "ES", "EIX", "PCG"],
    "Software": ["MSFT", "ORCL", "CRM", "ADBE", "INTU", "NOW", "ADSK", "CDNS", "SNPS"],
    "Pharma": ["PFE", "MRK", "JNJ", "LLY", "ABBV", "BMY", "AMGN", "GILD", "REGN", "VRTX"],
    "HealthServices": ["UNH", "CVS", "CI", "ELV", "HUM", "CNC", "MCK", "CAH", "COR"],
    "REITs": ["PLD", "AMT", "CCI", "EQIX", "SPG", "O", "PSA", "WELL", "DLR", "VTR"],
    "Industrials": ["BA", "LMT", "RTX", "GD", "NOC", "HON", "GE", "CAT", "DE", "MMM", "ETN", "EMR"],
    "Restaurants": ["MCD", "SBUX", "YUM", "CMG", "DRI"],
    "Materials": ["LIN", "APD", "SHW", "ECL", "DD", "DOW", "NUE", "STLD", "FCX", "NEM"],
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
        split_close, splits = raw["Close"], raw["Stock Splits"]
    else:
        import yfinance as yf
        raw = yf.download(tickers, start=cfg.start, end=cfg.end, auto_adjust=True,
                          progress=False, group_by="column")
        close, vol = raw["Close"], raw["Volume"]
        split_close, splits = None, None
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
    mcap = None
    shares_file = DATA_DIR / "real" / "shares.csv"
    if split_close is not None and shares_file.exists():
        mcap = point_in_time_mcap(pd.read_csv(shares_file, parse_dates=["filed"]),
                                  split_close.reindex(index=prices.index, columns=prices.columns),
                                  splits.reindex(columns=prices.columns))
    return {"prices": prices, "volume": volume, "meta": meta, "mcap": mcap, "truth": None}


def point_in_time_mcap(shares: pd.DataFrame, split_close: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """Market cap known on each day: shares outstanding from the latest SEC filing (cover page)
    filed by that day, times the split-adjusted close. Yahoo's split-adjusted prices are in
    today's share units, so filed share counts are scaled by every split after the filing."""
    splits = splits.replace(0, np.nan)
    out = {}
    for t, g in shares.groupby("ticker"):
        if t not in split_close.columns:
            continue
        s = splits[t].dropna() if t in splits else pd.Series(dtype=float)
        s = s[s != 1]
        factor = [float(s[s.index > d].prod()) if len(s) else 1.0 for d in g["filed"]]
        adj = pd.Series(g["shares"].values * np.array(factor), index=g["filed"].values)
        adj = adj[~adj.index.duplicated(keep="last")].sort_index()
        daily = adj.reindex(adj.index.union(split_close.index)).ffill().reindex(split_close.index)
        out[t] = daily * split_close[t]
    return pd.DataFrame(out).reindex(columns=split_close.columns)
