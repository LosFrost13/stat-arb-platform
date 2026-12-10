"""Download real daily prices (Yahoo Finance) for the stat-arb universe into data/real/.

    python scripts/fetch_real_data.py [END_DATE]
"""
import pickle
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from statarb.data.yahoo import UNIVERSE  # noqa: E402

END = sys.argv[1] if len(sys.argv) > 1 else pd.Timestamp.today().strftime("%Y-%m-%d")
tickers = [t for v in UNIVERSE.values() for t in v]
raw = yf.download(tickers, start="2012-01-01", end=END, auto_adjust=False, actions=True,
                  progress=False, group_by="column", threads=True)
(ROOT / "data" / "real").mkdir(parents=True, exist_ok=True)
with open(ROOT / "data" / "real" / "prices.pkl", "wb") as fh:
    pickle.dump({k: raw[k] for k in ["Adj Close", "Close", "Volume", "Stock Splits", "Dividends"]}, fh)
print({k: raw[k].shape for k in ["Adj Close", "Volume"]})
