"""Download the real dataset for the stat-arb desk into data/real/.

    SEC_USER_AGENT="Your Name your@email.com" python scripts/fetch_real_data.py [END_DATE]

  * prices.pkl : Yahoo Finance daily prices and volume, 10 years (Dec 2016 onwards);
  * shares.csv : shares outstanding from SEC filing cover pages (dei), with filing dates,
                 used for the point-in-time market-cap filter.
SEC's fair-access policy requires a User-Agent with a contact e-mail and <= 10 requests/s.
"""
import json
import os
import pickle
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from statarb.data.yahoo import UNIVERSE  # noqa: E402

START = "2016-12-01"
END = sys.argv[1] if len(sys.argv) > 1 else pd.Timestamp.today().strftime("%Y-%m-%d")
OUT = ROOT / "data" / "real"


def get(url, headers):
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60).read()


def cover_shares(facts: dict, ticker: str) -> pd.DataFrame:
    """Shares outstanding keyed by filing date: the cover-page count (dei, all share classes
    summed) where reported and non-zero, plus the diluted weighted-average count from each
    10-Q/10-K, so companies with missing or zero cover-page data are still covered."""
    f = facts.get("facts", {})
    frames = []
    for node, src in [(f.get("dei", {}).get("EntityCommonStockSharesOutstanding", {}), 0),
                      (f.get("us-gaap", {}).get("WeightedAverageNumberOfDilutedSharesOutstanding", {}), 1)]:
        rows = [(v["filed"], v["end"], v["val"]) for v in node.get("units", {}).get("shares", [])
                if v.get("val", 0) > 0 and (src == 0 or v.get("form", "").startswith("10-"))]
        if not rows:
            continue
        df = pd.DataFrame(rows, columns=["filed", "end", "val"])
        if src == 0:
            df = df.groupby(["filed", "end"])["val"].sum().reset_index()
        df = df.sort_values(["filed", "end"]).groupby("filed").last().reset_index()
        df["src"] = src
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["ticker", "filed", "shares"])
    df = pd.concat(frames).sort_values(["filed", "src"]).groupby("filed").first().reset_index()
    return pd.DataFrame({"ticker": ticker, "filed": df["filed"], "shares": df["val"]})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tickers = [t for v in UNIVERSE.values() for t in v]
    raw = yf.download(tickers, start=START, end=END, auto_adjust=False, actions=True,
                      progress=False, group_by="column", threads=True)
    with open(OUT / "prices.pkl", "wb") as fh:
        pickle.dump({k: raw[k] for k in ["Adj Close", "Close", "Volume", "Stock Splits", "Dividends"]}, fh)

    ua = {"User-Agent": os.environ.get("SEC_USER_AGENT", "research contact@example.com")}
    cik = {v["ticker"].upper().replace(".", "-"): int(v["cik_str"])
           for v in json.loads(get("https://www.sec.gov/files/company_tickers.json", ua)).values()}
    frames = []
    for t in tickers:
        if t in cik:
            frames.append(cover_shares(json.loads(get(
                f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik[t]:010d}.json", ua)), t))
            time.sleep(0.12)
    pd.concat(frames).to_csv(OUT / "shares.csv", index=False)


if __name__ == "__main__":
    main()
