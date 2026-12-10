"""How cointegrated are the classic pairs named in the brief, on real prices?

For each pair: Engle-Granger p-value and half-life over 2014-2024, and the share of rolling
2-year windows (stepped monthly) in which the pair passes p < 0.05.
"""
import sys
import warnings
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from statarb.config import REPORTS_DIR, DataConfig  # noqa: E402
from statarb.data.yahoo import load_yahoo  # noqa: E402
from statarb.selection import eg_pvalue, half_life, ols  # noqa: E402

PAIRS = [("KO", "PEP"), ("GS", "MS"), ("V", "MA"), ("XOM", "CVX"), ("HD", "LOW"),
         ("AMD", "NVDA"), ("T", "VZ"), ("FDX", "UPS")]


def test(y, x):
    best = None
    for a, b in [(y, x), (x, y)]:
        _, beta, e = ols(a, b)
        p = eg_pvalue(e)
        if best is None or p < best[0]:
            best = (p, beta[0], half_life(e - e.mean()), np.corrcoef(np.diff(a), np.diff(b))[0, 1])
    return best


def main():
    d = load_yahoo(replace(DataConfig(), start="2012-01-01", end="2026-12-10"))
    lp = np.log(d["prices"])
    rows = []
    for a, b in PAIRS:
        s = lp[[a, b]].dropna()
        dev = s.loc["2014":"2024"]
        p, beta, hl, corr = test(dev[a].values, dev[b].values)
        passes = []
        for end in range(504, len(s), 21):
            w = s.iloc[end - 504:end]
            passes.append(test(w[a].values, w[b].values)[0] < 0.05)
        rows.append({"pair": f"{a}/{b}", "return_corr": round(corr, 2), "eg_pvalue_2014_24": round(p, 3),
                     "hedge_beta": round(beta, 2), "half_life_days": round(hl, 1),
                     "share_of_2y_windows_cointegrated": round(float(np.mean(passes)), 2)})
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS_DIR / "named_pairs.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
