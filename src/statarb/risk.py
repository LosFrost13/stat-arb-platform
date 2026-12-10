"""Model-validity risk engine.

New entries on a spread are disabled when the relationship looks broken:
  * rolling ADF p-value of the spread (last 126 days) above 0.50, or
  * the rolling half-life has grown beyond 3x its value at selection, or
  * a CUSUM-style structural-break statistic on the spread's mean exceeds
    its 5% critical value (1.36, Brown-Durbin-Evans / Kolmogorov bound).
Position-level stops (|z| >= 3.5, 20-day holding limit) live in signals.py;
portfolio limits (gross, sector, duplicates, stock concentration) in the
desk simulator.  Every flag is logged for the monitoring report.
"""
from __future__ import annotations

import numpy as np
from statsmodels.tsa.adfvalues import mackinnonp

from .selection import adf_t, half_life


def cusum_stat(x: np.ndarray) -> float:
    """Max |CUSUM| of the demeaned spread scaled by its long-run standard
    deviation * sqrt(n).  The long-run sd corrects for the spread's AR(1)
    autocorrelation; under a stable mean the statistic follows the
    Kolmogorov distribution (5% critical value 1.36)."""
    x = x[np.isfinite(x)]
    if len(x) < 40:
        return 0.0
    e = x - x.mean()
    phi = np.clip(np.corrcoef(e[:-1], e[1:])[0, 1], -0.95, 0.95)
    s_lr = e.std() * np.sqrt((1 + phi) / (1 - phi))
    if s_lr == 0:
        return 0.0
    return float(np.max(np.abs(np.cumsum(e))) / (s_lr * np.sqrt(len(e))))


class RiskEngine:
    def __init__(self, cfg):
        self.cfg = cfg
        self.paths, self.hl0, self.cache = {}, {}, {}
        self.log = []

    def reset(self, spreads, paths, form_end):
        self.paths = paths
        self.hl0 = {s.name: s.half_life for s in spreads}
        self.cache = {}

    def allow_entry(self, sid: str, k: int) -> bool:
        key = (sid, k)
        if key in self.cache:
            return self.cache[key]
        S = self.paths[sid].S
        w = self.cfg.rolling_adf_window
        x = S[max(0, k - w + 1):k + 1]
        x = x[np.isfinite(x)]
        ok, why = True, ""
        if len(x) >= 40:
            p = float(mackinnonp(adf_t(x - x.mean()), regression="c", N=1))
            hl = half_life(x - x.mean())
            if p > self.cfg.max_adf_p:
                ok, why = False, "adf"
            elif hl > self.cfg.max_half_life_mult * self.hl0.get(sid, np.inf):
                ok, why = False, "half_life"
            elif cusum_stat(S[max(0, k - 2 * w + 1):k + 1]) > 1.36:
                ok, why = False, "structural_break"
        if not ok:
            self.log.append((sid, k, why))
        self.cache[key] = ok
        return ok
