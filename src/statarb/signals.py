"""Spread construction for each strategy variant and the trading-signal
state machine.

Variants compared in the brief:
  static_ols_z     static OLS hedge (formation window) + fixed z thresholds
  rolling_ols_z    rolling 120-day OLS hedge          + fixed z thresholds
  kalman_z         Kalman-filter hedge                + fixed z thresholds
  kalman_ou        Kalman-filter hedge                + OU expected-convergence rule

Trigger table (z variants):
  z >= +entry  -> short spread        z <= -entry -> long spread
  z crosses 0  -> exit (converged)    |z| >= 3.5  -> stop-loss
  held 20 days -> exit (time stop)    risk engine flag -> no new entries
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import SignalConfig
from .hedge import OUParams, fit_ou, kalman, rolling_ols, static_ols

VARIANTS = ["static_ols_z", "rolling_ols_z", "kalman_z", "kalman_ou"]


@dataclass
class SpreadPath:
    """Everything needed to trade one spread over [start, end) of the index."""
    S: np.ndarray            # spread value per day
    z: np.ndarray            # rolling z-score per day
    beta: np.ndarray         # hedge weights per day, shape (T, n_legs) (first = 1)
    ou: OUParams | None = None


def build_path(logp: np.ndarray, spread, variant: str, form_end: int, cfg: SignalConfig) -> SpreadPath:
    """logp: (T, n_legs) log prices for the spread's legs over the full sample
    window; form_end: index of the first trading day (exclusive end of
    formation)."""
    T, k = logp.shape
    y = logp[:, 0]
    if spread.kind == "basket" or variant == "static_ols_z":
        if spread.kind == "basket":
            w = np.tile(spread.weights, (T, 1))
            alpha = np.full(T, spread.alpha)
        else:
            a, b = static_ols(y, logp[:, 1], slice(0, form_end))
            w = np.column_stack([np.ones(T), -b])
            alpha = a
    elif variant == "rolling_ols_z":
        a, b = rolling_ols(y, logp[:, 1], cfg.rolling_ols_window)
        w = np.column_stack([np.ones(T), -b])
        alpha = a
    else:   # kalman
        x = logp[:, 1]
        a0, b0 = static_ols(y, x, slice(0, min(250, form_end)))
        resid_var = np.var(y[:250] - a0[0] - b0[0] * x[:250])
        a, b, _, _ = kalman(y, x, cfg.kalman_q_alpha, cfg.kalman_q_beta, obs_var=resid_var,
                            init=(a0[0], b0[0]))
        w = np.column_stack([np.ones(T), -b])
        alpha = a
    S = (logp * w).sum(axis=1) - alpha
    s = pd.Series(S)
    m = s.rolling(cfg.zscore_window, min_periods=cfg.zscore_window // 2).mean()
    sd = s.rolling(cfg.zscore_window, min_periods=cfg.zscore_window // 2).std()
    z = ((s - m) / sd).to_numpy()
    ou = fit_ou(S[max(0, form_end - 378):form_end]) if variant == "kalman_ou" else None
    return SpreadPath(S=S, z=z, beta=w, ou=ou)


class SpreadState:
    """Position state machine for one spread."""

    def __init__(self):
        self.side = 0
        self.entry_day = None
        self.entry_beta = None

    def decide(self, t, path: SpreadPath, rule: dict, allow_entry: bool, cfg: SignalConfig):
        """Return (new_side, event) where event in
        {None, 'entry', 'converged', 'stop_loss', 'time_stop'}."""
        if rule["type"] == "z":
            x = path.z[t]
            entry, stop = rule["entry"], cfg.stop_z
            if not np.isfinite(x):
                return self.side, None
            if self.side == 0:
                if allow_entry and entry <= abs(x) < stop:
                    return -int(np.sign(x)), "entry"
                return 0, None
            if (self.side > 0 and x >= cfg.exit_z) or (self.side < 0 and x <= -cfg.exit_z):
                return 0, "converged"
        else:   # OU expected-convergence rule
            ou = path.ou
            if ou is None or not ou.valid:
                return (0, "time_stop") if self.side else (0, None)
            dev = path.S[t] - ou.theta
            x = dev / ou.sigma_eq
            stop = cfg.stop_z
            if self.side == 0:
                H = min(cfg.max_holding_days, 2 * ou.half_life)
                gain = abs(dev) * (1 - np.exp(-ou.kappa * H))
                if allow_entry and gain >= rule["k"] * ou.sigma_eq + rule["cost"] and abs(x) < stop:
                    return -int(np.sign(dev)), "entry"
                return 0, None
            if (self.side > 0 and dev >= 0) or (self.side < 0 and dev <= 0):
                return 0, "converged"
        if abs(x) >= stop and np.sign(x) == -self.side:
            return 0, "stop_loss"
        if t - self.entry_day >= cfg.max_holding_days:
            return 0, "time_stop"
        return self.side, None


def insample_returns(path: SpreadPath, logp: np.ndarray, rule: dict, lo: int, hi: int,
                     cfg: SignalConfig, cost: float) -> np.ndarray:
    """Daily return per $1 of first-leg notional for the rule over [lo, hi),
    using next-day execution and a round-trip cost - used for threshold
    fitting and allocation (training data only)."""
    st = SpreadState()
    rets = np.zeros(hi - lo)
    lr = np.diff(logp, axis=0, prepend=logp[:1])
    pos_side, pos_w, pending = 0, None, None
    for t in range(lo, hi):
        if pos_side != 0:
            rets[t - lo] = pos_side * float(np.expm1(lr[t]) @ pos_w)
        if pending is not None:                      # execute yesterday's decision at today's close
            pos_side, pos_w = pending
            rets[t - lo] -= cost / 2
            pending = None
        side, ev = st.decide(t, path, rule, True, cfg)
        if ev == "entry":
            st.side, st.entry_day = side, t
            pending = (side, path.beta[t].copy())
        elif ev is not None:
            st.side = 0
            pending = (0, None)
    return rets
