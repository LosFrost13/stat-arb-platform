"""Hedge-ratio estimators and the Ornstein-Uhlenbeck spread model.

All estimators return parameters usable at day t that were estimated with
data up to t-1 only, so the spread at t is a genuine out-of-sample value:
    S_t = log P_A,t - alpha_{t|t-1} - beta_{t|t-1} log P_B,t
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def static_ols(y: np.ndarray, x: np.ndarray, fit_slice: slice):
    X = np.column_stack([np.ones(len(x[fit_slice])), x[fit_slice]])
    a, b = np.linalg.lstsq(X, y[fit_slice], rcond=None)[0]
    return np.full(len(y), a), np.full(len(y), b)


def rolling_ols(y: np.ndarray, x: np.ndarray, window: int):
    """Rolling OLS over the previous `window` days (excludes day t)."""
    n = len(y)
    a = np.full(n, np.nan)
    b = np.full(n, np.nan)
    cy, cx = np.cumsum(np.r_[0, y]), np.cumsum(np.r_[0, x])
    cxx, cxy = np.cumsum(np.r_[0, x * x]), np.cumsum(np.r_[0, x * y])
    m = window
    for t in range(window, n):
        sx, sy = cx[t] - cx[t - m], cy[t] - cy[t - m]
        sxx, sxy = cxx[t] - cxx[t - m], cxy[t] - cxy[t - m]
        var = sxx - sx * sx / m
        if var <= 0:
            continue
        b[t] = (sxy - sx * sy / m) / var
        a[t] = (sy - b[t] * sx) / m
    return a, b


def kalman(y: np.ndarray, x: np.ndarray, q_alpha: float = 1e-9, q_beta: float = 1e-7,
           obs_var: float | None = None, init: tuple | None = None):
    """Random-walk state [alpha, beta] with state noise diag(q_alpha, q_beta)
    and observation noise obs_var (the spread variance).  Returns the *prior*
    estimates theta_{t|t-1} (what was known before observing day t), the
    one-step forecast error e_t and its variance Q_t.

    Small state noise keeps the filter from absorbing the mean-reverting
    spread itself: it tracks slow hedge-ratio drift, not daily noise."""
    n = len(y)
    Wv = np.diag([q_alpha, q_beta])
    theta = np.zeros(2) if init is None else np.array(init, float)
    P = np.eye(2) * (1.0 if init is None else 1e-3)
    R = np.var(y) * 1e-3 if obs_var is None else obs_var
    a_prior, b_prior = np.empty(n), np.empty(n)
    err, Q = np.empty(n), np.empty(n)
    for t in range(n):
        P = P + Wv
        H = np.array([1.0, x[t]])
        a_prior[t], b_prior[t] = theta
        e = y[t] - H @ theta
        q = H @ P @ H + R
        K = P @ H / q
        theta = theta + K * e
        P = P - np.outer(K, H) @ P
        err[t], Q[t] = e, q
    return a_prior, b_prior, err, Q


@dataclass
class OUParams:
    theta: float      # long-run mean
    kappa: float      # speed of mean reversion (per day)
    sigma: float      # instantaneous volatility (per sqrt day)
    half_life: float
    sigma_eq: float   # stationary standard deviation = sigma / sqrt(2 kappa)
    r2: float
    valid: bool


def fit_ou(s: np.ndarray, dt: float = 1.0) -> OUParams:
    """Exact-discretisation fit: S_{t+1} = c + phi S_t + eps.
    kappa = -ln(phi)/dt, theta = c/(1-phi), sigma = sd(eps) sqrt(2 kappa/(1-phi^2))."""
    s = s[np.isfinite(s)]
    X = np.column_stack([np.ones(len(s) - 1), s[:-1]])
    coef, *_ = np.linalg.lstsq(X, s[1:], rcond=None)
    c, phi = coef
    resid = s[1:] - X @ coef
    sd = resid.std(ddof=2)
    r2 = 1 - resid.var() / s[1:].var()
    if not (0 < phi < 1):
        return OUParams(np.nan, np.nan, np.nan, np.inf, np.nan, r2, False)
    kappa = -np.log(phi) / dt
    theta = c / (1 - phi)
    sigma = sd * np.sqrt(2 * kappa / (1 - phi**2))
    return OUParams(theta, kappa, sigma, np.log(2) / kappa, sigma / np.sqrt(2 * kappa), r2, True)
