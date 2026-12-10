"""Automated pair / basket selection.

Pipeline for one formation window (data up to the review date only):
  1. universe filters (price, liquidity, shortability)            universe.py
  2. candidate generation: same-industry pairs and pairs in the same
     hierarchical-clustering cluster of the return-correlation matrix,
     with a return-correlation and PCA-loading-similarity screen
  3. Engle-Granger test in both directions on the *discovery* window
  4. Benjamini-Hochberg control of the false discovery rate across all
     tests (hundreds of pairs are tested each month)
  5. half-life bounds
  6. out-of-sample stability: the discovery hedge ratio must still give a
     stationary spread on the held-back *validation* window
  7. Johansen trace test for 3-stock baskets inside each cluster
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from statsmodels.tsa.adfvalues import mackinnonp
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from .config import SelectionConfig


@dataclass
class Spread:
    legs: tuple              # tickers, first leg has weight +1
    weights: np.ndarray      # log-price weights incl. first leg (=1)
    alpha: float
    half_life: float
    pvalue: float
    kind: str                # "pair" or "basket"
    industry: str
    val_pvalue: float = np.nan

    @property
    def name(self):
        return "/".join(self.legs)


def ols(y, x):
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef[0], coef[1:], y - X @ coef


def adf_t(e, lags: int = 1):
    """ADF t-statistic on residuals (no constant), fixed lag order."""
    de = np.diff(e)
    y = de[lags:]
    cols = [e[lags:-1]] + [de[lags - j - 1:len(de) - j - 1] for j in range(lags)]
    X = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    s2 = resid @ resid / (len(y) - X.shape[1])
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[0, 0])
    return coef[0] / se


def eg_pvalue(e, n_vars: int = 2):
    """Engle-Granger p-value: ADF on OLS residuals, MacKinnon (2010) tables."""
    return float(mackinnonp(adf_t(e), regression="c", N=n_vars))


def half_life(e):
    de = np.diff(e)
    X = np.column_stack([np.ones(len(e) - 1), e[:-1]])
    b = np.linalg.lstsq(X, de, rcond=None)[0][1]
    return -np.log(2) / np.log(1 + b) if -1 < b < 0 else np.inf


def benjamini_hochberg(p: np.ndarray, q: float) -> np.ndarray:
    n = len(p)
    if n == 0:
        return np.zeros(0, bool)
    order = np.argsort(p)
    thresh = q * np.arange(1, n + 1) / n
    passed = p[order] <= thresh
    k = np.max(np.where(passed)[0]) + 1 if passed.any() else 0
    out = np.zeros(n, bool)
    out[order[:k]] = True
    return out


def candidate_pairs(logp: pd.DataFrame, industry: pd.Series, cfg: SelectionConfig):
    r = logp.diff().dropna()
    corr = r.corr()
    # hierarchical clustering on correlation distance
    dist = (1 - corr).clip(lower=0).to_numpy(copy=True)
    np.fill_diagonal(dist, 0)
    Z = linkage(squareform(dist, checks=False), method="average")
    cluster = pd.Series(fcluster(Z, t=cfg.max_corr_cluster_dist, criterion="distance"), index=corr.index)
    # PCA loadings similarity (top 5 components of standardised returns)
    rs = (r - r.mean()) / r.std()
    _, _, vt = np.linalg.svd(rs.values, full_matrices=False)
    load = pd.DataFrame(vt[:5].T, index=r.columns)
    norm = np.linalg.norm(load.values, axis=1)
    rows = []
    for a, b in combinations(corr.index, 2):
        same_ind = industry[a] == industry[b]
        same_cl = cluster[a] == cluster[b]
        if not (same_ind or same_cl):
            continue
        c = corr.loc[a, b]
        pca_sim = float(load.loc[a] @ load.loc[b] / (norm[corr.index.get_loc(a)] * norm[corr.index.get_loc(b)]))
        if c >= cfg.min_return_corr and pca_sim >= 0.5:
            rows.append((a, b, c, pca_sim, same_ind, same_cl))
    return pd.DataFrame(rows, columns=["a", "b", "corr", "pca_sim", "same_industry", "same_cluster"]), cluster, corr


def select_spreads(logp: pd.DataFrame, industry: pd.Series, cfg: SelectionConfig) -> tuple[list, pd.DataFrame]:
    """Return (list[Spread], diagnostics table) for one formation window."""
    n_val = cfg.validation_days
    disc, val = logp.iloc[:-n_val], logp.iloc[-n_val:]
    cands, cluster, corr = candidate_pairs(disc, industry, cfg)
    rows = []
    for c in cands.itertuples():
        best = None
        for y, x in [(c.a, c.b), (c.b, c.a)]:
            a, b, e = ols(disc[y].values, disc[x].values)
            p = eg_pvalue(e)
            if best is None or p < best[0]:
                best = (p, y, x, a, b[0], e)
        p, y, x, a, b, e = best
        rows.append({"y": y, "x": x, "corr": c.corr, "pca_sim": c.pca_sim, "alpha": a, "beta": b,
                     "pvalue": p, "half_life": half_life(e), "industry": industry[y],
                     "spread_sd": e.std()})
    diag = pd.DataFrame(rows)
    spreads = []
    if len(diag):
        if cfg.fdr_q is None:                         # practitioner mode: plain p-value cut-off
            diag["fdr_pass"] = diag["pvalue"].values < cfg.pvalue_cutoff
        else:                                         # strict mode: Benjamini-Hochberg FDR
            diag["fdr_pass"] = benjamini_hochberg(diag["pvalue"].values, cfg.fdr_q)
        diag["hl_pass"] = diag["half_life"].between(cfg.min_half_life, cfg.max_half_life)
        diag["beta_pass"] = diag["beta"] > 0.2
        val_p = []
        for r in diag.itertuples():
            if not (r.fdr_pass and r.hl_pass and r.beta_pass):
                val_p.append(np.nan)
                continue
            ev = val[r.y].values - r.alpha - r.beta * val[r.x].values
            val_p.append(_stability_p(ev, r.spread_sd, cfg))
        diag["val_pvalue"] = val_p
        diag["selected"] = diag["val_pvalue"] < cfg.validation_adf_p
        for r in diag[diag["selected"]].itertuples():
            spreads.append(Spread(legs=(r.y, r.x), weights=np.array([1.0, -r.beta]), alpha=r.alpha,
                                  half_life=r.half_life, pvalue=r.pvalue, kind="pair",
                                  industry=r.industry, val_pvalue=r.val_pvalue))
    if cfg.use_baskets:
        spreads += _baskets(disc, val, industry, corr, cfg, {s.legs[0] for s in spreads} | {s.legs[1] for s in spreads})
    return spreads, diag


def _stability_p(ev, disc_sd, cfg):
    """Out-of-sample stability on the validation window using the
    discovery-period hedge.  Returns the ADF p-value of the validation
    spread, or 1.0 if the spread drifted (mean shift > 2 discovery sd),
    blew up (sd > 2x) or its half-life left the allowed range."""
    if abs(ev.mean()) > 2 * disc_sd or ev.std() > 2 * disc_sd:
        return 1.0
    hl = half_life(ev - ev.mean())
    if not (cfg.min_half_life <= hl <= 2 * cfg.max_half_life):
        return 1.0
    return float(mackinnonp(adf_t(ev - ev.mean()), regression="c", N=1))


def _baskets(disc, val, industry, corr, cfg, used):
    """Johansen trace test on 3-stock baskets of mutually correlated names
    from the same industry, excluding names already used by a pair."""
    out = []
    C = corr.to_numpy()
    pos = {t: i for i, t in enumerate(corr.index)}
    D = disc.to_numpy()
    col = {t: i for i, t in enumerate(disc.columns)}
    for ind in industry.unique():
        names = [t for t in industry.index[industry == ind] if t in col and t not in used]
        for trio in combinations(names, 3):
            i, j, k = (pos[t] for t in trio)
            if min(C[i, j], C[i, k], C[j, k]) < cfg.min_return_corr - 0.1:
                continue
            res = coint_johansen(D[:, [col[t] for t in trio]], det_order=0, k_ar_diff=1)
            # 99% critical value as a multiple-testing guard
            if res.lr1[0] <= res.cvt[0, 2]:
                continue
            v = np.real(res.evec[:, 0])
            w = v / v[0]
            e = disc[list(trio)].values @ w
            hl = half_life(e - e.mean())
            if not (cfg.min_half_life <= hl <= cfg.max_half_life):
                continue
            ev = val[list(trio)].values @ w - e.mean()
            vp = _stability_p(ev, e.std(), cfg)
            if vp < cfg.validation_adf_p and (w[1:] < 0).all():
                out.append(Spread(legs=trio, weights=w, alpha=float(e.mean()), half_life=hl,
                                  pvalue=np.nan, kind="basket", industry=ind, val_pvalue=vp))
    return out
