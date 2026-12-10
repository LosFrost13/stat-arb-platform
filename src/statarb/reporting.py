"""Figures for the README / report."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .plotting import INK2, NEG, POS, SERIES, caption, plt, style


def fig_nav(navs: dict, path, note, holdout):
    style()
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for i, (k, s) in enumerate(navs.items()):
        ax.plot(s.index, s / s.iloc[0] * 100, color=SERIES[i], lw=1.6, label=k)
    ax.axvline(pd.Timestamp(holdout), color=INK2, lw=0.8, ls="--")
    ax.text(pd.Timestamp(holdout), ax.get_ylim()[1], " locked holdout", va="top", fontsize=8, color=INK2)
    ax.set_ylabel("NAV (start = 100)")
    ax.set_title("Walk-forward NAV by hedge / signal variant, net of costs")
    ax.legend(fontsize=8)
    caption(fig, note)
    fig.savefig(path)
    plt.close(fig)


def fig_signal_example(dates, z, events, entry, name, path, note):
    style()
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.plot(dates, z, color=SERIES[0], lw=1.4, label="Spread z-score")
    for lvl, lab in [(entry, f"short entry +{entry:g}"), (-entry, f"long entry -{entry:g}")]:
        ax.axhline(lvl, color=INK2, lw=0.8, ls="--")
        ax.text(dates[0], lvl, " " + lab, fontsize=8, color=INK2, va="bottom")
    ax.axhline(0, color=INK2, lw=0.6)
    for d, kind in events:
        if d in dates:
            i = list(dates).index(d)
            ax.plot(d, z[i], marker="o" if kind == "entry" else "s", ms=8,
                    color=SERIES[1] if kind == "entry" else SERIES[2],
                    mec="white", mew=1.5, ls="none")
    ax.plot([], [], marker="o", color=SERIES[1], ls="none", label="entry signal")
    ax.plot([], [], marker="s", color=SERIES[2], ls="none", label="exit signal")
    ax.set_title(f"Mean-reversion signals on {name}")
    ax.set_ylabel("z-score")
    ax.legend(fontsize=8, ncol=3, loc="lower right")
    caption(fig, note)
    fig.savefig(path)
    plt.close(fig)


def fig_trade_economics(parts: dict, title, path, note):
    style()
    k = list(parts)
    v = np.array(list(parts.values()))
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar(k, v, color=[POS if x >= 0 else NEG for x in v], width=0.6)
    for i, x in enumerate(v):
        lab = f"${x:,.0f}" if x >= 0 else f"-${-x:,.0f}"
        ax.text(i, x + (abs(v).max() * 0.03 if x >= 0 else -abs(v).max() * 0.08), lab,
                ha="center", fontsize=8, color=INK2)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylabel("P&L ($)")
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    caption(fig, note)
    fig.savefig(path)
    plt.close(fig)


def fig_hedge_ratio(dates, series: dict, path, title, note):
    style()
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for i, (k, s) in enumerate(series.items()):
        ax.plot(dates, s, color=SERIES[i] if k != "true" else "#191919",
                lw=1.0 if k == "true" else 1.5, ls="--" if k == "true" else "-", label=k)
    ax.set_ylabel("Hedge ratio (beta)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    caption(fig, note)
    fig.savefig(path)
    plt.close(fig)


def fig_selection_quality(rev: pd.DataFrame, path, note):
    style()
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.plot(rev["date"], rev["precision"], color=SERIES[0], label="precision (selected that are truly cointegrated)")
    ax.plot(rev["date"], rev["recall"], color=SERIES[1], label="recall (live true pairs found)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Pair-selection quality at each monthly review")
    ax.legend(fontsize=8, loc="center right")
    caption(fig, note)
    fig.savefig(path)
    plt.close(fig)


def fig_exit_reasons(tab: pd.DataFrame, path, note):
    style()
    fig, ax = plt.subplots(figsize=(7, 3.2))
    left = np.zeros(len(tab))
    for i, c in enumerate(tab.columns):
        ax.barh(tab.index, tab[c], left=left, color=SERIES[i], height=0.6, label=c,
                edgecolor="white", linewidth=1.5)
        left += tab[c].values
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of round trips")
    ax.legend(fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    ax.set_title("How positions were closed", pad=28)
    ax.grid(axis="y", visible=False)
    caption(fig, note)
    fig.savefig(path)
    plt.close(fig)
