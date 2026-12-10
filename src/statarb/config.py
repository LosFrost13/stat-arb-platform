"""All limits and model parameters for the statistical-arbitrage platform.
Values follow the illustrative configuration in the brief (QFI Project 02)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

INDUSTRIES = ["ConsumerStaples", "Banking", "Payments", "Energy", "Retail",
              "Technology", "Telecom", "Logistics"]


@dataclass(frozen=True)
class DataConfig:
    source: str = "synthetic"
    start: str = "2014-01-01"
    end: str = "2024-12-31"
    stocks_per_industry: int = 24
    seed: int = 42
    min_price: float = 5.0
    min_adv_usd: float = 10e6
    min_mcap_usd: float = 5e9          # applied when point-in-time market caps are available


@dataclass(frozen=True)
class SelectionConfig:
    formation_days: int = 504          # 2y lookback: 378d discovery + 126d validation
    validation_days: int = 126
    min_return_corr: float = 0.60      # correlation pre-screen (daily log returns)
    fdr_q: float | None = 0.10         # Benjamini-Hochberg FDR; None = plain p-value cut-off
    pvalue_cutoff: float = 0.05        # used when fdr_q is None (practitioner mode)
    validation_adf_p: float = 0.25     # validation spread must still look stationary
    min_half_life: float = 2.0
    max_half_life: float = 40.0
    max_corr_cluster_dist: float = 0.6 # hierarchical clustering cut (1 - corr)
    use_baskets: bool = True           # Johansen triples within a cluster


@dataclass(frozen=True)
class SignalConfig:
    zscore_window: int = 60
    entry_grid: tuple = (1.5, 2.0, 2.5) # fitted on formation data only
    exit_z: float = 0.0                # exit when z crosses zero
    stop_z: float = 3.5
    max_holding_days: int = 20
    rolling_ols_window: int = 120
    kalman_q_alpha: float = 2.5e-7     # state noise of the intercept (slow drift)
    kalman_q_beta: float = 1e-7        # state noise of the hedge ratio
    ou_k_grid: tuple = (0.5, 1.0, 1.5) # OU entry: expected gain >= k * sigma_eq + costs
    hedge_rebalance_tol: float = 0.10  # re-hedge leg B if beta moves > 10%


@dataclass(frozen=True)
class PortfolioConfig:
    initial_nav: float = 10_000_000.0
    max_active: int = 30
    max_capital_per_spread: float = 0.05   # basis: long-side notional / NAV
    max_gross: float = 2.00
    max_sector_share_of_gross: float = 0.25
    max_names_per_stock: int = 2           # a stock may appear in at most 2 spreads
    max_stock_net: float = 0.06            # aggregated net exposure per stock / NAV
    risk_aversion: float = 5.0
    review_every_days: int = 21            # monthly pair review


@dataclass(frozen=True)
class CostConfig:
    commission_per_share: float = 0.005
    impact_coef: float = 0.5
    cash_rate: float = 0.02
    gc_borrow_fee: float = 0.0030
    partial_fill_prob: float = 0.05        # chance a leg only half-fills on day 1
    partial_fill_fraction: float = 0.5


@dataclass(frozen=True)
class RiskConfig:
    rolling_adf_window: int = 126
    max_adf_p: float = 0.50                # disable new entries above this
    max_half_life_mult: float = 3.0        # vs half-life at selection
    min_adv_usd: float = 10e6


@dataclass(frozen=True)
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    signal: SignalConfig = field(default_factory=SignalConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    backtest_start: str = "2016-01-01"     # after the first 2-year formation window
    holdout_start: str = "2023-01-01"      # locked final test
