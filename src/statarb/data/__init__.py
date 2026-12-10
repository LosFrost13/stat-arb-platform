"""Data layer: synthetic ground-truth universe or real Yahoo Finance prices."""
from __future__ import annotations

import pickle

from ..config import DATA_DIR, DataConfig


def load_data(cfg: DataConfig = DataConfig(), refresh: bool = False) -> dict:
    DATA_DIR.mkdir(exist_ok=True)
    cache = DATA_DIR / f"raw_{cfg.source}_{cfg.seed}.pkl"
    if cache.exists() and not refresh:
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    if cfg.source == "synthetic":
        from .synthetic import generate_market
        data = generate_market(cfg)
    elif cfg.source == "yahoo":
        from .yahoo import load_yahoo
        data = load_yahoo(cfg)
    else:
        raise ValueError(cfg.source)
    with open(cache, "wb") as fh:
        pickle.dump(data, fh)
    return data
