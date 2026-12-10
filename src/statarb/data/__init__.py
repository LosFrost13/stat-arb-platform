"""Data layer: synthetic ground-truth universe or real Yahoo Finance prices."""
from __future__ import annotations

import pickle

from ..config import DATA_DIR, DataConfig


def load_data(cfg: DataConfig = DataConfig(), refresh: bool = False) -> dict:
    if cfg.source == "yahoo":                # real data is read from local files in data/real/
        from .yahoo import load_yahoo
        return load_yahoo(cfg)
    import hashlib
    DATA_DIR.mkdir(exist_ok=True)
    cache = DATA_DIR / f"raw_{cfg.source}_{hashlib.md5(repr(cfg).encode()).hexdigest()[:8]}.pkl"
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
