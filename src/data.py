"""Load the Nasdaq-100 splits and the cross-asset inputs from data/."""
from __future__ import annotations

import os

import pandas as pd

NDX_FILES = [
    "train/nasdaq100_2000-2012.csv",
    "validation/nasdaq100_2013-2017.csv",
    "online_learning/nasdaq100_2018-2023.csv",
    "test/nasdaq100_2024-2025.csv",
]


def _read(path: str, col: str) -> pd.Series:
    d = pd.read_csv(path, parse_dates=["date"]).set_index("date")[col].astype(float).dropna()
    return d[~d.index.duplicated()].sort_index()


def load_nasdaq(data_dir: str = "data", files: list[str] | None = None) -> pd.Series:
    """Daily Nasdaq-100 closes (FRED series NASDAQ100). The split files are joined in date order,
    because the model walks forward through the whole history."""
    parts = [_read(os.path.join(data_dir, f), "close") for f in (files or NDX_FILES)]
    s = pd.concat(parts).sort_index()
    s = s[~s.index.duplicated()]
    s = s[s > 0]
    s.name = "close"
    return s


def load_cross_assets(data_dir: str = "data") -> dict:
    """Other markets the memory model looks at (previous-day moves only):
    gold futures, US Treasury bonds (IEF total return) and the 3-month T-bill yield."""
    d = os.path.join(data_dir, "cross_assets")
    return {
        "gold": ("price", _read(os.path.join(d, "gold_futures.csv"), "close")),
        "bonds": ("price", _read(os.path.join(d, "us_bond_ief_total_return.csv"), "ief_adj_close")),
        "rates": ("yield", _read(os.path.join(d, "us_tbill_3m_yield.csv"), "tbill_3m_yield_pct")),
    }
