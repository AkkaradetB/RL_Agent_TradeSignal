"""Forecast-quality metrics (hit rate, coverage, average outcome) per split."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import SPLITS


def period(df: pd.DataFrame, name: str) -> pd.DataFrame:
    a, b = SPLITS[name]
    return df.loc[a:b]


def metrics(df: pd.DataFrame) -> dict:
    """On days where the model could act and the outcome is known:
    coverage  = share of days with a trade (long or short),
    hit_rate  = share of trades whose direction was right,
    z_vs_50   = z-score of the hit rate against a coin flip,
    mean_signed_outcome = average of (direction × y), in σ units."""
    e = df[df["predicted"] & df["y"].notna()]
    n_all = len(e)
    a = e[e["accepted"]]
    n = len(a)
    res = {"n_days": n_all, "n_trades": n, "coverage": n / n_all if n_all else np.nan}
    if n == 0:
        return res
    hit = (a["pred_sign"] * a["y"] > 0).to_numpy()
    hr = hit.mean()
    res.update({
        "hit_rate": hr,
        "z_vs_50": (hr - 0.5) / math.sqrt(0.25 / n),
        "up_rate_when_trading": float((a["y"] > 0).mean()),
        "mean_signed_outcome": float((a["pred_sign"] * a["y"]).mean()),
    })
    return res
