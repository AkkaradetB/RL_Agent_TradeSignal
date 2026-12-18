"""Non-AI baselines: buy & hold, the 200-day trend rule, a mean-reversion rule and grid trading."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .features import ewma_vol, mean_reversion_signals, valid_rows


def run_trend_rule(feat: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Classic trend-following rule (no learning): long when the close is above its 200-day
    average, otherwise in cash. Re-checked every day."""
    close = feat["close"]
    ma = close.rolling(cfg.trend_ma).mean()
    valid = valid_rows(feat) & ma.notna().to_numpy()
    out = pd.DataFrame({"pred_mean": np.nan}, index=feat.index)
    out["pred_sign"] = 1.0
    out["predicted"] = valid
    out["valid"] = valid
    out["accepted"] = valid & (close > ma).to_numpy()
    out["y"] = feat["y"].to_numpy()
    out["fwd_ret"] = feat["fwd_ret"].to_numpy()
    return out


def run_buy_and_hold(feat: pd.DataFrame) -> pd.DataFrame:
    """Always long."""
    valid = valid_rows(feat)
    out = pd.DataFrame({"pred_mean": np.nan}, index=feat.index)
    out["pred_sign"] = 1.0
    out["predicted"] = valid
    out["valid"] = valid
    out["accepted"] = valid
    out["y"] = feat["y"].to_numpy()
    out["fwd_ret"] = feat["fwd_ret"].to_numpy()
    return out


def run_mean_reversion(feat: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Classic mean-reversion rule (no learning): when the price is stretched beyond its Bollinger band
    (|z20| >= 1, z20 = (close - 20-day average) / 20-day std), bet on a move back to the average:
    z20 <= -1 -> long, z20 >= +1 -> short, otherwise no trade. Held for h = 5 days like the RL agent."""
    z = mean_reversion_signals(feat["close"], cfg)["z20"].to_numpy()
    valid = valid_rows(feat) & ~np.isnan(z)
    out = pd.DataFrame({"pred_mean": np.nan, "z20": z}, index=feat.index)
    out["pred_sign"] = np.where(z < 0, 1.0, -1.0)
    out["predicted"] = valid
    out["valid"] = valid
    out["accepted"] = valid & (np.abs(z) >= cfg.mr_entry_z)
    out["y"] = feat["y"].to_numpy()
    out["fwd_ret"] = feat["fwd_ret"].to_numpy()
    return out


def run_grid_trading(feat: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Classic grid trading (no learning). Grid lines every 1 daily σ of price around the 20-day average.
    For each level the price is BELOW the centre, hold +1/4 of a full long (full long at 4 levels);
    for each level ABOVE, hold -1/4 (full short at 4 levels). Re-checked every day: it buys dips and
    sells rallies in steps. pred_sign holds the fractional position (-1 .. +1)."""
    close = feat["close"]
    sig = ewma_vol(close, cfg.lam_fast)
    center = close.rolling(cfg.grid_center).mean()
    level = ((close - center) / (cfg.grid_step_sigma * sig * close)).round().clip(-cfg.grid_levels, cfg.grid_levels)
    pos = (-level / cfg.grid_levels).to_numpy()
    valid = valid_rows(feat) & center.notna().to_numpy() & ~np.isnan(pos)
    pos = np.where(valid, pos, 0.0) + 0.0
    out = pd.DataFrame({"pred_mean": np.nan, "grid_level": level.to_numpy()}, index=feat.index)
    out["pred_sign"] = pos                     # fractional position
    out["predicted"] = valid
    out["valid"] = valid
    out["accepted"] = valid & (pos != 0)
    out["y"] = feat["y"].to_numpy()
    out["fwd_ret"] = feat["fwd_ret"].to_numpy()
    return out
