"""Causal features and the 5-day target. Every value at row t uses closes up to and including t."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import Config


def ewma_vol(close: pd.Series, lam: float) -> pd.Series:
    """Daily volatility σ_t: EWMA of squared log returns (RiskMetrics, λ = 0.94)."""
    r = np.log(close).diff()
    return np.sqrt(r.pow(2).ewm(alpha=1 - lam, adjust=False).mean())


def technical_indicators(close: pd.Series, cfg: Config) -> pd.DataFrame:
    """MACD = EMA12 - EMA26, signal = EMA9(MACD), histogram = MACD - signal.
    RSI(14) with Wilder smoothing. Stochastic %K(14) on closes, %D = SMA3(%K)."""
    ema_f = close.ewm(span=cfg.macd_fast, adjust=False).mean()
    ema_s = close.ewm(span=cfg.macd_slow, adjust=False).mean()
    macd = ema_f - ema_s
    signal = macd.ewm(span=cfg.macd_signal, adjust=False).mean()
    d = close.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / cfg.rsi_period, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / cfg.rsi_period, adjust=False).mean()
    rsi = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    rsi = rsi.where(loss > 0, 100.0)
    lo = close.rolling(cfg.stoch_period).min()
    hi = close.rolling(cfg.stoch_period).max()
    k = 100 * (close - lo) / (hi - lo).replace(0, np.nan)
    dd = k.rolling(cfg.stoch_smooth).mean()
    return pd.DataFrame({"macd": macd, "macd_signal": signal, "macd_hist": macd - signal,
                         "rsi": rsi, "stoch_k": k, "stoch_d": dd})


def mean_reversion_signals(close: pd.Series, cfg: Config) -> pd.DataFrame:
    """z20 = Bollinger z-score, dist50 = stretch from the 50-day average in σ units, rsi2 = 2-day RSI."""
    sma = close.rolling(cfg.mr_window).mean()
    sd = close.rolling(cfg.mr_window).std()
    z20 = (close - sma) / sd.replace(0, np.nan)
    sig = ewma_vol(close, cfg.lam_fast)
    sma50 = close.rolling(cfg.mr_long_window).mean()
    dist50 = np.log(close / sma50) / (sig * math.sqrt(cfg.mr_long_window))
    d = close.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / 2, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / 2, adjust=False).mean()
    rsi2 = (100 - 100 / (1 + gain / loss.replace(0, np.nan))).where(loss > 0, 100.0)
    return pd.DataFrame({"z20": z20, "dist50": dist50, "rsi2": rsi2})


def cross_features(close: pd.Series, others: dict) -> dict:
    """Recent moves of other markets taken from the PREVIOUS day (markets close at different times,
    so same-day values could leak). Prices: last-5-day and prior-15-day moves in their own σ units.
    Yields: 5- and 20-day change in percentage points."""
    feats = {}
    for key, (kind, ser) in others.items():
        al = ser.reindex(ser.index.union(close.index)).ffill().reindex(close.index).shift(1)
        if kind == "price":
            r = np.log(al).diff()
            sg = np.sqrt(r.pow(2).ewm(alpha=0.06, adjust=False).mean())
            z = (r / sg.shift(1)).clip(-6, 6)
            s5 = z.rolling(5).sum()
            feats[f"f_x_{key}_5d"] = s5 / math.sqrt(5)
            feats[f"f_x_{key}_20d"] = (z.rolling(20).sum() - s5) / math.sqrt(15)
        else:
            feats[f"f_x_{key}_5d"] = al.diff(5)
            feats[f"f_x_{key}_20d"] = al.diff(20)
    return feats


def build_features(close: pd.Series, cfg: Config, cross: dict | None = None) -> pd.DataFrame:
    """Columns: f_* features (standardised causally), vol_pct, y (target, uses the future),
    fwd_ret, close.

    Target: y_t = (log return from t to t+h) / (σ_t · √h), the next-h-day move in volatility units."""
    r = np.log(close).diff()
    var_f = r.pow(2).ewm(alpha=1 - cfg.lam_fast, adjust=False).mean()
    var_s = r.pow(2).ewm(alpha=1 - cfg.lam_slow, adjust=False).mean()
    sig = np.sqrt(var_f)
    scale = sig.shift(1) if cfg.vol_targeting else r.expanding(min_periods=60).std().shift(1)
    z = (r / scale).clip(-6, 6)

    seg = cfg.window // cfg.n_seg
    feats = {}
    for k in range(cfg.n_seg):  # k=0 is the most recent segment
        feats[f"f_seg{k}"] = z.shift(k * seg).rolling(seg).sum() / math.sqrt(seg)
    feats["f_trend"] = z.rolling(cfg.trend_window).sum() / math.sqrt(cfg.trend_window)
    vol_pct = sig.rolling(cfg.vol_rank_window, min_periods=252).rank(pct=True)
    if cfg.vol_features:
        feats["f_vol_ratio"] = 0.5 * np.log(var_f / var_s)
        feats["f_vol_level"] = vol_pct
    ind_cols = []
    if cfg.indicators:
        ind = technical_indicators(close, cfg)
        px_vol = close * sig
        feats["f_macd"] = ind["macd"] / px_vol
        feats["f_macd_hist"] = ind["macd_hist"] / px_vol
        feats["f_rsi"] = (ind["rsi"] - 50) / 50
        feats["f_stoch_k"] = ind["stoch_k"] / 100 - 0.5
        feats["f_stoch_kd"] = (ind["stoch_k"] - ind["stoch_d"]) / 100
        ind_cols = ["f_macd", "f_macd_hist", "f_rsi", "f_stoch_k", "f_stoch_kd"]
    mr_cols = []
    if cfg.mean_reversion:
        mr = mean_reversion_signals(close, cfg)
        feats["f_mr_z20"] = mr["z20"].clip(-4, 4)
        feats["f_mr_dist50"] = mr["dist50"].clip(-5, 5)
        feats["f_mr_rsi2"] = (mr["rsi2"] - 50) / 50
        mr_cols = ["f_mr_z20", "f_mr_dist50", "f_mr_rsi2"]
    x_cols = []
    if cfg.cross_assets and cross:
        xf = cross_features(close, cross)
        feats.update(xf)
        x_cols = list(xf)
    X = pd.DataFrame(feats)
    mu = X.expanding(min_periods=cfg.std_min_periods).mean().shift(1)
    sd = X.expanding(min_periods=cfg.std_min_periods).std().shift(1)
    X = (X - mu) / sd
    ctx = [c for c in X.columns if not c.startswith("f_seg") and c not in ind_cols and c not in mr_cols
           and c not in x_cols]
    X[ctx] = X[ctx] * cfg.context_weight
    if ind_cols:
        X[ind_cols] = X[ind_cols] * cfg.indicator_weight
    if mr_cols:
        X[mr_cols] = X[mr_cols] * cfg.mr_weight
    if x_cols:
        X[x_cols] = X[x_cols] * cfg.cross_weight

    out = X.copy()
    out["vol_pct"] = vol_pct
    fwd = r.rolling(cfg.h).sum().shift(-cfg.h)        # sum of r_{t+1..t+h}
    out["y"] = fwd / (sig * math.sqrt(cfg.h))          # forward return in σ units
    out["fwd_ret"] = r.shift(-1)
    out["close"] = close
    return out


def feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("f_")]


def valid_rows(feat: pd.DataFrame) -> np.ndarray:
    """Days where every feature is available (the first ~1-2 years are warm-up)."""
    return (~feat[feature_cols(feat)].isna().any(axis=1) & feat["vol_pct"].notna()).to_numpy()
