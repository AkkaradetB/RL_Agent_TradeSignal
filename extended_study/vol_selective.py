"""
vol_selective.py: Volatility-Aware Selective Prediction prototype.

Implements the method in RESEARCH_SCOPE_US100.md (and the reusable core named in
PROJECT_SCOPE.md section 13):

  * causal features: multi-scale shape of vol-normalised returns, vol ratio, vol level
  * target: forward h-bar return in volatility units
  * online clustering memory with exponentially weighted centroids and outcome stats
  * three-part gate: similarity (radius shrinks in high vol) + confidence (t-stat)
    + utility (Beta-posterior on the cluster's shadow-scored track record)
  * shadow evaluation of every matched cluster, issued or not
  * memory retraction: removal, merging, ageing, size cap
  * strict walk-forward: an outcome is learned only once it is observable
  * baselines: no gating, kNN analog, AR direct regression, always-long, random abstention
  * evaluation: coverage, selective hit rate, z-scores, mean signed outcome, IC, MAE,
    risk-coverage curve + AURC, Sharpe/turnover after costs, per-regime and per-event
    breakdowns, stationary block bootstrap CIs
  * synthetic regime-switching generator with planted vol-conditional patterns and drift
  * self-contained HTML report (inline SVG, no plotting dependency)

Usage:
    python vol_selective.py selftest
    python vol_selective.py synthetic --seeds 1 2 3 4 5
    python vol_selective.py ndx --csv NASDAQ100.csv --h 1
    python vol_selective.py ndx --csv NASDAQ100.csv --h 1 --final-test   # touches the test period
    python vol_selective.py all                                          # everything + report.html
"""
from __future__ import annotations

import argparse
import html
import json
import math
import os
import sys
from collections import deque
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    h: int = 1                      # forecast horizon (bars)
    window: int = 20                # shape window (bars)
    n_seg: int = 5                  # segments in the shape window
    trend_window: int = 60          # longer-scale shape component
    lam_fast: float = 0.94          # EWMA decay, fast vol
    lam_slow: float = 0.99          # EWMA decay, slow vol
    vol_rank_window: int = 756      # ~3y for vol level percentile
    std_min_periods: int = 252      # causal feature standardisation warm-up
    context_weight: float = 0.4     # distance weight of trend / vol-ratio / vol-level vs shape
    indicators: bool = True         # add MACD, RSI, Stochastic features
    indicator_weight: float = 0.5   # distance weight of the indicator features
    cross_assets: bool = True       # multivariate window: add other markets' recent moves (previous day)
    cross_weight: float = 0.4       # distance weight of the cross-market features
    merge_util_prob: float = 0.35   # a cluster whose P(hit rate > 0.5) falls below this is "deteriorating":
                                    # merge it into its nearest neighbour (if within r_new), else remove it
    mean_reversion: bool = True     # add mean-reversion features (stretch from averages, RSI(2))
    mr_weight: float = 0.5          # distance weight of the mean-reversion features
    mr_window: int = 20             # Bollinger-style z-score window
    mr_long_window: int = 50        # distance from the 50-day average
    mr_entry_z: float = 1.0         # mean-reversion RULE: trade when |z| >= this
    # RL confirmation agent (contextual bandit over trend × vol × model signal × mean-reversion signal)
    rl_prior_n: float = 20.0        # pseudo-observations of "no edge" per state (shrinks early estimates to 0)
    rl_decay: float = 0.999         # forgetting per update, so the agent adapts when markets change
    rl_confidence_z: float = 1.0    # confirm a trade only if mean - z·se > cost (z=1 ≈ 84% confident)
    rl_cost: float = 0.02           # trading cost per decision, in σ units (~2 bp at 1% daily vol)
    rule_override_z: float = 1.5    # RL on your rule: override only if an alternative beats your rule's choice
                                    # with mean − 1.5·se > 0 (≈ 93% one-sided confidence)
    trend_trend_window: int = 60    # RL state: 60-day trend up/down
    trend_ma: int = 200             # trend RULE: long above the 200-day average, else cash
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    rsi_period: int = 14
    stoch_period: int = 14
    stoch_smooth: int = 3

    # ablation switches
    vol_targeting: bool = True      # normalise returns by EWMA vol (else expanding std)
    vol_features: bool = True       # include vol ratio / vol level features
    gating: bool = True             # False -> always predict with nearest cluster
    vol_gate: bool = True           # radius shrinks in high vol
    util_gate: bool = True          # require a good shadow track record
    retract_remove: bool = True
    retract_merge: bool = True
    retract_age: bool = True

    # memory
    r_new: float = 0.55             # join nearest cluster if closer than this, else create
    centroid_alpha: float = 0.05    # EW floor for centroid updates
    outcome_decay: float = 0.99     # EW decay of outcome statistics
    shadow_decay: float = 0.98      # EW decay of the shadow track record (Beta counts)
    shadow_min_n: float = 3.0       # cluster needs this many outcomes before it shadow-forecasts
    var_prior_n: float = 3.0        # pseudo-observations of unit variance in the t-stat

    # gate
    r_gate: float = 0.45            # base similarity radius (<= r_new)
    vol_shrink: float = 0.5         # radius / (1 + vol_shrink * max(0, 2*(vol_pct-0.5)))
    n_min: float = 8.0              # min effective outcomes for confidence
    t_min: float = 2.0              # min |t-stat| of cluster mean outcome
    util_min_obs: float = 4.0       # min shadow-scored forecasts
    util_prob: float = 0.6          # require P(hit rate > 0.5 | track record) >= this

    # retraction
    retract_every: int = 20
    retract_min_obs: float = 8.0
    retract_prob: float = 0.2       # remove if P(hit rate > 0.5) < this
    cusum_delta: float = 0.05       # Page-Hinkley/CUSUM on shadow misses: allowance
    cusum_h: float = 3.0            # ... and alarm threshold (drift detected -> remove cluster)
    merge_radius: float = 0.2
    max_age: int = 1000             # bars since last match
    max_clusters: int = 600

    @property
    def retraction(self) -> bool:
        return self.retract_remove or self.retract_merge or self.retract_age


ABLATIONS: dict[str, dict] = {
    "full": {},
    "no_gating": {"gating": False},
    "no_vol_gate": {"vol_gate": False},
    "no_vol_features": {"vol_features": False},
    "no_vol_targeting": {"vol_targeting": False},
    "no_util_gate": {"util_gate": False},
    "no_indicators": {"indicators": False},
    "no_mean_reversion": {"mean_reversion": False},
    "no_cross_assets": {"cross_assets": False},
    "no_retraction": {"retract_remove": False, "retract_merge": False, "retract_age": False},
    "removal_only": {"retract_merge": False, "retract_age": False},
    "merge_only": {"retract_remove": False, "retract_age": False},
    "ageing_only": {"retract_remove": False, "retract_merge": False},
}

# Chronological splits (the FRED series starts in 2000, so tuning starts there, not 1990)
SPLITS = {
    "tune": ("2000-01-01", "2012-12-31"),
    "validation": ("2013-01-01", "2017-12-31"),
    "test": ("2018-01-01", "2100-01-01"),
    "all": ("1900-01-01", "2100-01-01"),   # used for extra test assets (transfer, no retuning)
}


def set_eval_period(start: str | None, end: str | None = None):
    """Register a custom evaluation window (e.g. 2024-01-01 → now) as split 'eval'."""
    if start:
        SPLITS["eval"] = (start, end or "2100-01-01")


def period_label(P: str) -> str:
    if P == "validation":
        return "2013–2017 validation"
    if P == "test":
        return "2018–2026 held-out test"
    if P == "eval":
        a, b = (pd.Timestamp(x) for x in SPLITS["eval"])
        return f"test {a:%b %Y} – " + ("now" if b.year >= 2100 else f"{b:%b %Y}")
    if P == "all":
        return "full history"
    return P


def untouched_note(P: str) -> str:
    if P == "validation":
        return "The 2018–2026 test period is still untouched."
    if P == "eval":
        return ("Settings were tuned on 2000–2012 only and not changed. The model kept learning day by day "
                "until the test window. 2018–2023 is still unseen.")
    return ""


# Minimum history for an extra asset: ~260 bars before the first feature row is valid,
# then the memory needs time to learn before its forecasts mean anything.
MIN_HISTORY = 750
EVENTS = {
    "Dot-com bust 2000-02": ("2000-03-01", "2002-12-31"),
    "GFC 2008": ("2008-01-01", "2009-03-31"),
    "COVID 2020": ("2020-02-01", "2020-06-30"),
    "Rate shock 2022": ("2022-01-01", "2022-12-31"),
}

# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------


def load_close_csv(path: str) -> pd.Series:
    """Load a daily close series. Supports
    * FRED style: (date, value); blank / '.' values (holidays) are dropped;
    * Investing.com style: "Date","Price","Open","High","Low","Vol.","Change %", with MM/DD/YYYY
      dates, thousands separators and newest-first rows (e.g. 'Gold Futures Historical Data.csv').
    """
    df = pd.read_csv(path, encoding="utf-8-sig", thousands=",")
    cols = {c.strip().lower(): c for c in df.columns}
    if "date" in cols and ("price" in cols or "close" in cols):
        date_col = cols["date"]
        val_col = cols["price"] if "price" in cols else cols["close"]     # OHLCV files: use the Close
        dates = pd.to_datetime(df[date_col], format="%m/%d/%Y", errors="coerce")
        if dates.isna().all():
            dates = pd.to_datetime(df[date_col], errors="coerce")
    else:
        date_col, val_col = df.columns[0], df.columns[1]
        dates = pd.to_datetime(df[date_col], errors="coerce")
    s = pd.to_numeric(df[val_col].astype(str).str.replace(",", ""), errors="coerce")
    s.index = dates
    s = s[s.index.notna()]
    s = s.dropna()
    s = s[s > 0].sort_index()
    s.name = "close"
    s.attrs["asset_path"] = os.path.abspath(path)
    return s


def make_synthetic(n: int = 8000, seed: int = 0, drift_at: float = 0.5,
                   p_plant: float = 0.05, effect: float = 0.8) -> tuple[pd.Series, pd.DataFrame]:
    """Regime-switching price series with planted, volatility-conditional patterns.

    Four 20-day templates (in vol-normalised units). After a template completes, the next
    day carries a drift of +/- `effect` sigma, and the following 4 days +/- effect/3:
      T0: up            (flips to down after the drift point)
      T1: down          (stable)
      T2: up in high vol, down in low vol (volatility-conditional)
      T3: down          (flips to up after the drift point)
    Returns (close prices, ground-truth frame of planted outcome days).
    """
    rng = np.random.default_rng(seed)
    sig_state = np.array([0.008, 0.022])
    stay = 0.985
    templates = np.array([[+1, +1, -1, -1, +1],
                          [-1, -1, +1, +1, -1],
                          [+1, -1, +1, -1, +1],
                          [-1, +1, +1, +1, -1]], dtype=float)
    drift_idx = int(n * drift_at)

    state = np.zeros(n, dtype=int)
    for i in range(1, n):
        state[i] = state[i - 1] if rng.random() < stay else 1 - state[i - 1]
    noise = rng.standard_t(5, n) / math.sqrt(5 / 3)
    z = noise.copy()
    truth = []
    i = 300
    while i < n - 30:
        if rng.random() < p_plant:
            k = int(rng.integers(0, 4))
            seg_vals = np.repeat(templates[k], 4) * 0.9
            z[i:i + 20] = seg_vals + 0.35 * noise[i:i + 20]
            end = i + 19
            after = end >= drift_idx
            sign = {0: -1 if after else +1,
                    1: -1,
                    2: +1 if state[end] == 1 else -1,
                    3: +1 if after else -1}[k]
            z[end + 1] = sign * effect + noise[end + 1]
            z[end + 2:end + 6] = sign * effect / 3 + noise[end + 2:end + 6]
            truth.append({"pattern_end": end, "template": k, "sign": sign, "high_vol": state[end]})
            i += 26
        else:
            i += 1
    r = z * sig_state[state] + 0.0002
    close = 100 * np.exp(np.cumsum(r))
    idx = pd.bdate_range("1990-01-01", periods=n)
    return pd.Series(close, index=idx, name="close"), pd.DataFrame(truth)


def technical_indicators(close: pd.Series, cfg: Config) -> pd.DataFrame:
    """Classic indicators, all causal (row t uses closes up to t).

    MACD      = EMA(fast) - EMA(slow); signal = EMA(MACD, 9); histogram = MACD - signal
    RSI       = 100 - 100 / (1 + avg gain / avg loss), Wilder smoothing (alpha = 1/period)
    Stochastic %K = 100 * (close - lowest) / (highest - lowest) over `stoch_period`; %D = SMA(%K, 3).
              The FRED file has closes only, so highest/lowest are of the close, not intraday high/low.
    """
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
    """Mean-reversion measures, all causal (row t uses closes up to t).

    z20    = (close - SMA20) / std20 of the close: the Bollinger-band z-score. +2 = at the upper band.
    dist50 = log(close / SMA50) in units of expected 50-day volatility: how stretched vs the 50-day average.
    rsi2   = 2-day RSI (Connors-style short-term overbought/oversold), 0..100.
    """
    sma = close.rolling(cfg.mr_window).mean()
    sd = close.rolling(cfg.mr_window).std()
    z20 = (close - sma) / sd.replace(0, np.nan)
    r = np.log(close).diff()
    sig = np.sqrt(r.pow(2).ewm(alpha=1 - cfg.lam_fast, adjust=False).mean())
    sma50 = close.rolling(cfg.mr_long_window).mean()
    dist50 = np.log(close / sma50) / (sig * math.sqrt(cfg.mr_long_window))
    d = close.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / 2, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / 2, adjust=False).mean()
    rsi2 = (100 - 100 / (1 + gain / loss.replace(0, np.nan))).where(loss > 0, 100.0)
    return pd.DataFrame({"z20": z20, "dist50": dist50, "rsi2": rsi2})


_CROSS_CACHE: dict = {}


def cross_inputs(asset_path: str) -> dict:
    """Other series for the multivariate window: every other price CSV in the asset's folder
    (e.g. gold for Nasdaq, Nasdaq for gold), US bonds (IEF) and the 3-month T-bill yield."""
    if asset_path in _CROSS_CACHE:
        return _CROSS_CACHE[asset_path]
    folder = os.path.dirname(asset_path)
    out = {}
    for f in sorted(os.listdir(folder)):
        fp = os.path.join(folder, f)
        if (f.lower().endswith(".csv") and os.path.abspath(fp) != asset_path
                and ("nasdaq" in f.lower() or "gold" in f.lower())):   # fixed core set: new files don't change models
            try:
                key = "nasdaq" if "nasdaq" in f.lower() else asset_name(fp).lower().split()[0]
                out[key] = ("price", load_close_csv(fp))
            except Exception:
                pass
    m = load_macro(os.path.join(folder, MACRO_DIR))
    if m.get("bond") is not None:
        out["bonds"] = ("price", m["bond"])
    if m.get("tbill") is not None:
        out["rates"] = ("yield", m["tbill"])
    _CROSS_CACHE[asset_path] = out
    return out


def cross_features(close: pd.Series, others: dict) -> dict:
    """Recent moves of other markets, taken from the PREVIOUS day (markets close at different times,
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


def build_features(close: pd.Series, cfg: Config) -> pd.DataFrame:
    """All features at row t use closes up to and including t (causal). Columns:
    f_* features (standardised causally), vol_pct, y (target, uses the future), fwd_ret."""
    r = np.log(close).diff()
    var_f = r.pow(2).ewm(alpha=1 - cfg.lam_fast, adjust=False).mean()
    var_s = r.pow(2).ewm(alpha=1 - cfg.lam_slow, adjust=False).mean()
    sig = np.sqrt(var_f)
    if cfg.vol_targeting:
        scale = sig.shift(1)
    else:
        scale = r.expanding(min_periods=60).std().shift(1)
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
        px_vol = close * sig                       # MACD in units of today's daily price move (scale-free)
        feats["f_macd"] = ind["macd"] / px_vol
        feats["f_macd_hist"] = ind["macd_hist"] / px_vol
        feats["f_rsi"] = (ind["rsi"] - 50) / 50
        feats["f_stoch_k"] = ind["stoch_k"] / 100 - 0.5
        feats["f_stoch_kd"] = (ind["stoch_k"] - ind["stoch_d"]) / 100   # %K/%D crossover
        ind_cols = ["f_macd", "f_macd_hist", "f_rsi", "f_stoch_k", "f_stoch_kd"]
    mr_cols = []
    if cfg.mean_reversion:
        mr = mean_reversion_signals(close, cfg)
        feats["f_mr_z20"] = mr["z20"].clip(-4, 4)
        feats["f_mr_dist50"] = mr["dist50"].clip(-5, 5)
        feats["f_mr_rsi2"] = (mr["rsi2"] - 50) / 50
        mr_cols = ["f_mr_z20", "f_mr_dist50", "f_mr_rsi2"]
    x_cols = []
    if cfg.cross_assets and close.attrs.get("asset_path"):
        xf = cross_features(close, cross_inputs(close.attrs["asset_path"]))
        feats.update(xf)
        x_cols = list(xf)
    X = pd.DataFrame(feats)
    mu = X.expanding(min_periods=cfg.std_min_periods).mean().shift(1)
    sd = X.expanding(min_periods=cfg.std_min_periods).std().shift(1)
    X = (X - mu) / sd
    ctx = [c for c in X.columns if not c.startswith("f_seg") and c not in ind_cols and c not in mr_cols
           and c not in x_cols]
    X[ctx] = X[ctx] * cfg.context_weight  # shape drives the match; context conditions it
    if ind_cols:
        X[ind_cols] = X[ind_cols] * cfg.indicator_weight
    if mr_cols:
        X[mr_cols] = X[mr_cols] * cfg.mr_weight
    if x_cols:
        X[x_cols] = X[x_cols] * cfg.cross_weight

    out = X.copy()
    out["vol_pct"] = vol_pct
    fwd = r.rolling(cfg.h).sum().shift(-cfg.h)        # sum of r_{t+1..t+h}
    out["y"] = fwd / (sig * math.sqrt(cfg.h))          # forward return in vol units
    out["fwd_ret"] = r.shift(-1)                       # next-bar raw log return (for P&L)
    out["close"] = close
    return out


def feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("f_")]

# --------------------------------------------------------------------------------------
# Online pattern memory
# --------------------------------------------------------------------------------------


def _phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


class PatternMemory:
    """Online cluster memory. Rows are never reused, so (row, uid) stays a stable handle."""

    def __init__(self, dim: int, cfg: Config):
        self.cfg, self.dim = cfg, dim
        cap = 256
        self.C = np.zeros((cap, dim))
        self.alive = np.zeros(cap, bool)
        z = lambda: np.zeros(cap)  # noqa: E731
        self.count, self.w, self.w2, self.m, self.S = z(), z(), z(), z(), z()
        self.sa, self.sb, self.last, self.cus = z(), z(), z(), z()
        self.n = 0
        self.n_created = self.n_removed = self.n_merged = self.n_aged = self.n_util_merged = 0

    # ---- storage
    def _grow(self):
        cap = len(self.alive) * 2
        for name in ("C",):
            a = getattr(self, name)
            b = np.zeros((cap, self.dim)); b[:len(a)] = a; setattr(self, name, b)
        for name in ("alive", "count", "w", "w2", "m", "S", "sa", "sb", "last", "cus"):
            a = getattr(self, name)
            b = np.zeros(cap, a.dtype); b[:len(a)] = a; setattr(self, name, b)

    def size(self) -> int:
        return int(self.alive[:self.n].sum())

    # ---- queries
    def nearest(self, x: np.ndarray) -> tuple[int, float]:
        if self.n == 0 or not self.alive[:self.n].any():
            return -1, math.inf
        d = np.sqrt(((self.C[:self.n] - x) ** 2).sum(1) / self.dim)
        d[~self.alive[:self.n]] = math.inf
        j = int(np.argmin(d))
        return j, float(d[j])

    def stats(self, j: int) -> tuple[float, float, float]:
        """(mean outcome, effective n, t-stat)."""
        w, w2 = self.w[j], self.w2[j]
        if w <= 0:
            return 0.0, 0.0, 0.0
        neff = w * w / w2
        k = self.cfg.var_prior_n  # shrink variance toward 1 (targets are in vol units)
        var = (self.S[j] + k * 1.0) / (w + k)
        t = self.m[j] / math.sqrt(var / neff)
        return float(self.m[j]), float(neff), float(t)

    def utility(self, j: int) -> tuple[float, float]:
        """(P(hit rate > 0.5) under a Beta(1+a, 1+b) posterior, shadow observations)."""
        a, b = self.sa[j] + 1, self.sb[j] + 1
        mean = a / (a + b)
        sd = math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
        return _phi((mean - 0.5) / sd), float(self.sa[j] + self.sb[j])

    # ---- updates
    def learn(self, x: np.ndarray, y: float, t: int) -> int:
        j, d = self.nearest(x)
        if j < 0 or d > self.cfg.r_new:
            if self.n >= len(self.alive):
                self._grow()
            j = self.n; self.n += 1
            self.C[j] = x; self.alive[j] = True
            self.n_created += 1
        else:
            a = max(1.0 / (self.count[j] + 1), self.cfg.centroid_alpha)
            self.C[j] += a * (x - self.C[j])
        dec = self.cfg.outcome_decay
        self.count[j] += 1
        w_new = dec * self.w[j] + 1
        delta = y - self.m[j]
        self.m[j] += delta / w_new
        self.S[j] = dec * self.S[j] + delta * (y - self.m[j])
        self.w[j] = w_new
        self.w2[j] = dec * dec * self.w2[j] + 1
        self.last[j] = t
        return j

    def shadow_score(self, j: int, hit: bool):
        if j < 0 or j >= self.n or not self.alive[j]:
            return
        d = self.cfg.shadow_decay
        self.sa[j] = d * self.sa[j] + (1.0 if hit else 0.0)
        self.sb[j] = d * self.sb[j] + (0.0 if hit else 1.0)
        # one-sided CUSUM on the miss rate: detects a cluster whose meaning has changed
        self.cus[j] = max(0.0, self.cus[j] + (0.0 if hit else 1.0) - 0.5 - self.cfg.cusum_delta)

    def retract(self, t: int):
        cfg = self.cfg
        idx = np.flatnonzero(self.alive[:self.n])
        if cfg.retract_remove or cfg.retract_merge:
            for j in idx:
                if not self.alive[j]:
                    continue
                p, obs = self.utility(j)
                if cfg.retract_remove and self.cus[j] > cfg.cusum_h:        # drift alarm: meaning changed
                    self.alive[j] = False; self.n_removed += 1
                    continue
                if obs >= cfg.retract_min_obs and p < cfg.merge_util_prob:  # deteriorating utility
                    if cfg.retract_merge:
                        d = np.sqrt(((self.C[:self.n] - self.C[j]) ** 2).sum(1) / self.dim)
                        d[~self.alive[:self.n]] = math.inf; d[j] = math.inf
                        k = int(np.argmin(d))
                        if d[k] < cfg.r_new:                 # pool its evidence with the nearest neighbour
                            self._merge(k, j); self.n_util_merged += 1
                            continue
                    if cfg.retract_remove and p < cfg.retract_prob:
                        self.alive[j] = False; self.n_removed += 1
        if cfg.retract_age:
            stale = idx[(t - self.last[idx]) > cfg.max_age]
            for j in stale:
                if self.alive[j]:
                    self.alive[j] = False; self.n_aged += 1
        if cfg.retract_merge:
            idx = np.flatnonzero(self.alive[:self.n])
            if len(idx) > 1:
                C = self.C[idx]
                D = np.sqrt(((C[:, None, :] - C[None, :, :]) ** 2).sum(-1) / self.dim)
                np.fill_diagonal(D, math.inf)
                ii, jj = np.where(np.triu(D < cfg.merge_radius))
                for a, b in zip(idx[ii], idx[jj]):
                    if self.alive[a] and self.alive[b]:
                        self._merge(a, b)
        alive = np.flatnonzero(self.alive[:self.n])
        if len(alive) > cfg.max_clusters:  # cap: drop least recently matched
            drop = alive[np.argsort(self.last[alive])[: len(alive) - cfg.max_clusters]]
            self.alive[drop] = False; self.n_aged += len(drop)

    def _merge(self, a: int, b: int):
        wa, wb = self.w[a], self.w[b]
        W = wa + wb
        if W > 0:
            ma, mb = self.m[a], self.m[b]
            self.C[a] = (wa * self.C[a] + wb * self.C[b]) / W
            self.m[a] = (wa * ma + wb * mb) / W
            self.S[a] = self.S[a] + self.S[b] + wa * wb / W * (ma - mb) ** 2
        self.w[a] = W; self.w2[a] += self.w2[b]; self.count[a] += self.count[b]
        self.sa[a] += self.sa[b]; self.sb[a] += self.sb[b]; self.cus[a] = max(self.cus[a], self.cus[b])
        self.last[a] = max(self.last[a], self.last[b])
        self.alive[b] = False; self.n_merged += 1

# --------------------------------------------------------------------------------------
# Walk-forward selective forecaster
# --------------------------------------------------------------------------------------


def run_selective(feat: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, dict]:
    """Strict walk-forward run. At bar t the memory knows only outcomes y_s with s + h <= t."""
    cols = feature_cols(feat)
    X = feat[cols].to_numpy()
    y = feat["y"].to_numpy()
    vol_pct = feat["vol_pct"].to_numpy()
    n = len(feat)
    valid = ~np.isnan(X).any(1) & ~np.isnan(vol_pct)

    mem = PatternMemory(len(cols), cfg)
    pending: deque = deque()
    rec = {k: np.full(n, np.nan) for k in
           ("cluster", "dist", "radius", "pred_mean", "pred_sign", "neff", "tstat", "util_p", "util_obs")}
    accepted = np.zeros(n, bool)
    predicted = np.zeros(n, bool)
    reason = np.full(n, "", dtype=object)
    mem_size = np.zeros(n)

    for t in range(n):
        # 1. learn every outcome that has become observable by the close of bar t
        while pending and pending[0][0] + cfg.h <= t:
            s, j, psign = pending.popleft()
            if np.isnan(y[s]):
                continue
            if psign != 0:
                mem.shadow_score(j, psign * y[s] > 0)
            mem.learn(X[s], y[s], t)
        if cfg.retraction and t % cfg.retract_every == 0:
            mem.retract(t)
        mem_size[t] = mem.size()
        if not valid[t]:
            continue

        # 2. match, gate, forecast
        x = X[t]
        j, d = mem.nearest(x)
        radius = cfg.r_gate
        if cfg.vol_gate:
            radius = cfg.r_gate / (1 + cfg.vol_shrink * max(0.0, 2 * (vol_pct[t] - 0.5)))
        rec["radius"][t] = radius
        psign_shadow = 0
        if j >= 0:
            m, neff, tstat = mem.stats(j)
            up, uobs = mem.utility(j)
            sign = 1.0 if m > 0 else -1.0
            rec["cluster"][t] = j
            rec["dist"][t], rec["pred_mean"][t], rec["pred_sign"][t] = d, m, sign
            rec["neff"][t], rec["tstat"][t] = neff, tstat
            rec["util_p"][t], rec["util_obs"][t] = up, uobs
            predicted[t] = True
            if d <= cfg.r_new and mem.count[j] >= cfg.shadow_min_n:
                psign_shadow = int(sign)          # shadow forecast, issued or not
            sim_ok = d <= radius
            conf_ok = neff >= cfg.n_min and abs(tstat) >= cfg.t_min
            util_ok = (not cfg.util_gate) or (uobs >= cfg.util_min_obs and up >= cfg.util_prob)
            if not cfg.gating:
                accepted[t], reason[t] = True, "accepted"
            elif not sim_ok:
                reason[t] = "novel_pattern"
            elif not conf_ok:
                reason[t] = "low_confidence"
            elif not util_ok:
                reason[t] = "poor_track_record"
            else:
                accepted[t], reason[t] = True, "accepted"
        else:
            reason[t] = "empty_memory"
        pending.append((t, j, psign_shadow))

    out = pd.DataFrame(rec, index=feat.index)
    out["valid"] = valid
    out["predicted"] = predicted
    out["accepted"] = accepted
    out["reason"] = reason
    out["mem_size"] = mem_size
    out["y"] = y
    out["fwd_ret"] = feat["fwd_ret"].to_numpy()
    out["vol_pct"] = vol_pct
    info = {"clusters_alive": mem.size(), "created": mem.n_created, "removed": mem.n_removed,
            "merged": mem.n_merged, "merged_for_poor_utility": mem.n_util_merged, "aged": mem.n_aged}
    return out, info

# --------------------------------------------------------------------------------------
# Baselines
# --------------------------------------------------------------------------------------


def run_knn(feat: pd.DataFrame, cfg: Config, k: int = 50) -> pd.DataFrame:
    """kNN analog forecaster over all resolved past windows (full coverage)."""
    cols = feature_cols(feat)
    X = feat[cols].to_numpy(); y = feat["y"].to_numpy(); n = len(feat)
    valid = ~np.isnan(X).any(1) & ~np.isnan(feat["vol_pct"].to_numpy())
    pm = np.full(n, np.nan); tst = np.full(n, np.nan)
    past = np.flatnonzero(valid & ~np.isnan(y))
    for t in np.flatnonzero(valid):
        hist = past[past + cfg.h <= t]
        if len(hist) < k:
            continue
        d = ((X[hist] - X[t]) ** 2).sum(1)
        nn = hist[np.argpartition(d, k - 1)[:k]]
        v = y[nn]
        pm[t] = v.mean(); tst[t] = v.mean() / (v.std(ddof=1) / math.sqrt(k) + 1e-12)
    out = pd.DataFrame({"pred_mean": pm, "tstat": tst}, index=feat.index)
    out["pred_sign"] = np.where(pm > 0, 1.0, -1.0)
    out["predicted"] = ~np.isnan(pm)
    out["accepted"] = out["predicted"]
    out["y"] = y; out["fwd_ret"] = feat["fwd_ret"].to_numpy(); out["vol_pct"] = feat["vol_pct"].to_numpy()
    return out


def run_mean_reversion(feat: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Classic mean-reversion RULE (no learning): when price is stretched beyond the Bollinger band
    (|z20| >= mr_entry_z), forecast a move back toward the average: z <= -entry -> up, z >= +entry -> down.
    Abstains otherwise. Same eligible days as the memory model."""
    z = mean_reversion_signals(feat["close"], cfg)["z20"].to_numpy()
    cols = feature_cols(feat)
    valid = ~feat[cols].isna().any(axis=1).to_numpy() & ~np.isnan(feat["vol_pct"].to_numpy()) & ~np.isnan(z)
    out = pd.DataFrame({"pred_mean": np.nan, "tstat": np.abs(z)}, index=feat.index)
    out["pred_sign"] = np.where(z < 0, 1.0, -1.0)
    out["predicted"] = valid
    out["valid"] = valid
    out["accepted"] = valid & (np.abs(z) >= cfg.mr_entry_z)
    out["y"] = feat["y"].to_numpy(); out["fwd_ret"] = feat["fwd_ret"].to_numpy()
    out["vol_pct"] = feat["vol_pct"].to_numpy()
    return out


RL_ACTIONS = {1.0: "long", 0.0: "flat", -1.0: "short"}


def rl_states(feat: pd.DataFrame, model_run: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """The agent's view of each day (all known at the close):
    trend (60-day return up/down) × volatility (calm/normal/stormy terciles of the 3-year vol rank)
    × memory-model signal (up/down/none) × mean-reversion signal (up/down/none) = 54 states."""
    close = feat["close"]
    trend = np.where(np.log(close / close.shift(cfg.trend_trend_window)) > 0, "trend up", "trend down")
    vp = feat["vol_pct"]
    vol = np.select([vp < 1 / 3, vp < 2 / 3], ["calm", "normal"], "stormy")
    acc = model_run["accepted"].reindex(feat.index).fillna(False).to_numpy(bool)
    sgn = model_run["pred_sign"].reindex(feat.index).fillna(0).to_numpy()
    model = np.where(acc & (sgn > 0), "model up", np.where(acc & (sgn < 0), "model down", "model none"))
    z = mean_reversion_signals(close, cfg)["z20"].to_numpy()
    mr = np.where(z <= -cfg.mr_entry_z, "MR up", np.where(z >= cfg.mr_entry_z, "MR down", "MR none"))
    st = pd.DataFrame({"trend": trend, "vol": vol, "model": model, "mr": mr}, index=feat.index)
    st["state"] = st["trend"] + " · " + st["vol"] + " · " + st["model"] + " · " + st["mr"]
    return st


def rl_indicator_states(feat: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Indicator view of each day (all known at the close):
    MACD (above / below its signal line) × RSI(14) zone (oversold < 30 / neutral / overbought > 70)
    × momentum (20-day move in σ units: up > +1, down < −1, else flat) × volatility (calm/normal/stormy)
    = 54 states."""
    close = feat["close"]
    ind = technical_indicators(close, cfg)
    macd = np.where(ind["macd_hist"] > 0, "MACD bullish", "MACD bearish")
    rsi = np.select([ind["rsi"] < 30, ind["rsi"] > 70], ["RSI oversold", "RSI overbought"], "RSI neutral")
    r = np.log(close).diff()
    sig = np.sqrt(r.pow(2).ewm(alpha=1 - cfg.lam_fast, adjust=False).mean())
    mom = np.log(close / close.shift(20)) / (sig * math.sqrt(20))
    momc = np.select([mom > 1, mom < -1], ["momentum up", "momentum down"], "momentum flat")
    vp = feat["vol_pct"]
    vol = np.select([vp < 1 / 3, vp < 2 / 3], ["calm", "normal"], "stormy")
    st = pd.DataFrame({"macd": macd, "rsi": rsi, "mom": momc, "vol": vol}, index=feat.index)
    st["state"] = st["macd"] + " · " + st["rsi"] + " · " + st["mom"] + " · " + st["vol"]
    return st


def rl_mix_states(feat: pd.DataFrame, model_run: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Momentum indicators + the memory model's forecast (all known at the close):
    MACD (above / below its signal line) × RSI(14) zone × 20-day momentum (up / flat / down)
    × memory-model signal (up / down / none) = 54 states."""
    ind = rl_indicator_states(feat, cfg)
    acc = model_run["accepted"].reindex(feat.index).fillna(False).to_numpy(bool)
    sgn = model_run["pred_sign"].reindex(feat.index).fillna(0).to_numpy()
    model = np.where(acc & (sgn > 0), "model up", np.where(acc & (sgn < 0), "model down", "model none"))
    st = ind[["macd", "rsi", "mom"]].copy()
    st["model"] = model
    st["state"] = st["macd"] + " · " + st["rsi"] + " · " + st["mom"] + " · " + st["model"]
    return st


def run_rl_agent(feat: pd.DataFrame, model_run: pd.DataFrame | None, cfg: Config,
                 snapshot_date=None, states: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reinforcement-learning confirmation agent (contextual bandit, one-step RL).

    Each day it observes its state (see rl_states) and picks long / flat / short for the next h days.
    Reward of long = y - cost, short = -y - cost, flat = 0 (y = forward return in σ units). Because all
    three rewards follow from the same observed y, the agent learns from every day, not only from days it
    traded. Per state it keeps a decayed Bayesian estimate of the mean reward (prior: 0 with rl_prior_n
    pseudo-observations), and CONFIRMS a trade only when (mean − z·se) > cost; otherwise it stays flat.
    Outcomes are learned only once observable (s + h ≤ t): no look-ahead.
    Returns (decisions frame in the usual run format, learned policy snapshot)."""
    st = states if states is not None else rl_states(feat, model_run, cfg)
    cols = feature_cols(feat)
    valid = (~feat[cols].isna().any(axis=1) & feat["vol_pct"].notna()).to_numpy()
    y = feat["y"].to_numpy()
    codes, names = pd.factorize(st["state"])
    k = len(names)
    w = np.zeros(k); sy = np.zeros(k); syy = np.zeros(k)
    d, n0, z, c = cfg.rl_decay, cfg.rl_prior_n, cfg.rl_confidence_z, cfg.rl_cost
    n = len(feat)
    action = np.zeros(n); mean_out = np.full(n, np.nan); lcb = np.full(n, np.nan)
    pending = deque()
    snap = None
    snap_ts = pd.Timestamp(snapshot_date) if snapshot_date is not None else None

    def stats(j):
        m = sy[j] / (w[j] + n0)                                  # shrunk toward 0
        var = (syy[j] + n0 * 1.0) / (w[j] + n0) - m * m          # prior variance 1 (σ units)
        se = math.sqrt(max(var, 1e-6) / (w[j] + n0))
        return m, se

    for t in range(n):
        while pending and pending[0] + cfg.h <= t:
            s_ = pending.popleft()
            if not np.isnan(y[s_]):
                j = codes[s_]
                w[j] = d * w[j] + 1; sy[j] = d * sy[j] + y[s_]; syy[j] = d * syy[j] + y[s_] ** 2
        if snap_ts is not None and snap is None and feat.index[t] > snap_ts:
            snap = (w.copy(), sy.copy(), syy.copy())
        if not valid[t]:
            continue
        j = codes[t]
        m, se = stats(j)
        mean_out[t] = m
        if m - z * se > c:
            action[t] = 1.0; lcb[t] = m - z * se
        elif -m - z * se > c:
            action[t] = -1.0; lcb[t] = -m - z * se
        pending.append(t)
    if snap is not None:
        w, sy, syy = snap
    pol = []
    for j, nm in enumerate(names):
        m, se = stats(j)
        act = "long" if m - z * se > c else ("short" if -m - z * se > c else "flat")
        pol.append({"state": nm, "experience (days)": int(round(float(w[j]))), "avg next move (σ)": m,
                    "confidence range low": m - z * se, "confidence range high": m + z * se, "agent's action": act})
    policy = pd.DataFrame(pol).sort_values("experience (days)", ascending=False)
    out = pd.DataFrame({"pred_mean": mean_out, "tstat": lcb}, index=feat.index)
    out["pred_sign"] = np.where(action != 0, action, np.where(mean_out > 0, 1.0, -1.0))
    out["predicted"] = valid
    out["valid"] = valid
    out["accepted"] = valid & (action != 0)
    out["state"] = st["state"].to_numpy()
    out["y"] = y; out["fwd_ret"] = feat["fwd_ret"].to_numpy(); out["vol_pct"] = feat["vol_pct"].to_numpy()
    return out, policy


def run_trend_rule(feat: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Classic trend-following rule (no learning): long when the close is above its 200-day average,
    otherwise in cash."""
    close = feat["close"]
    ma = close.rolling(cfg.trend_ma).mean()
    cols = feature_cols(feat)
    valid = (~feat[cols].isna().any(axis=1) & feat["vol_pct"].notna() & ma.notna()).to_numpy()
    out = pd.DataFrame({"pred_mean": np.nan, "tstat": np.nan}, index=feat.index)
    out["pred_sign"] = 1.0
    out["predicted"] = valid
    out["valid"] = valid
    out["accepted"] = valid & (close > ma).to_numpy()
    out["y"] = feat["y"].to_numpy(); out["fwd_ret"] = feat["fwd_ret"].to_numpy()
    out["vol_pct"] = feat["vol_pct"].to_numpy()
    return out


def run_ar(feat: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Direct AR baseline: regress y_s on the latest vol-normalised segment, expanding window."""
    x = feat["f_seg0"].to_numpy(); y = feat["y"].to_numpy(); n = len(feat)
    pm = np.full(n, np.nan)
    sx = sy = sxx = sxy = cnt = 0.0
    for t in range(n):
        s = t - cfg.h
        if s >= 0 and not (np.isnan(x[s]) or np.isnan(y[s])):
            sx += x[s]; sy += y[s]; sxx += x[s] ** 2; sxy += x[s] * y[s]; cnt += 1
        if cnt > 250 and not np.isnan(x[t]):
            b = (sxy - sx * sy / cnt) / (sxx - sx * sx / cnt)
            a = (sy - b * sx) / cnt
            pm[t] = a + b * x[t]
    out = pd.DataFrame({"pred_mean": pm}, index=feat.index)
    out["pred_sign"] = np.where(pm > 0, 1.0, -1.0)
    out["predicted"] = ~np.isnan(pm)
    out["accepted"] = out["predicted"]
    out["y"] = y; out["fwd_ret"] = feat["fwd_ret"].to_numpy(); out["vol_pct"] = feat["vol_pct"].to_numpy()
    return out


def always_long(base: pd.DataFrame) -> pd.DataFrame:
    out = base[["y", "fwd_ret", "vol_pct", "predicted"]].copy()
    out["pred_sign"] = 1.0; out["pred_mean"] = np.nan
    out["accepted"] = out["predicted"]
    return out

# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------


def period(df: pd.DataFrame, name: str) -> pd.DataFrame:
    a, b = SPLITS[name]
    return df.loc[a:b]


def _eligible(df: pd.DataFrame) -> pd.DataFrame:
    """Bars where every model could predict and the outcome is known (common denominator)."""
    return df[df["predicted"] & df["y"].notna()]


def metrics(df: pd.DataFrame, h: int, cost_bp: float = 2.0) -> dict:
    e = _eligible(df)
    n_all = len(e)
    a = e[e["accepted"]]
    n = len(a)
    res = {"n_bars": n_all, "n_accepted": n, "coverage": n / n_all if n_all else np.nan}
    if n == 0:
        return res
    hit = (a["pred_sign"] * a["y"] > 0).to_numpy()
    up = (a["y"] > 0).to_numpy()
    hr, ur = hit.mean(), up.mean()
    res.update({
        "hit_rate": hr,
        "z_vs_50": (hr - 0.5) / math.sqrt(0.25 / n),
        "up_rate_accepted": ur,
        "z_vs_up_rate": (hr - ur) / math.sqrt(max(ur * (1 - ur), 1e-9) / n),
        "mean_signed_outcome": float((a["pred_sign"] * a["y"]).mean()),
    })
    if a["pred_mean"].notna().sum() > 2:
        pm = a["pred_mean"].to_numpy()
        res["IC"] = float(np.corrcoef(pm, a["y"])[0, 1]) if pm.std() > 0 else np.nan
        res["MAE"] = float(np.abs(pm - a["y"]).mean())
    if h == 1:  # daily strategy diagnostic, after costs
        pos = (e["pred_sign"] * e["accepted"]).to_numpy()
        ret = e["fwd_ret"].fillna(0).to_numpy()
        turn = np.abs(np.diff(pos, prepend=0))
        pnl = pos * ret - cost_bp * 1e-4 * turn
        res["sharpe"] = float(pnl.mean() / (pnl.std() + 1e-12) * math.sqrt(252))
        res["turnover"] = float(turn.mean())
        res["time_in_market"] = float(np.abs(pos).mean())
    return res


def stationary_bootstrap_idx(n: int, B: int, mean_block: float, rng) -> np.ndarray:
    p = 1.0 / mean_block
    idx = np.empty((B, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, B)
    new = rng.random((B, n)) < p
    rnd = rng.integers(0, n, (B, n))
    for i in range(1, n):
        idx[:, i] = np.where(new[:, i], rnd[:, i], (idx[:, i - 1] + 1) % n)
    return idx


def bootstrap_compare(sel: pd.DataFrame, others: dict[str, pd.DataFrame], B: int = 1000,
                      mean_block: float = 20, seed: int = 0) -> dict:
    """95% stationary-bootstrap CIs for the selective hit rate and its edge over references.
    All series are aligned on the selective model's eligible bars and resampled jointly."""
    e = _eligible(sel)
    idx_dates = e.index
    acc = e["accepted"].to_numpy().astype(float)
    hit = (e["pred_sign"] * e["y"] > 0).to_numpy().astype(float)
    up = (e["y"] > 0).to_numpy().astype(float)
    rng = np.random.default_rng(seed)
    I = stationary_bootstrap_idx(len(e), B, mean_block, rng)
    A, H, U = acc[I], hit[I], up[I]
    sel_hr = (A * H).sum(1) / np.maximum(A.sum(1), 1)
    out = {"hit_rate": _ci(sel_hr),
           "hit_minus_50": _ci(sel_hr - 0.5),
           "hit_minus_up_rate_in_accepted": _ci(sel_hr - (A * U).sum(1) / np.maximum(A.sum(1), 1))}
    for name, o in others.items():
        oo = o.reindex(idx_dates)
        oacc = (oo["accepted"].fillna(False).astype(bool)).to_numpy().astype(float)
        ohit = (oo["pred_sign"] * oo["y"] > 0).to_numpy().astype(float)
        OA, OH = oacc[I], ohit[I]
        o_hr = (OA * OH).sum(1) / np.maximum(OA.sum(1), 1)
        out[f"hit_minus_{name}"] = _ci(sel_hr - o_hr)
    return out


def _ci(x: np.ndarray) -> dict:
    return {"mean": float(np.mean(x)), "lo": float(np.percentile(x, 2.5)), "hi": float(np.percentile(x, 97.5))}


def random_abstention(full: pd.DataFrame, coverage: float, draws: int = 500, seed: int = 0) -> dict:
    """Hit rate of the full-coverage model on random subsets at matched coverage."""
    e = _eligible(full)
    hit = (e["pred_sign"] * e["y"] > 0).to_numpy()
    k = max(1, int(round(coverage * len(e))))
    rng = np.random.default_rng(seed)
    hrs = np.array([hit[rng.choice(len(e), k, replace=False)].mean() for _ in range(draws)])
    return {"mean": float(hrs.mean()), "lo": float(np.percentile(hrs, 2.5)),
            "hi": float(np.percentile(hrs, 97.5)), "hrs": hrs}


def risk_coverage(df: pd.DataFrame, score: pd.Series, grid=None) -> pd.DataFrame:
    """Rank eligible bars by score (higher = more confident); hit rate at each coverage level."""
    e = _eligible(df)
    s = score.reindex(e.index).fillna(-np.inf).to_numpy()
    hit = (e["pred_sign"] * e["y"] > 0).to_numpy()
    order = np.argsort(-s, kind="stable")
    cum = np.cumsum(hit[order]) / np.arange(1, len(order) + 1)
    grid = np.linspace(0.02, 1.0, 50) if grid is None else grid
    k = np.maximum(1, (grid * len(order)).astype(int)) - 1
    return pd.DataFrame({"coverage": grid, "hit_rate": cum[k], "risk": 1 - cum[k]})


def aurc(rc: pd.DataFrame) -> float:
    return float(rc["risk"].mean())


def by_regime(df: pd.DataFrame) -> pd.DataFrame:
    e = _eligible(df)
    reg = pd.cut(e["vol_pct"], [0, 1 / 3, 2 / 3, 1.0001], labels=["low vol", "mid vol", "high vol"])
    rows = []
    for name, g in e.groupby(reg, observed=False):
        a = g[g["accepted"]]
        rows.append({"regime": name, "bars": len(g), "coverage": len(a) / max(len(g), 1),
                     "accepted": len(a),
                     "hit_rate": float((a["pred_sign"] * a["y"] > 0).mean()) if len(a) else np.nan})
    return pd.DataFrame(rows)


def by_event(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, (a, b) in EVENTS.items():
        g = _eligible(df.loc[a:b]); acc = g[g["accepted"]]
        rows.append({"event": name, "bars": len(g), "coverage": len(acc) / max(len(g), 1),
                     "accepted": len(acc),
                     "hit_rate": float((acc["pred_sign"] * acc["y"] > 0).mean()) if len(acc) else np.nan})
    return pd.DataFrame(rows)


def defer_reasons(df: pd.DataFrame) -> dict:
    e = _eligible(df)
    return {k: float(v) for k, v in e["reason"].value_counts(normalize=True).items()}

# --------------------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------------------


def tune_on_period(close: pd.Series, base: Config, split: str = "tune",
                   cov_target=(0.10, 0.20)) -> tuple[Config, pd.DataFrame]:
    """Small grid over the gate thresholds, scored ONLY on the tuning period.
    Picks the best hit rate among settings whose coverage lies in the pre-registered band."""
    rows = []
    feat = build_features(close, base)
    for r_gate in (0.35, 0.45, 0.55):
        for t_min in (1.0, 1.5, 2.0):
            cfg = replace(base, r_gate=r_gate, t_min=t_min)
            out, _ = run_selective(feat, cfg)
            m = metrics(period(out, split), cfg.h)
            rows.append({"r_gate": r_gate, "t_min": t_min, **{k: m.get(k) for k in
                         ("coverage", "hit_rate", "z_vs_50", "mean_signed_outcome")}})
    grid = pd.DataFrame(rows)
    ok = grid[(grid["coverage"] >= cov_target[0]) & (grid["coverage"] <= cov_target[1])]
    pick = (ok if len(ok) else grid.assign(gap=(grid["coverage"] - np.mean(cov_target)).abs())
            .nsmallest(3, "gap")).sort_values("hit_rate", ascending=False).iloc[0]
    return replace(base, r_gate=float(pick["r_gate"]), t_min=float(pick["t_min"])), grid


def experiment_ndx(csv: str, h: int, final_test: bool, outdir: str, tune: bool = True,
                   eval_period: bool = False) -> dict:
    close = load_close_csv(csv)
    base = Config(h=h)
    grid = None
    if tune:
        base, grid = tune_on_period(close, base)
    periods = ["tune", "validation"] + (["test"] if final_test else []) + (["eval"] if eval_period else [])

    runs, infos = {}, {}
    for name, over in ABLATIONS.items():
        cfg = replace(base, **over)
        feat = build_features(close, cfg)
        runs[name], infos[name] = run_selective(feat, cfg)
    feat = build_features(close, base)
    runs["kNN analog"] = run_knn(feat, base)
    runs["AR direct"] = run_ar(feat, base)
    runs["mean reversion rule"] = run_mean_reversion(feat, base)
    runs["trend rule"] = run_trend_rule(feat, base)
    snap_end = SPLITS["eval" if eval_period else ("test" if final_test else "validation")][1]
    runs["RL agent"], rl_policy = run_rl_agent(feat, runs["full"], base, snapshot_date=snap_end)
    runs["RL agent (MACD/RSI/momentum)"], rli_policy = run_rl_agent(feat, None, base, snapshot_date=snap_end,
                                            states=rl_indicator_states(feat, base))
    runs["RL agent (momentum + memory model)"], rlm_policy = run_rl_agent(feat, runs["full"], base, snapshot_date=snap_end,
                                           states=rl_mix_states(feat, runs["full"], base))
    runs["always long"] = always_long(runs["no_gating"])

    tables = {}
    for p in periods:
        rows = []
        for name, df in runs.items():
            rows.append({"model": name, **metrics(period(df, p), h)})
        full_p = period(runs["full"], p)
        cov = metrics(full_p, h).get("coverage", 0) or 0
        ra = random_abstention(period(runs["no_gating"], p), cov)
        rows.append({"model": "random abstention (matched cov.)", "coverage": cov,
                     "hit_rate": ra["mean"]})
        tables[p] = pd.DataFrame(rows)

    report_period = "eval" if eval_period else ("test" if final_test else "validation")
    sel = period(runs["full"], report_period)
    boot = bootstrap_compare(sel, {"no_gating": period(runs["no_gating"], report_period),
                                   "kNN": period(runs["kNN analog"], report_period)})
    ra = random_abstention(period(runs["no_gating"], report_period),
                           metrics(sel, h).get("coverage", 0) or 0)
    sel_hr = metrics(sel, h).get("hit_rate", np.nan)
    boot["random_abstention_p_value"] = float((ra["hrs"] >= sel_hr).mean())

    ng = period(runs["no_gating"], report_period)
    knn = period(runs["kNN analog"], report_period)
    rc = {"memory, ranked by |t|": risk_coverage(ng, ng["tstat"].abs()),
          "kNN, ranked by |t|": risk_coverage(knn, knn["tstat"].abs()),
          "always long": risk_coverage(always_long(ng), pd.Series(0.0, index=ng.index))}
    res = {
        "h": h, "config": asdict(base), "tuning_grid": grid, "tables": tables,
        "report_period": report_period, "bootstrap": boot, "risk_coverage": rc,
        "aurc": {k: aurc(v) for k, v in rc.items()},
        "regimes": by_regime(sel), "events": by_event(runs["full"].loc[: "2017-12-31"] if not final_test
                                                       else runs["full"]),
        "defer_reasons": defer_reasons(sel), "memory_info": infos,
        "memory_trace": pd.DataFrame({"full": runs["full"]["mem_size"],
                                      "no_retraction": runs["no_retraction"]["mem_size"]}),
        "full_run": runs["full"], "close": close, "mr_run": runs["mean reversion rule"],
        "rl_run": runs["RL agent"], "rl_policy": rl_policy, "trend_run": runs["trend rule"],
        "ng_run": runs["no_gating"], "knn_run": runs["kNN analog"], "ar_run": runs["AR direct"],
        "rli_run": runs["RL agent (MACD/RSI/momentum)"], "rli_policy": rli_policy,
        "rlm_run": runs["RL agent (momentum + memory model)"], "rlm_policy": rlm_policy,
    }
    os.makedirs(outdir, exist_ok=True)
    for p, tdf in tables.items():
        tdf.to_csv(os.path.join(outdir, f"ndx_h{h}_{p}.csv"), index=False)
    runs["full"].to_csv(os.path.join(outdir, f"ndx_h{h}_full_model_decisions.csv"))
    return res


# Micro futures contracts, so a $10,000 account can hold whole contracts.
# mult = $ per index point / per $1 of gold; tick = minimum price step; margin = approx. initial margin per contract.
FUTURES_SPECS = {
    "NDX": {"contract": "Micro E-mini Nasdaq-100 (MNQ, $2 × index)", "mult": 2.0, "tick": 0.25},
    "Gold Futures": {"contract": "Micro Gold (MGC, 10 oz)", "mult": 10.0, "tick": 0.10},
    "AXON": {"contract": "AXON shares (stock, 1 share per unit)", "mult": 1.0, "tick": 0.01},
}
FUTURES_DEFAULT = {"contract": "generic contract (1 unit)", "mult": 1.0, "tick": 0.01}
MARGIN_RATE = 0.06           # initial margin ≈ 6% of contract value (exchange margins scale with price)
MAX_SINGLE_LEVERAGE = 5.0    # one contract is allowed only if its value ≤ 5 × equity, else stay flat
                             # (one MNQ at NDX 25,000 = $50k: a $10k account needs ~5x to hold it at all)
START_CAPITAL = 10_000.0
COMMISSION_PER_SIDE = 1.25   # $ per contract per side (broker + exchange fees)
SLIPPAGE_TICKS = 1           # ticks lost per contract per side


def signal_positions(run: pd.DataFrame, h: int, long_only: bool = False) -> np.ndarray:
    """Direction to hold from each close to the next: the latest accepted forecast made within the
    last h bars (most recent wins), else flat. For h=1 this is simply today's accepted forecast."""
    acc = run["accepted"].to_numpy()
    sign = np.nan_to_num(run["pred_sign"].to_numpy())
    pos = np.zeros(len(run))
    last_t, last_d = -10 ** 9, 0.0
    for t in range(len(run)):
        if acc[t]:
            last_t, last_d = t, sign[t]
        d = last_d if t - last_t < h else 0.0
        pos[t] = max(d, 0.0) if long_only else d
    return pos


def futures_backtest(close: pd.Series, direction: np.ndarray, spec: dict, start: float = START_CAPITAL,
                     leverage: float = 1.0, rebalance_monthly: bool = False) -> dict:
    """Daily mark-to-market futures account.

    * At each close: if the wanted direction changes, close the old position and open a new one with
      n = floor(equity * leverage / (price * mult)) contracts. If that is 0, one contract is still allowed
      when its value is ≤ MAX_SINGLE_LEVERAGE × equity and equity covers the margin; otherwise stay flat.
    * P&L from close t to t+1 = n * direction * mult * (P[t+1] - P[t]).
    * Costs: (commission + slippage ticks * tick * mult) per contract per side.
    * rebalance_monthly (buy-and-hold): resize the contract count on the first trading day of each month.
    * Positions need equity ≥ margin (MARGIN_RATE × contract value).
    """
    px = close.to_numpy(float)
    n_days = len(px)
    mult, tick = spec["mult"], spec["tick"]
    per_side = COMMISSION_PER_SIDE + SLIPPAGE_TICKS * tick * mult
    eq = np.empty(n_days); eq[0] = start
    held = np.zeros(n_days)          # signed contracts held from close t to t+1
    cur_n, cur_d, cur_size = 0, 0.0, 0.0
    costs = 0.0
    trades, entry_eq = [], None
    months = close.index.to_period("M")
    equity = start
    max_lev = 0.0
    for t in range(n_days):
        notional = px[t] * mult
        margin = MARGIN_RATE * notional
        raw = direction[t] if equity > margin else 0.0
        want, size = float(np.sign(raw)), abs(float(raw))     # direction, and fraction of a full position
        target_n = 0
        if want != 0:
            full_n = int(equity * leverage // notional)
            target_n = int(round(size * full_n))                 # Grid: scale to whole contracts
            if target_n < 1 and size >= 0.5 and notional <= MAX_SINGLE_LEVERAGE * equity:
                target_n = 1
            if target_n == 0 and want != cur_d:      # can't afford to OPEN; an open position is kept
                want = 0.0
        resize = rebalance_monthly and t > 0 and months[t] != months[t - 1] and want == cur_d and want != 0
        regrid = want != 0 and want == cur_d and size != cur_size and target_n != cur_n   # grid level changed
        if want != cur_d or resize or regrid:
            new_n = target_n
            if want != cur_d:
                traded = cur_n + new_n                 # close old + open new
                if cur_n > 0 and entry_eq is not None:
                    trades.append(equity - entry_eq)
                entry_eq = equity if new_n > 0 else None
            else:
                traded = abs(new_n - cur_n)
            c = traded * per_side
            equity -= c; costs += c
            cur_n, cur_d = new_n, want if new_n > 0 else 0.0
        cur_size = size
        held[t] = cur_n * cur_d
        if cur_n and equity > 0:
            max_lev = max(max_lev, cur_n * notional / equity)
        if t + 1 < n_days:
            equity += held[t] * mult * (px[t + 1] - px[t])
            eq[t + 1] = equity
    if cur_n > 0 and entry_eq is not None:
        trades.append(equity - entry_eq)
    eq_s = pd.Series(eq, index=close.index)
    rets = eq_s.pct_change().dropna()
    dd = eq_s / eq_s.cummax() - 1
    years = max(n_days / 252, 1e-9)
    final = float(eq_s.iloc[-1])
    trades = np.array(trades)
    return {"equity": eq_s, "drawdown": dd, "held": pd.Series(held, index=close.index),
            "final": final, "total_return": final / start - 1,
            "cagr": (final / start) ** (1 / years) - 1 if final > 0 else -1.0,
            "max_dd": float(dd.min()), "sharpe": float(rets.mean() / (rets.std() + 1e-12) * math.sqrt(252)),
            "trades": int(len(trades)), "win_rate": float((trades > 0).mean()) if len(trades) else np.nan,
            "costs": costs, "exposure": float((held != 0).mean()),
            "max_contracts": int(np.abs(held).max()) if n_days else 0, "max_leverage": max_lev}


MACRO_DIR = "macro"
_MACRO: dict | None = None


def load_macro(folder: str = MACRO_DIR) -> dict:
    """US CPI (monthly, BLS), 3-month T-bill yield (daily %, ^IRX) and a US Treasury bond fund total-return
    index (IEF adjusted close: 7-10y Treasuries, coupons reinvested). Missing files -> that piece is skipped."""
    global _MACRO
    if _MACRO is not None:
        return _MACRO
    m = {}
    def rd(name, col):
        f = os.path.join(folder, name)
        if not os.path.exists(f):
            return None
        d = pd.read_csv(f, parse_dates=["date"]).set_index("date")[col].astype(float).dropna()
        return d[~d.index.duplicated()].sort_index()
    m["cpi"] = rd("us_cpi_monthly.csv", "cpi")
    m["tbill"] = rd("us_tbill_3m_yield.csv", "tbill_3m_yield_pct")
    m["bond"] = rd("us_bond_ief_total_return.csv", "ief_adj_close")
    _MACRO = m
    return m


def cpi_deflator(dates: pd.DatetimeIndex) -> pd.Series | None:
    """Price level relative to the first date (1.0 at start). Monthly CPI is placed mid-month and
    interpolated daily; beyond the last print it is held flat."""
    cpi = load_macro()["cpi"]
    if cpi is None:
        return None
    mid = cpi.copy(); mid.index = mid.index + pd.Timedelta(days=14)
    full = mid.reindex(mid.index.union(dates)).interpolate(method="time").ffill().bfill()
    lvl = full.reindex(dates)
    return lvl / lvl.iloc[0]


def tbill_equity(dates: pd.DatetimeIndex, start: float = START_CAPITAL) -> pd.Series | None:
    """Cash earning the 3-month T-bill yield (time value of money): grows by yield × days/365 each day,
    using the previous day's yield."""
    tb = load_macro()["tbill"]
    if tb is None:
        return None
    y = tb.reindex(tb.index.union(dates)).ffill().reindex(dates).shift(1).fillna(tb.asof(dates[0]) if len(tb) else 0)
    days = dates.to_series().diff().dt.days.fillna(0).to_numpy()
    growth = np.cumprod(1 + np.maximum(y.to_numpy(), 0) / 100 * days / 365)
    return pd.Series(start * growth, index=dates)


def bond_equity(dates: pd.DatetimeIndex, start: float = START_CAPITAL) -> pd.Series | None:
    """$start bought into US Treasury bonds (IEF total return) on the first date."""
    b = load_macro()["bond"]
    if b is None or b.index[0] > dates[0]:
        return None
    px = b.reindex(b.index.union(dates)).ffill().reindex(dates)
    return start * px / px.iloc[0]


def _benchmark_stats(eq: pd.Series, start: float) -> dict:
    rets = eq.pct_change().dropna()
    dd = eq / eq.cummax() - 1
    final = float(eq.iloc[-1]); years = max(len(eq) / 252, 1e-9)
    return {"equity": eq, "drawdown": dd, "held": pd.Series(1.0, index=eq.index), "final": final,
            "total_return": final / start - 1, "cagr": (final / start) ** (1 / years) - 1,
            "max_dd": float(dd.min()), "sharpe": float(rets.mean() / (rets.std() + 1e-12) * math.sqrt(252)),
            "trades": 1, "win_rate": np.nan, "costs": 0.0, "exposure": 1.0, "max_contracts": 0,
            "max_leverage": 1.0}


def add_real_terms(fs: dict):
    """Inflation and time value of money for every strategy: real equity (start-date dollars),
    real return, and value relative to simply holding T-bills."""
    dates = next(iter(fs["strategies"].values()))["equity"].index
    defl = cpi_deflator(dates)
    tb = fs["strategies"].get("T-bills, cash (risk-free)")
    fs["inflation"] = None if defl is None else float(defl.iloc[-1] - 1)
    fs["tbill_growth"] = None if tb is None else tb["final"] / START_CAPITAL - 1
    for v in fs["strategies"].values():
        if defl is not None:
            v["real_equity"] = v["equity"] / defl
            v["real_final"] = float(v["real_equity"].iloc[-1])
            v["real_return"] = v["real_final"] / START_CAPITAL - 1
        if tb is not None:
            v["pv_tbill"] = v["final"] / (tb["final"] / START_CAPITAL)   # discounted at the T-bill rate
            v["vs_tbills"] = v["final"] / tb["final"] - 1


def futures_suite(r: dict, h: int, asset: str) -> dict:
    """$10,000 futures backtests for one asset/horizon over its reporting period."""
    spec = FUTURES_SPECS.get(asset, FUTURES_DEFAULT)
    run = period(r["full_run"], r["report_period"])
    run = run[run["valid"]] if "valid" in run else run
    close = r["close"].reindex(run.index)
    keep = close.notna().to_numpy()
    run, close = run[keep], close[keep]
    out = {"spec": spec, "asset": asset, "h": h, "start": run.index[0], "end": run.index[-1], "strategies": {}}
    out["strategies"]["model long/short"] = futures_backtest(close, signal_positions(run, h), spec)
    out["strategies"]["model long only"] = futures_backtest(close, signal_positions(run, h, long_only=True), spec)
    if "mr_run" in r:
        mrr = r["mr_run"].reindex(run.index)
        mrr["accepted"] = mrr["accepted"].fillna(False).astype(bool)
        out["strategies"]["mean-reversion rule"] = futures_backtest(close, signal_positions(mrr, h), spec)
    for key, name, hh in (("trend_run", "trend rule (200-day avg)", 1), ("rl_run", "RL agent", h),
                          ("rli_run", "RL agent (MACD/RSI/momentum)", h), ("rlm_run", "RL agent (momentum + memory model)", h),
                          ("rld_run", "RL mix, momentum-confirmed shorts", h),
                          ("rule_run", "your rule (grid / buy / sell)", 1), ("rr_run", "RL on your rule", 1),
                          ("v_cash_run", "your rule, downtrend → cash", 1), ("v_grid_run", "your rule, downtrend → grid", 1)):
        if key in r:
            rr = r[key].reindex(run.index)
            rr["accepted"] = rr["accepted"].fillna(False).astype(bool)
            out["strategies"][name] = futures_backtest(close, signal_positions(rr, hh), spec)
    out["strategies"]["buy and hold"] = futures_backtest(close, np.ones(len(run)), spec, rebalance_monthly=True)
    bond = bond_equity(close.index)
    if bond is not None:
        out["strategies"]["US bonds, buy and hold (IEF)"] = _benchmark_stats(bond, START_CAPITAL)
    tb = tbill_equity(close.index)
    if tb is not None:
        out["strategies"]["T-bills, cash (risk-free)"] = _benchmark_stats(tb, START_CAPITAL)
        out["strategies"]["T-bills, cash (risk-free)"]["sharpe"] = np.nan   # risk-free: Sharpe is not meaningful
    add_real_terms(out)
    return out


def asset_name(path: str) -> str:
    base = os.path.splitext(os.path.basename(path))[0]
    if "STOCK_" in base.upper():                         # e.g. "Download Data - STOCK_US_XNAS_AXON" -> "AXON"
        return base.split("_")[-1].strip().upper()
    return base.replace(" Historical Data", "").strip()


def experiment_asset(path: str, configs: dict[int, dict], outdir: str, eval_period: bool = False) -> dict:
    """Extra test asset (e.g. gold): the NDX-tuned model applied with NO retuning (generalisation
    check, research scope 4.1). Runs only if the file has enough history."""
    close = load_close_csv(path)
    name = asset_name(path)
    res = {"name": name, "path": os.path.basename(path), "close": close, "n": len(close),
           "start": close.index[0], "end": close.index[-1], "status": "ok", "runs": {}}
    if len(close) < MIN_HISTORY:
        res["status"] = "insufficient"
        return res
    for h, cfgd in configs.items():
        base = Config(**cfgd)
        feat = build_features(close, base)
        full, info = run_selective(feat, base)
        ng, _ = run_selective(feat, replace(base, gating=False))
        mrr = run_mean_reversion(feat, base)
        trr = run_trend_rule(feat, base)
        P0 = "eval" if eval_period else "all"
        rlr, rl_policy = run_rl_agent(feat, full, base, snapshot_date=SPLITS[P0][1])
        knr, arr = run_knn(feat, base), run_ar(feat, base)
        rli, rli_policy = run_rl_agent(feat, None, base, snapshot_date=SPLITS[P0][1],
                                       states=rl_indicator_states(feat, base))
        rlm, rlm_policy = run_rl_agent(feat, full, base, snapshot_date=SPLITS[P0][1],
                                       states=rl_mix_states(feat, full, base))
        P = "eval" if eval_period else "all"
        fp, ngp, mrp = period(full, P), period(ng, P), period(mrr, P)
        tables = {P: pd.DataFrame([{"model": "full", **metrics(fp, h)},
                                   {"model": "no_gating", **metrics(ngp, h)},
                                   {"model": "mean reversion rule", **metrics(mrp, h)},
                                   {"model": "trend rule", **metrics(period(trr, P), h)},
                                   {"model": "RL agent", **metrics(period(rlr, P), h)},
                                   {"model": "RL agent (MACD/RSI/momentum)", **metrics(period(rli, P), h)},
                                   {"model": "RL agent (momentum + memory model)", **metrics(period(rlm, P), h)},
                                   {"model": "kNN analog", **metrics(period(knr, P), h)},
                                   {"model": "AR direct", **metrics(period(arr, P), h)},
                                   {"model": "always long", **metrics(always_long(ngp), h)}])}
        boot = bootstrap_compare(fp, {"no_gating": ngp})
        res["runs"][h] = {"h": h, "config": cfgd, "tables": tables, "report_period": P,
                          "bootstrap": boot, "full_run": full, "close": close, "memory_info": {"full": info},
                          "regimes": by_regime(fp), "asset": name, "mr_run": mrr,
                          "rl_run": rlr, "rl_policy": rl_policy, "trend_run": trr,
                          "ng_run": ng, "knn_run": knr, "ar_run": arr, "rli_run": rli, "rli_policy": rli_policy,
                          "rlm_run": rlm, "rlm_policy": rlm_policy}
        os.makedirs(outdir, exist_ok=True)
        tables[P].to_csv(os.path.join(outdir, f"{name.lower().replace(' ', '_')}_h{h}"
                                           + ("_eval" if eval_period else "") + ".csv"), index=False)
    return res


def experiment_synthetic(seeds, outdir: str, n: int = 8000) -> dict:
    """Each seed is an unseen series. Metrics on the second half (after burn-in, spans the drift)."""
    rows, traces = [], {}
    for seed in seeds:
        close, truth = make_synthetic(n=n, seed=seed)
        base = Config(h=1)
        runs = {}
        for name, over in ABLATIONS.items():
            cfg = replace(base, **over)
            runs[name], _ = run_selective(build_features(close, cfg), cfg)
        runs["kNN analog"] = run_knn(build_features(close, base), base)
        half = close.index[n // 2]
        planted = set(close.index[truth["pattern_end"].to_numpy()])
        for name, df in runs.items():
            ev = df.loc[half:]
            m = metrics(ev, 1)
            acc = _eligible(ev); acc = acc[acc["accepted"]]
            m["share_on_planted"] = float(acc.index.isin(planted).mean()) if len(acc) else np.nan
            rows.append({"seed": seed, "model": name, **m})
        traces[seed] = pd.DataFrame({"full": runs["full"]["mem_size"],
                                     "no_retraction": runs["no_retraction"]["mem_size"]})
    df = pd.DataFrame(rows)
    keep = ["coverage", "hit_rate", "mean_signed_outcome", "share_on_planted"]
    summary = df.groupby("model", sort=False)[keep].agg(["mean", "std"])
    os.makedirs(outdir, exist_ok=True)
    df.to_csv(os.path.join(outdir, "synthetic_results_per_seed.csv"), index=False)
    summary.to_csv(os.path.join(outdir, "synthetic_summary.csv"))
    return {"per_seed": df, "summary": summary, "traces": traces, "n": n, "seeds": list(seeds)}

# --------------------------------------------------------------------------------------
# Self-test (leakage / look-ahead + sanity)
# --------------------------------------------------------------------------------------


def selftest() -> bool:
    ok = True
    close, _ = make_synthetic(n=2500, seed=7)
    cfg = Config(h=1)

    # 1. look-ahead: scrambling the future must not change any decision up to the cut
    cut = 1800
    feat_a = build_features(close, cfg)
    out_a, _ = run_selective(feat_a, cfg)
    rng = np.random.default_rng(0)
    c2 = close.copy()
    tail = np.log(close.iloc[cut:]).diff().fillna(0).to_numpy()
    c2.iloc[cut:] = close.iloc[cut - 1] * np.exp(np.cumsum(rng.permutation(tail) * 3))
    out_b, _ = run_selective(build_features(c2, cfg), cfg)
    stop = close.index[cut - 1 - cfg.h]  # y at bar t uses close t+h, so decisions to cut-1-h only
    cols = ["accepted", "pred_sign", "dist", "tstat"]
    same = out_a.loc[:stop, cols].fillna(-999).equals(out_b.loc[:stop, cols].fillna(-999))
    print(f"[{'PASS' if same else 'FAIL'}] look-ahead: decisions before the cut are unchanged by future data")
    ok &= same
    rl_a, _ = run_rl_agent(feat_a, out_a, cfg)
    ri_a, _ = run_rl_agent(feat_a, None, cfg, states=rl_indicator_states(feat_a, cfg))
    fb = build_features(c2, cfg)
    ri_b, _ = run_rl_agent(fb, None, cfg, states=rl_indicator_states(fb, cfg))
    same_ri = ri_a.loc[:stop, ["accepted", "pred_sign"]].equals(ri_b.loc[:stop, ["accepted", "pred_sign"]])
    print(f"[{'PASS' if same_ri else 'FAIL'}] look-ahead: MACD/RSI/momentum RL agent decisions before the cut are unchanged")
    ok &= same_ri
    rm_a, _ = run_rl_agent(feat_a, out_a, cfg, states=rl_mix_states(feat_a, out_a, cfg))
    rm_b, _ = run_rl_agent(fb, out_b, cfg, states=rl_mix_states(fb, out_b, cfg))
    same_rm = rm_a.loc[:stop, ["accepted", "pred_sign"]].equals(rm_b.loc[:stop, ["accepted", "pred_sign"]])
    print(f"[{'PASS' if same_rm else 'FAIL'}] look-ahead: momentum + memory model RL agent decisions before the cut are unchanged")
    ok &= same_rm
    rl_b, _ = run_rl_agent(build_features(c2, cfg), out_b, cfg)
    same_rl = rl_a.loc[:stop, ["accepted", "pred_sign"]].equals(rl_b.loc[:stop, ["accepted", "pred_sign"]])
    print(f"[{'PASS' if same_rl else 'FAIL'}] look-ahead: RL agent decisions before the cut are unchanged")
    ok &= same_rl

    feat_b = build_features(c2, cfg)
    fcols = feature_cols(feat_a)
    same_f = feat_a.loc[:close.index[cut - 1], fcols].fillna(-999).equals(
        feat_b.loc[:close.index[cut - 1], fcols].fillna(-999))
    print(f"[{'PASS' if same_f else 'FAIL'}] features are causal")
    ok &= same_f

    # 2. gating should not be worse than accept-all on planted data
    m_full = metrics(out_a.iloc[1250:], 1)
    out_ng, _ = run_selective(feat_a, replace(cfg, gating=False))
    m_ng = metrics(out_ng.iloc[1250:], 1)
    good = m_full.get("hit_rate", 0) >= m_ng.get("hit_rate", 0)
    print(f"[{'PASS' if good else 'FAIL'}] gated hit rate {m_full.get('hit_rate', 0):.3f} "
          f">= accept-all {m_ng.get('hit_rate', 0):.3f} (coverage {m_full.get('coverage', 0):.1%})")
    ok &= good

    # 3. memory statistics: EW mean/var on a single cluster match numpy for decay=1
    mem = PatternMemory(2, replace(cfg, outcome_decay=1.0))
    ys = rng.normal(0.3, 1.0, 200)
    for i, v in enumerate(ys):
        mem.learn(np.zeros(2), v, i)
    m, neff, _ = mem.stats(0)
    good = abs(m - ys.mean()) < 1e-9 and abs(neff - 200) < 1e-9 and abs(mem.S[0] / 200 - ys.var()) < 1e-9
    print(f"[{'PASS' if good else 'FAIL'}] cluster outcome statistics are exact")
    ok &= good

    # 4. indicators: RSI on a steady rise is 100, Stochastic %K at a new high is 100, MACD > 0 in uptrend
    up = pd.Series(np.linspace(100, 200, 100))
    ind = technical_indicators(up, cfg)
    good = abs(ind["rsi"].iloc[-1] - 100) < 1e-9 and abs(ind["stoch_k"].iloc[-1] - 100) < 1e-9         and ind["macd"].iloc[-1] > 0
    wave = pd.Series(100 + 10 * np.sin(np.arange(300) / 8))
    iw = technical_indicators(wave, cfg).dropna()
    good &= bool(iw["rsi"].between(-1e-9, 100 + 1e-9).all() and iw["stoch_k"].between(-1e-9, 100 + 1e-9).all())
    print(f"[{'PASS' if good else 'FAIL'}] MACD / RSI / Stochastic values are sane")
    ok &= good

    # 5. mean reversion: a price far above its average has z > 0 and RSI(2) high; the rule then says "down"
    spike = pd.Series(np.r_[np.full(60, 100.0) + np.sin(np.arange(60)), 120.0])
    mr = mean_reversion_signals(spike, cfg).iloc[-1]
    good = mr["z20"] > 2 and mr["rsi2"] > 90 and mr["dist50"] > 0
    print(f"[{'PASS' if good else 'FAIL'}] mean-reversion signals point the right way")
    ok &= bool(good)

    # 6. regimes: grid buys below its centre; the regime agent never looks ahead
    dfr, _ = run_regime_agents(close, cfg)
    ok_grid = bool(((dfr["close"] < dfr["close"].rolling(GRID_CENTER).mean()) <= (dfr["grid_pos"] >= 0))
                   [dfr["valid"]].all())
    dfr2, _ = run_regime_agents(c2, cfg)
    same_rg = dfr.loc[:stop, ["rl_action", "rr_action", "regime"]].equals(dfr2.loc[:stop, ["rl_action", "rr_action", "regime"]])
    print(f"[{'PASS' if ok_grid and same_rg else 'FAIL'}] regimes: grid buys dips, regime RL agent has no look-ahead")
    ok &= bool(ok_grid and same_rg)

    # 7. bootstrap index generator stays in range
    I = stationary_bootstrap_idx(100, 50, 10, rng)
    good = I.min() >= 0 and I.max() < 100
    print(f"[{'PASS' if good else 'FAIL'}] stationary bootstrap indices")
    ok &= good
    print("ALL PASS" if ok else "SOME TESTS FAILED")
    return bool(ok)

# --------------------------------------------------------------------------------------
# HTML report (inline SVG)
# --------------------------------------------------------------------------------------

CSS = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f6f6f4;--text-primary:#191919;
--text-secondary:#666666;--grid:#e6e6e6;--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--series-5:#6a4ce2;--series-6:#c98a00;--series-7:#008a17;--series-8:#ec4647;--series-9:#d6338a;--series-10:#8c5a3c;--series-11:#1f9fb5;--series-12:#6b8e00;--series-13:#c2410c;
--neutral:#9c9c9c;font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;background:var(--surface-1);
color:var(--text-primary);max-width:1100px;margin:0 auto;padding:24px}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--surface-1:#191919;--surface-2:#222;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333;
--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--neutral:#777;--series-5:#9887ef;--series-6:#d28e05;--series-7:#0aac23;--series-8:#eb6263;--series-9:#e86aa8;--series-10:#c4977a;--series-11:#4cc3d9;--series-12:#a3c94a;--series-13:#f97316}
:root:where(:not([data-theme="light"])) body{background:#191919}}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 8px}h3{font-size:14px;margin:16px 0 6px}
p.sub{color:var(--text-secondary);margin:0 0 16px}
table{border-collapse:collapse;font-size:12.5px;margin:6px 0 12px;font-variant-numeric:tabular-nums}
th,td{padding:4px 9px;border-bottom:1px solid var(--grid);text-align:right}
th:first-child,td:first-child{text-align:left}th{color:var(--text-secondary);font-weight:600}
tr.hl td{font-weight:600}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}
@media (max-width:820px){.grid2{grid-template-columns:1fr}}
.card{background:var(--surface-2);border-radius:10px;padding:14px 16px}
.note{color:var(--text-secondary);font-size:12.5px}
svg text{fill:var(--text-secondary);font-size:11px}svg .ttl{fill:var(--text-primary);font-size:12.5px;font-weight:600}
svg .gl{stroke:var(--grid);stroke-width:1}svg .hov{fill:transparent}svg .hov:hover{fill:var(--grid);opacity:.35}
.legend{display:flex;gap:14px;font-size:12px;color:var(--text-secondary);margin:2px 0 0}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
"""
STRAT_COLORS = {"model long/short": "var(--series-1)", "model long only": "var(--series-2)",
                "mean-reversion rule": "var(--series-3)", "buy and hold": "var(--neutral)",
                "US bonds, buy and hold (IEF)": "var(--series-5)", "T-bills, cash (risk-free)": "var(--series-6)",
                "RL agent": "var(--series-7)", "trend rule (200-day avg)": "var(--series-8)",
                "RL agent (MACD/RSI/momentum)": "var(--series-9)", "memory model": "var(--series-1)",
                "RL agent (momentum + memory model)": "var(--series-12)", "RL mix, momentum-confirmed shorts": "var(--series-13)",
                "model, every day": "var(--series-2)", "kNN analog": "var(--series-10)",
                "AR regression": "var(--series-11)", "RL on your rule": "var(--series-7)",
                "RL agent (regimes)": "var(--series-11)", "your rule (grid / buy / sell)": "var(--series-2)",
                "grid only": "var(--series-10)", "your rule, downtrend → cash": "var(--series-3)", "your rule, downtrend → grid": "var(--series-9)", "mean-reversion rule (direction only)": "var(--series-3)"}


def _color(name: str, i: int) -> str:
    return STRAT_COLORS.get(name, SERIES[i % len(SERIES)])


SERIES = ["var(--series-1)", "var(--series-2)", "var(--series-3)", "var(--neutral)", "var(--series-5)",
          "var(--series-6)"]


def _fmt(v, pct=False):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "–"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    if pct:
        return f"{v * 100:.1f}%"
    return f"{v:.3f}"


def _table(df: pd.DataFrame, pct_cols=(), highlight=None) -> str:
    h = "<table><tr>" + "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns) + "</tr>"
    for _, r in df.iterrows():
        cls = ' class="hl"' if highlight is not None and r.iloc[0] == highlight else ""
        h += f"<tr{cls}>" + "".join(
            (f"<td style='text-align:left'>{html.escape(r[c])}</td>" if isinstance(r[c], str)
             else f"<td>{html.escape(_fmt(r[c], c in pct_cols))}</td>")
            for c in df.columns) + "</tr>"
    return h + "</table>"


def _nice_ticks(lo, hi, n=5):
    if hi <= lo:
        hi = lo + 1
    step = 10 ** math.floor(math.log10((hi - lo) / n))
    for m in (1, 2, 2.5, 5, 10):
        if (hi - lo) / (step * m) <= n:
            step *= m; break
    start = math.ceil(lo / step) * step
    return [start + i * step for i in range(int((hi - start) / step) + 1)]


def svg_lines(series: dict, title: str, xlab="", ylab="", w=520, hgt=280, xfmt=None, yfmt=None,
              ylim=None, xdates=False, ref=None, points=None, logy=False) -> str:
    """series: name -> (x array, y array). x may be dates (xdates=True). logy: log10 y-axis."""
    if logy:
        series = {k: (x, np.log10(np.maximum(np.asarray(y, float), 1e-9))) for k, (x, y) in series.items()}
        fmt0 = yfmt or (lambda v: f"{v:g}")
        yfmt = lambda v: fmt0(10 ** v)  # noqa: E731
    L, R, T, B = 52, 14, 30, 38
    pw, ph = w - L - R, hgt - T - B
    xs_all, ys_all = [], []
    conv = {}
    for k, (x, y) in series.items():
        xv = np.array([d.timestamp() for d in x]) if xdates else np.asarray(x, float)
        yv = np.asarray(y, float)
        conv[k] = (xv, yv); xs_all.append(xv); ys_all.append(yv[~np.isnan(yv)])
    xmin = min(a.min() for a in xs_all); xmax = max(a.max() for a in xs_all)
    if ylim:
        ymin, ymax = ylim
    else:
        ymin = min(a.min() for a in ys_all); ymax = max(a.max() for a in ys_all)
        pad = (ymax - ymin) * 0.06 or 1; ymin -= pad; ymax += pad
    sx = lambda v: L + (v - xmin) / (xmax - xmin) * pw  # noqa: E731
    sy = lambda v: T + ph - (v - ymin) / (ymax - ymin) * ph  # noqa: E731
    o = [f'<svg viewBox="0 0 {w} {hgt}" width="100%" role="img" aria-label="{html.escape(title)}">',
         f'<text class="ttl" x="{L}" y="18">{html.escape(title)}</text>']
    if logy:
        yt = [math.log10(m * 10 ** k) for k in range(math.floor(ymin) - 1, math.ceil(ymax) + 1)
              for m in (1, 2, 5) if ymin <= math.log10(m * 10 ** k) <= ymax]
        if len(yt) > 7:
            yt = [v for v in yt if abs(v - round(v)) < 1e-9 or abs(v - round(v) - math.log10(3)) < 0.2] or yt[::2]
    else:
        yt = _nice_ticks(ymin, ymax)
    for tv in yt:
        y = sy(tv)
        o.append(f'<line class="gl" x1="{L}" x2="{L + pw}" y1="{y:.1f}" y2="{y:.1f}"/>')
        o.append(f'<text x="{L - 6}" y="{y + 3.5:.1f}" text-anchor="end">{(yfmt or (lambda v: f"{v:g}"))(tv)}</text>')
    if xdates and (xmax - xmin) < 2 * 365 * 86400:  # short span: month ticks
        months = pd.date_range(pd.Timestamp(xmin, unit="s").normalize(), pd.Timestamp(xmax, unit="s"), freq="MS")
        for d in months[::max(1, len(months) // 7)]:
            o.append(f'<text x="{sx(d.timestamp()):.1f}" y="{T + ph + 16}" text-anchor="middle">'
                     f'{d.strftime("%b %Y")}</text>')
    elif xdates:
        y0, y1 = pd.Timestamp(xmin, unit="s").year, pd.Timestamp(xmax, unit="s").year
        stepy = max(1, (y1 - y0) // 7)
        for yr in range(y0 + 1, y1 + 1, stepy):
            xv = pd.Timestamp(f"{yr}-01-01").timestamp()
            o.append(f'<text x="{sx(xv):.1f}" y="{T + ph + 16}" text-anchor="middle">{yr}</text>')
    else:
        for tv in _nice_ticks(xmin, xmax, 6):
            o.append(f'<text x="{sx(tv):.1f}" y="{T + ph + 16}" text-anchor="middle">'
                     f'{(xfmt or (lambda v: f"{v:g}"))(tv)}</text>')
    if xlab:
        o.append(f'<text x="{L + pw / 2}" y="{hgt - 4}" text-anchor="middle">{html.escape(xlab)}</text>')
    if ylab:
        o.append(f'<text x="12" y="{T + ph / 2}" text-anchor="middle" transform="rotate(-90 12 {T + ph / 2})">'
                 f'{html.escape(ylab)}</text>')
    if ref is not None:
        o.append(f'<line x1="{L}" x2="{L + pw}" y1="{sy(ref):.1f}" y2="{sy(ref):.1f}" '
                 f'stroke="var(--text-secondary)" stroke-dasharray="3 3" stroke-width="1"/>')
    for i, (k, (xv, yv)) in enumerate(conv.items()):
        if len(xv) > 1500:
            step = len(xv) // 1500 + 1; xv, yv = xv[::step], yv[::step]
        pts = " ".join(f"{sx(a):.1f},{sy(b):.1f}" for a, b in zip(xv, yv) if not np.isnan(b))
        o.append(f'<polyline fill="none" stroke="{_color(k, i)}" stroke-width="{2.6 if k == "RL agent" else 2}" '
                 f'stroke-linejoin="round" points="{pts}"/>')
        # hover targets
        hstep = max(1, len(xv) // 60)
        for a, b in list(zip(xv, yv))[::hstep]:
            if np.isnan(b):
                continue
            lab = pd.Timestamp(a, unit="s").strftime("%Y-%m-%d") if xdates else (xfmt or (lambda v: f"{v:.3g}"))(a)
            o.append(f'<circle class="hov" cx="{sx(a):.1f}" cy="{sy(b):.1f}" r="7"><title>{html.escape(k)}: '
                     f'{lab} → {(yfmt or (lambda v: f"{v:.3g}"))(b)}</title></circle>')
    if points:
        for name, (px, py, color) in points.items():
            for a, b in zip(px, py):
                a = a.timestamp() if xdates else a
                o.append(f'<circle cx="{sx(a):.1f}" cy="{sy(b):.1f}" r="4" fill="{color}" '
                         f'stroke="var(--surface-1)" stroke-width="1.5"><title>{html.escape(name)}</title></circle>')
    o.append("</svg>")
    leg = "".join(f'<span><i style="background:{_color(k, i)}"></i>{html.escape(k)}</span>'
                  for i, k in enumerate(series)) if (len(series) > 1 or points) else ""
    if points:
        leg += "".join(f'<span><i style="background:{c}"></i>{html.escape(n)}</span>' for n, (_, _, c) in points.items())
    return "".join(o) + (f'<div class="legend">{leg}</div>' if leg else "")


def svg_scatter(x, y, title: str, xlab="", ylab="", w=520, hgt=300, lim=None) -> str:
    """Predicted (x) vs actual (y) scatter with zero lines and quadrant counts."""
    L, R, T, B = 52, 14, 30, 38
    pw, ph = w - L - R, hgt - T - B
    x = np.asarray(x, float); y = np.asarray(y, float)
    xlo, xhi = lim[0] if lim else (x.min(), x.max())
    ylo, yhi = lim[1] if lim else (y.min(), y.max())
    sx = lambda v: L + (min(max(v, xlo), xhi) - xlo) / (xhi - xlo) * pw  # noqa: E731
    sy = lambda v: T + ph - (min(max(v, ylo), yhi) - ylo) / (yhi - ylo) * ph  # noqa: E731
    o = [f'<svg viewBox="0 0 {w} {hgt}" width="100%" role="img" aria-label="{html.escape(title)}">',
         f'<text class="ttl" x="{L}" y="18">{html.escape(title)}</text>']
    for tv in _nice_ticks(ylo, yhi):
        o.append(f'<line class="gl" x1="{L}" x2="{L + pw}" y1="{sy(tv):.1f}" y2="{sy(tv):.1f}"/>'
                 f'<text x="{L - 6}" y="{sy(tv) + 3.5:.1f}" text-anchor="end">{tv:g}</text>')
    for tv in _nice_ticks(xlo, xhi, 6):
        o.append(f'<text x="{sx(tv):.1f}" y="{T + ph + 16}" text-anchor="middle">{tv:g}</text>')
    o.append(f'<line x1="{sx(0):.1f}" x2="{sx(0):.1f}" y1="{T}" y2="{T + ph}" stroke="var(--text-secondary)" stroke-width="1"/>'
             f'<line x1="{L}" x2="{L + pw}" y1="{sy(0):.1f}" y2="{sy(0):.1f}" stroke="var(--text-secondary)" stroke-width="1"/>')
    for a, b in zip(x, y):
        right = (a > 0) == (b > 0)
        col = "var(--series-1)" if right else "var(--series-2)"
        o.append(f'<circle cx="{sx(a):.1f}" cy="{sy(b):.1f}" r="4" fill="{col}" fill-opacity="0.75" '
                 f'stroke="var(--surface-1)" stroke-width="1"><title>predicted {a:+.2f}σ, actual {b:+.2f}σ'
                 f'</title></circle>')
    q = {"pred up, went up": ((x > 0) & (y > 0)).sum(), "pred down, went down": ((x <= 0) & (y <= 0)).sum(),
         "pred up, went down": ((x > 0) & (y <= 0)).sum(), "pred down, went up": ((x <= 0) & (y > 0)).sum()}
    o.append(f'<text x="{L + pw - 4}" y="{T + 12}" text-anchor="end">✓ {q["pred up, went up"]}</text>'
             f'<text x="{L + 4}" y="{T + ph - 6}">✓ {q["pred down, went down"]}</text>'
             f'<text x="{L + pw - 4}" y="{T + ph - 6}" text-anchor="end">✗ {q["pred up, went down"]}</text>'
             f'<text x="{L + 4}" y="{T + 12}">✗ {q["pred down, went up"]}</text>')
    if xlab:
        o.append(f'<text x="{L + pw / 2}" y="{hgt - 4}" text-anchor="middle">{html.escape(xlab)}</text>')
    if ylab:
        o.append(f'<text x="12" y="{T + ph / 2}" text-anchor="middle" transform="rotate(-90 12 {T + ph / 2})">'
                 f'{html.escape(ylab)}</text>')
    o.append("</svg>")
    o.append('<div class="legend"><span><i style="background:var(--series-1)"></i>direction right</span>'
             '<span><i style="background:var(--series-2)"></i>direction wrong</span></div>')
    return "".join(o)


def svg_bars(cats, groups: dict, title: str, w=520, hgt=260, yfmt=None, ref=None, ylim=None) -> str:
    """Grouped vertical bars. groups: name -> list of values aligned with cats."""
    L, R, T, B = 52, 14, 30, 46
    pw, ph = w - L - R, hgt - T - B
    vals = np.array([v for g in groups.values() for v in g], float)
    ymin, ymax = ylim if ylim else (0, np.nanmax(vals) * 1.12)
    sy = lambda v: T + ph - (v - ymin) / (ymax - ymin) * ph  # noqa: E731
    o = [f'<svg viewBox="0 0 {w} {hgt}" width="100%" role="img" aria-label="{html.escape(title)}">',
         f'<text class="ttl" x="{L}" y="18">{html.escape(title)}</text>']
    for tv in _nice_ticks(ymin, ymax):
        o.append(f'<line class="gl" x1="{L}" x2="{L + pw}" y1="{sy(tv):.1f}" y2="{sy(tv):.1f}"/>')
        o.append(f'<text x="{L - 6}" y="{sy(tv) + 3.5:.1f}" text-anchor="end">{(yfmt or (lambda v: f"{v:g}"))(tv)}</text>')
    ng = len(groups); slot = pw / len(cats); bw = min(28, (slot - 12) / ng - 2)
    for ci, c in enumerate(cats):
        x0 = L + ci * slot + (slot - ng * (bw + 2)) / 2
        for gi, (gname, gv) in enumerate(groups.items()):
            v = gv[ci]
            if v is None or np.isnan(v):
                continue
            x = x0 + gi * (bw + 2); y = sy(max(v, ymin)); base = sy(ymin)
            hh = max(base - y, 1); r = min(4, bw / 2, hh)
            path = (f"M{x:.1f},{base:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
                    f"H{x + bw - r:.1f} Q{x + bw:.1f},{y:.1f} {x + bw:.1f},{y + r:.1f} V{base:.1f} Z")
            o.append(f'<path d="{path}" fill="{SERIES[gi % len(SERIES)]}"><title>{html.escape(str(c))} · '
                     f'{html.escape(gname)}: {(yfmt or (lambda v: f"{v:.3g}"))(v)}</title></path>')
        o.append(f'<text x="{L + ci * slot + slot / 2:.1f}" y="{T + ph + 15}" text-anchor="middle">'
                 f'{html.escape(str(c))}</text>')
    if ref is not None:
        o.append(f'<line x1="{L}" x2="{L + pw}" y1="{sy(ref):.1f}" y2="{sy(ref):.1f}" '
                 f'stroke="var(--text-secondary)" stroke-dasharray="3 3"/>')
    o.append("</svg>")
    leg = "".join(f'<span><i style="background:{SERIES[i % len(SERIES)]}"></i>{html.escape(k)}</span>'
                  for i, k in enumerate(groups)) if ng > 1 else ""
    return "".join(o) + (f'<div class="legend">{leg}</div>' if leg else "")


EXPLAIN_CSS = """
.flow{display:flex;flex-wrap:wrap;align-items:stretch;gap:6px;margin:10px 0 4px}
.flow div{background:var(--surface-2);border-radius:8px;padding:8px 10px;font-size:12.5px;flex:1 1 120px}
.flow div b{display:block;color:var(--text-primary);margin-bottom:2px}
.flow span{align-self:center;color:var(--text-secondary)}
.kf li{margin:4px 0}.toc a{color:var(--series-1)}
code{background:var(--surface-2);padding:1px 5px;border-radius:4px;font-size:12.5px}
"""


def _explainer(syn: dict | None, ndx: dict[int, dict]) -> str:
    """The 'what was built' section, with key findings computed from the run."""
    pc = lambda v: "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v * 100:.1f}%"  # noqa
    o = ["<h2>0 · What was built</h2>",
         "<p>Both scope documents point at the same core artefact, <code>vol_selective.py</code>: the research "
         "paper uses it on US100 and the predictive-maintenance project reuses its memory, gate, shadow scoring, "
         "retraction and walk-forward loop (PROJECT_SCOPE §13). It was not in the folder, so it was built from "
         "scratch as one dependency-light file (numpy + pandas only), then run on synthetic data with known ground "
         "truth and on <code>NASDAQ100.csv</code> (daily NDX close, 3 Jan 2000 – 3 Dec 2026: 7,022 rows, of which the 250 blank holiday rows are dropped, leaving 6,772 trading days).</p>",
         "<div class='flow'>"
         "<div><b>1 · Features</b>EWMA-vol-normalised returns → 5-segment 20-day shape, 60-day trend, vol ratio "
         "(fast/slow), vol level (3-year percentile), plus MACD, RSI and Stochastic indicators. Causal standardisation.</div><span>→</span>"
         "<div><b>2 · Pattern memory</b>Online clusters: join the nearest if closer than r_new, else create. EW "
         "centroids and EW outcome mean/variance.</div><span>→</span>"
         "<div><b>3 · Three-part gate</b>similarity (radius shrinks in high vol) · confidence (|t| of cluster "
         "outcome) · utility (Beta posterior of the live track record)</div><span>→</span>"
         "<div><b>4 · Forecast or abstain</b>Issue the sign of the cluster mean, or defer with a reason: novel "
         "pattern / low confidence / poor track record.</div><span>→</span>"
         "<div><b>5 · Learn &amp; retract</b>When the outcome becomes observable: shadow-score the cluster, learn "
         "the window, then remove / merge / age clusters.</div></div>",
         "<p class='note'>Strict walk-forward: at bar <i>t</i> the memory only knows outcomes y<sub>s</sub> with "
         "s + h ≤ t. A self-test scrambles the future and checks that no earlier decision changes.</p>",
         "<h3>Scope item → implementation</h3>"]
    rows = [
        ("Multi-scale vol-normalised shape, vol ratio, vol level", "build_features()", "High-low range omitted: the FRED file is close-only"),
        ("Technical indicators (added on request): MACD, RSI, Stochastic", "technical_indicators()", "MACD(12,26,9) and histogram ÷ (price·σ); RSI(14) Wilder; Stochastic %K(14) and %K−%D(3) from closes (no high/low in the data); weight 0.5"),
        ("Mean reversion (added on request): features + a stand-alone rule", "mean_reversion_signals(), run_mean_reversion()", "Features: Bollinger z-score (20d), distance from 50-day average in σ, RSI(2); weight 0.5. Rule: |z| ≥ 1 → bet on a move back to the average"),
        ("Reinforcement learning (added on request): confirmation agent", "rl_states(), run_rl_agent()", "Contextual bandit over 54 situations (trend × volatility × model signal × mean-reversion signal). Learns the reward of long/short vs cash once outcomes are known; trades only when ~84% confident it beats cash after costs"),
        ("RL with MACD / RSI / momentum (added on request)", "rl_indicator_states(), run_rl_agent(states=...)", "Same confirmation agent, but its situation is MACD vs signal × RSI zone × 20-day momentum × volatility (54 states)"),
        ("RL mixing momentum and the memory model (added on request)", "rl_mix_states(), run_rl_agent(states=...)", "Situation = MACD vs signal × RSI zone × 20-day momentum × memory-model signal (54 states); trades only when ≈84% confident it beats cash"),
        ("Trend rule (added for comparison)", "run_trend_rule()", "Long when the close is above its 200-day average, otherwise cash"),
        ("Target: forward h-bar return in vol units, h ∈ {1, 5}", "build_features()", "y = Σr(t+1..t+h) / (σ_t·√h)"),
        ("Online clustering memory, EW centroids and outcomes", "PatternMemory.learn()", "Variance shrunk toward 1σ (3 pseudo-obs) so new clusters can't fake high t-stats"),
        ("Gate: similarity + confidence + utility", "run_selective()", "Radius ÷ (1 + 0.5·max(0, 2·(vol pct − 0.5)))"),
        ("Shadow evaluation of every matched cluster", "PatternMemory.shadow_score()", "Scored whether or not the forecast was issued"),
        ("Retraction: removal, merging, ageing, memory cap", "PatternMemory.retract()", "Each part switchable for ablations"),
        ("Planned upgrade: Beta-posterior / CUSUM utility test", "utility(), shadow_score()", "Done: Beta posterior for gate and removal, one-sided CUSUM on misses for drift alarms"),
        ("Chronological splits, no tuning on test", "SPLITS, tune_on_period()", "Tune 2000–12 (data starts 2000), validate 2013–17, test 2018–26 only with --final-test"),
        ("Pre-registered coverage target 10–20%", "tune_on_period()", "3×3 grid over r_gate, t_min; scored on 2000–12 only"),
        ("Baselines: always-long, no gating, kNN, AR, random abstention", "run_knn(), run_ar(), always_long(), random_abstention()", "GARCH and a deep forecaster are not built yet (P3)"),
        ("Ablations: gate, vol gate/features/targeting, retraction variants", "ABLATIONS", "10 variants, all run on every dataset"),
        ("Metrics, risk–coverage, AURC, Sharpe after costs, regimes, events", "metrics(), risk_coverage(), by_regime(), by_event()", "2 bp per unit turnover"),
        ("Stationary block-bootstrap confidence intervals", "bootstrap_compare()", "Mean block 20 bars, 1,000 resamples, joint resampling across models"),
        ("Synthetic data: planted vol-conditional patterns + drift", "make_synthetic()", "4 templates; one sign depends on vol regime; two flip at the midpoint"),
        ("Leakage / look-ahead test", "selftest()", "Plus feature causality, exact statistics, bootstrap sanity"),
    ]
    o.append(_table(pd.DataFrame(rows, columns=["scope item", "where", "notes"])))
    o.append("<h3>Fixes made while validating on synthetic data</h3><ol class='kf'>"
             "<li><b>Exploding t-stats.</b> One-member clusters had near-zero variance, so |t| reached the thousands "
             "and passed the confidence gate. Fix: shrink the variance toward 1σ.</li>"
             "<li><b>Context features swamped the shape match.</b> Trend, vol ratio and vol level differ between "
             "instances of the same planted pattern, so pattern instances landed in different clusters. Fix: weight "
             "the context features at 0.4 in the distance. Shape drives the match; volatility still conditions it.</li>"
             "<li><b>No reaction to drift.</b> A long good track record kept a stale cluster's utility high after "
             "its pattern flipped. Fix: add the CUSUM drift alarm the scope planned, with a faster-decaying track "
             "record. Tracing the drifted cluster also showed a design effect: the bar one day before a pattern ends "
             "joins the same cluster, and its outcome never flips. So the cluster's mean shrinks toward 0 instead of "
             "changing sign. See the retraction finding below.</li></ol>")

    kf = []
    if syn:
        s = syn["summary"]
        g = lambda m, c: s.loc[m, (c, "mean")]  # noqa: E731
        kf.append(f"<b>Gating works on synthetic data.</b> Over {len(syn['seeds'])} unseen seeds the full model "
                  f"hits {pc(g('full', 'hit_rate'))} at {pc(g('full', 'coverage'))} coverage. Accept-all hits "
                  f"{pc(g('no_gating', 'hit_rate'))} and the kNN analog {pc(g('kNN analog', 'hit_rate'))}. Mean signed "
                  f"outcome roughly doubles ({g('full', 'mean_signed_outcome'):.2f}σ vs "
                  f"{g('no_gating', 'mean_signed_outcome'):.2f}σ).")
        kf.append(f"<b>Vol targeting matters; the vol gate and vol features don't, on synthetic data.</b> Without "
                  f"vol targeting the hit rate falls to {pc(g('no_vol_targeting', 'hit_rate'))}. Removing the vol gate "
                  f"({pc(g('no_vol_gate', 'hit_rate'))}) or the vol features ({pc(g('no_vol_features', 'hit_rate'))}) "
                  f"changes it by less than one seed-to-seed standard deviation.")
        kf.append(f"<b>Retraction is not shown to help on synthetic data</b> "
                  f"({pc(g('no_retraction', 'hit_rate'))} without it vs {pc(g('full', 'hit_rate'))} with it). This "
                  f"matches the prototype finding in the research scope. Merging never fires: clusters are born more "
                  f"than r_new apart and rarely drift within merge_radius. So 'merge only' equals 'no retraction'.")
    for h, r in ndx.items():
        P = r["report_period"]
        t = r["tables"][P].set_index("model")
        b = r["bootstrap"]
        f, ng, al = t.loc["full"], t.loc["no_gating"], t.loc["always long"]
        ci = b["hit_minus_50"]
        sig = "excludes" if ci["lo"] > 0 or ci["hi"] < 0 else "includes"
        line = (f"<b>NDX, h={h}, {period_label(P)}:</b> the full model accepts {pc(f['coverage'])} of days with hit "
                f"rate {pc(f['hit_rate'])}, vs {pc(ng['hit_rate'])} without gating and {pc(al['hit_rate'])} for "
                f"always-long. The 95% bootstrap CI of (hit − 50%) is [{ci['lo'] * 100:+.1f}, {ci['hi'] * 100:+.1f}] pp "
                f"and {sig} zero. Edge over the up-rate within the accepted days: "
                f"[{b['hit_minus_up_rate_in_accepted']['lo'] * 100:+.1f}, "
                f"{b['hit_minus_up_rate_in_accepted']['hi'] * 100:+.1f}] pp.")
        if h == 1 and "sharpe" in t.columns:
            line += f" Sharpe after costs {f['sharpe']:.2f} vs buy-and-hold {al['sharpe']:.2f}."
        kf.append(line)
    if ndx:
        r1 = ndx.get(1) or next(iter(ndx.values()))
        t1 = r1["tables"][r1["report_period"]].set_index("model")
        base = t1.loc["full", "hit_rate"]
        names = {"no_retraction": "retraction", "no_vol_features": "the vol features",
                 "no_vol_gate": "the vol gate", "no_vol_targeting": "vol targeting",
                 "no_util_gate": "the utility gate", "no_indicators": "the indicators",
                 "no_mean_reversion": "the mean-reversion features"}
        andj = lambda xs: xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]  # noqa: E731
        hurt = [v for k, v in names.items() if k in t1.index and t1.loc[k, "hit_rate"] < base - 0.005]
        helped = [v for k, v in names.items() if k in t1.index and t1.loc[k, "hit_rate"] > base + 0.005]
        kf.append(f"<b>Bottom line on real data:</b> in the {period_label(r1['report_period'])} the gate does not yet produce a "
                  "statistically significant edge, and it does not beat NDX's upward drift. This is the "
                  "high-likelihood risk the scope anticipated. "
                  + (f"At h={r1['h']}, removing {andj(hurt)} lowers the hit rate, so those look useful. "
                     if hurt else "")
                  + (f"Removing {andj(helped)} <i>raises</i> it, so those currently add noise rather than "
                     f"signal on NDX. " if helped else "")
                  + "These ablation differences are all within the bootstrap noise. "
                  + untouched_note(r1["report_period"]))
        ind_bits = []
        if syn is not None and "no_indicators" in syn["summary"].index:
            ss = syn["summary"]
            ind_bits.append(f"synthetic {pc(ss.loc['full', ('hit_rate', 'mean')])} with vs "
                            f"{pc(ss.loc['no_indicators', ('hit_rate', 'mean')])} without")
        for h, r in ndx.items():
            t = r["tables"][r["report_period"]].set_index("model")
            if "no_indicators" in t.index:
                ind_bits.append(f"NDX h={h} {pc(t.loc['full', 'hit_rate'])} with vs "
                                f"{pc(t.loc['no_indicators', 'hit_rate'])} without")
        if ind_bits:
            kf.append("<b>MACD / RSI / Stochastic indicators:</b> hit rate " + "; ".join(ind_bits) + ". "
                      "The indicators are built from the same closing prices as the shape features. On these "
                      "results they add little information and mostly change which days the gate accepts.")
    o.append("<h3>Key findings</h3><ul class='kf'>" + "".join(f"<li>{k}</li>" for k in kf) + "</ul>")
    o.append("<h3>Not built yet</h3><ul class='kf'>"
             "<li><b>N-CMAPSS predictive-maintenance transfer</b> (the PROJECT_SCOPE track): the dataset isn't in "
             "the folder, and the 1D-CNN, cost model J and Streamlit dashboard are still to do. "
             "<code>PatternMemory</code> and the gate are generic: they take any feature vector and scalar outcome, "
             "so they can be applied to RUL errors.</li>"
             "<li>GARCH(1,1)-t and deep-forecaster baselines, Diebold–Mariano tests, conformal gate calibration, "
             "intraday Dukascopy data with seasonality removal, and the S&amp;P 500 / non-equity generalisation runs.</li>"
             "</ul>")
    o.append("<h3>How to reproduce</h3><p><code>python vol_selective.py selftest</code> · "
             "<code>python vol_selective.py all</code> (about 10 minutes; writes results/*.csv and this report) · "
             "<code>python vol_selective.py report</code> (rebuilds this page from the cached run) · "
             "<code>python vol_selective.py ndx --h 1 --final-test</code> (the one-time held-out test).</p>")
    return "\n".join(o)


def _pva_parts(r: dict, h: int, P: str, asset: str = "NDX") -> dict:
    """Predicted-vs-actual pieces: price chart, move chart, scatter, direction table, errors, growth of $1."""
    cfg = r["config"]
    close_all = r["close"]
    lr = np.log(close_all).diff()
    sig_all = np.sqrt(lr.pow(2).ewm(alpha=1 - cfg["lam_fast"], adjust=False).mean())
    fr = period(r["full_run"], P)
    fr = fr[fr["predicted"] & fr["y"].notna()]
    acc = fr[fr["accepted"]]
    out = {"n_acc": len(acc)}
    if len(acc) == 0:
        return out
    pos = close_all.index.get_indexer(acc.index)
    tgt_dates = close_all.index[pos + h]
    sig = sig_all.reindex(acc.index).to_numpy()
    today = close_all.reindex(acc.index).to_numpy()
    pred_close = today * np.exp(acc["pred_mean"].to_numpy() * sig * math.sqrt(h))
    actual_close = close_all.iloc[pos + h].to_numpy()

    z0 = fr.index[-1] - pd.DateOffset(months=6)
    zc = close_all.loc[z0:fr.index[-1] + pd.Timedelta(days=10)]
    m = tgt_dates >= z0
    up = m & (acc["pred_sign"].to_numpy() > 0); dn = m & (acc["pred_sign"].to_numpy() < 0)
    out["price"] = svg_lines(
        {"actual close": (list(zc.index), zc.values)},
        f"{asset}: actual close vs predicted close (last 6 months)", xdates=True, yfmt=lambda v: f"{v:,.0f}",
        points={"predicted (forecast up)": (list(tgt_dates[up]), pred_close[up], "var(--series-3)"),
                "predicted (forecast down)": (list(tgt_dates[dn]), pred_close[dn], "var(--series-2)")})
    fz, az = fr.loc[z0:], acc.loc[z0:]
    out["moves"] = svg_lines(
        {"actual move": (list(fz.index), fz["y"].clip(-4, 4).to_numpy())},
        f"Actual vs predicted {h}-day move, in σ (last 6 months)", xdates=True, ylim=(-4, 4), ref=0.0,
        points={"predicted move": (list(az.index), az["pred_mean"].clip(-4, 4).to_numpy(), "var(--series-2)")})
    out["scatter"] = svg_scatter(acc["pred_mean"], acc["y"], "Every forecast: predicted vs actual move (σ)",
                                 xlab="predicted move (σ)", ylab="actual move (σ)", lim=((-1.5, 1.5), (-4, 4)))
    pu, au = acc["pred_sign"] > 0, acc["y"] > 0
    out["conf"] = _table(pd.DataFrame({
        "": ["said UP", "said DOWN", "all forecasts"],
        "went up": [int((pu & au).sum()), int((~pu & au).sum()), int(au.sum())],
        "went down": [int((pu & ~au).sum()), int((~pu & ~au).sum()), int((~au).sum())],
        "right": [float(au[pu].mean()) if pu.any() else np.nan,
                  float((~au[~pu]).mean()) if (~pu).any() else np.nan, float((pu == au).mean())]}),
        pct_cols=("right",))
    out["err_model"] = float(np.mean(np.abs(pred_close - actual_close) / actual_close))
    out["err_naive"] = float(np.mean(np.abs(today - actual_close) / actual_close))
    if h == 1:
        p_ = (fr["pred_sign"] * fr["accepted"]).to_numpy()
        ret = fr["fwd_ret"].fillna(0).to_numpy()
        turn = np.abs(np.diff(p_, prepend=0))
        strat = np.exp(np.cumsum(p_ * ret - 2e-4 * turn)); bh = np.exp(np.cumsum(ret))
        out["growth_model"], out["growth_hold"] = float(strat[-1]), float(bh[-1])
        out["growth"] = svg_lines({"buy and hold": (list(fr.index), bh),
                                   "follow the model (after costs)": (list(fr.index), strat)},
                                  "Growth of $1", xdates=True, yfmt=lambda v: f"${v:.2f}")
    return out


DASH_CSS = """
body{margin:0}.viz-root{max-width:1180px;padding:20px 24px 40px}
.top{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;flex-wrap:wrap;margin-bottom:12px}
.tabs{display:flex;gap:4px;flex-wrap:wrap;border-bottom:1px solid var(--grid);margin:8px 0 18px;position:sticky;top:0;
background:var(--surface-1);z-index:5;padding-top:6px}
.tabs button{font:inherit;font-size:13px;background:none;border:0;border-bottom:2px solid transparent;color:var(--text-secondary);
padding:8px 8px;cursor:pointer;border-radius:6px 6px 0 0;white-space:nowrap}
.tabs button:hover{color:var(--text-primary);background:var(--surface-2)}
.tabs button[aria-selected=true]{color:var(--text-primary);border-bottom-color:var(--series-1);font-weight:600}
.panel{display:none}.panel.on{display:block}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:4px 0 16px}
.kpi{background:var(--surface-2);border-radius:10px;padding:12px 14px}
.kpi .lab{font-size:12px;color:var(--text-secondary)}.kpi .val{font-size:26px;font-weight:650;margin:2px 0;
font-variant-numeric:tabular-nums;color:var(--text-primary)}.kpi .sub{font-size:12px;color:var(--text-secondary)}
.badge{display:inline-flex;align-items:center;gap:6px;font-size:12.5px;font-weight:600;padding:3px 10px;border-radius:99px}
.b-good{background:color-mix(in srgb,#0a8a2a 16%,transparent);color:var(--good)}
.b-warn{background:color-mix(in srgb,#c98a00 18%,transparent);color:var(--warn)}
.b-bad{background:color-mix(in srgb,#d0312d 15%,transparent);color:var(--bad)}
.viz-root{--good:#0a7a26;--warn:#8a5d00;--bad:#b42320}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{--good:#4cc76a;--warn:#e5ad3a;--bad:#f07070}}
.verdict{background:var(--surface-2);border-radius:12px;padding:16px 18px;margin:0 0 16px;font-size:15px}
.verdict b{color:var(--text-primary)}
.score{width:100%}.score td,.score th{padding:9px 10px;font-size:13.5px}
details{background:var(--surface-2);border-radius:10px;padding:10px 14px;margin:10px 0}
details summary{cursor:pointer;font-weight:600;color:var(--text-primary)}
details[open] summary{margin-bottom:8px}
.how li{margin:5px 0}.panel .grid2{margin-bottom:18px}.card svg+.legend{margin-bottom:4px}
.card table+svg,.card p+svg{margin-top:14px}.card h4{margin:0 0 6px;font-size:13.5px}
.big-note{font-size:13.5px;color:var(--text-secondary);margin:6px 0 0}
"""

EQW_CSS = """
.eqw .ctl{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center;margin:2px 0 8px;font-size:12.5px}
.eqw .ctl .grp{display:flex;gap:2px;background:var(--surface-1);border-radius:8px;padding:2px}
.eqw .ctl button{font:inherit;font-size:12px;border:0;background:none;color:var(--text-secondary);padding:4px 9px;
border-radius:6px;cursor:pointer}.eqw .ctl button:hover{color:var(--text-primary)}
.eqw .ctl button.on{background:var(--surface-2);color:var(--text-primary);font-weight:600;box-shadow:0 0 0 1px var(--grid)}
.eqw .ctl label{display:flex;gap:5px;align-items:center;color:var(--text-secondary);cursor:pointer}
.eqw .wrap{position:relative}.eqw svg{display:block;width:100%;height:auto;touch-action:none;user-select:none}
.eqw svg text{fill:var(--text-secondary);font-size:11px}
.eqw .tip{position:absolute;pointer-events:none;background:var(--surface-1);border:1px solid var(--grid);border-radius:8px;
padding:7px 9px;font-size:12px;box-shadow:0 4px 14px rgba(0,0,0,.25);display:none;z-index:4;min-width:180px}
.eqw .tip b{display:block;margin-bottom:3px;color:var(--text-primary)}
.eqw .tip div{display:flex;justify-content:space-between;gap:12px;font-variant-numeric:tabular-nums}
.eqw .tip i,.eqw .chips i,.eqw table i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px}
.eqw .chips{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0 4px}
.eqw .chips button{font:inherit;font-size:12px;border:1px solid var(--grid);background:var(--surface-1);color:var(--text-primary);
border-radius:99px;padding:3px 10px;cursor:pointer}.eqw .chips button.off{opacity:.38;text-decoration:line-through}
.eqw .hint{font-size:11.5px;color:var(--text-secondary)}
.eqw table{width:100%}.eqw .range{font-size:12px;color:var(--text-secondary);margin-left:auto}
table.sortable th{cursor:pointer}table.sortable th:hover{color:var(--text-primary)}
table.sortable th.asc::after{content:' ▲';font-size:9px}table.sortable th.desc::after{content:' ▼';font-size:9px}
"""

EQW_JS = r"""
<script>
(function(){
const fmt$=v=>'$'+(Math.round(v)||0).toLocaleString('en-US'), fmtP=v=>(v>=0?'+':'')+v.toFixed(1)+'%';
function nice(lo,hi,n){if(!(hi>lo))hi=lo+1;let st=Math.pow(10,Math.floor(Math.log10((hi-lo)/n)));
 for(const m of[1,2,2.5,5,10]){if((hi-lo)/(st*m)<=n){st*=m;break;}} const o=[];for(let v=Math.ceil(lo/st)*st;v<=hi+1e-9;v+=st)o.push(v);return o;}
function initEq(root){
 const D=JSON.parse(root.querySelector('script[type="application/json"]').textContent);
 const T=D.dates.map(s=>Date.parse(s+'T00:00:00Z')), N=T.length, START=D.start;
 const S=D.series.map(s=>Object.assign({on:true},s));
 const W=D.w||900,H=D.h||340,L=66,R=14,TP=12,B=30,pw=W-L-R,ph=H-TP-B;
 let lo=0,hi=N-1,view='eq',log=false,rebase=false;
 const NS='http://www.w3.org/2000/svg', svg=root.querySelector('svg'), tip=root.querySelector('.tip');
 svg.setAttribute('viewBox',`0 0 ${W} ${H}`);
 const el=(t,a,p)=>{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);(p||svg).appendChild(e);return e;};
 const hasReal=S.some(s=>s.real);
 if(!hasReal)root.querySelector('[data-v="real"]').style.display='none';
 function base(s){return view==='real'?(s.real||null):s.eq;}
 function series(s){const b=base(s);if(!b)return null;const a=b.slice(lo,hi+1),b0=a[0];
  if(view==='dd'){let pk=-1e18;return a.map(v=>{pk=Math.max(pk,v);return(v/pk-1)*100;});}
  if(view==='ret')return a.map(v=>(v/b0-1)*100);
  return rebase?a.map(v=>v/b0*START):a;}
 const isMoney=()=>view==='eq'||view==='real', useLog=()=>log&&isMoney();
 let Y=null,X=null;
 function draw(){
  svg.innerHTML='';const vis=S.filter(s=>s.on).map(s=>[s,series(s)]).filter(p=>p[1]);
  let mn=1e18,mx=-1e18;vis.forEach(([s,a])=>a.forEach(v=>{if(isFinite(v)){mn=Math.min(mn,v);mx=Math.max(mx,v);}}));
  if(!(mx>mn)){mn=(mn<1e17?mn:0)-1;mx=mn+2;}
  const tr=v=>useLog()?Math.log10(Math.max(v,1e-9)):v; let a=tr(mn),b=tr(mx),pad=(b-a)*.06;a-=pad;b+=pad;
  if(view==='dd'){b=Math.max(b,0.5);}
  Y=v=>TP+ph-(tr(v)-a)/(b-a)*ph; X=i=>L+(hi===lo?0:(i-lo)/(hi-lo))*pw;
  let ticks;if(useLog()){ticks=[];for(let k=Math.floor(a)-1;k<=Math.ceil(b);k++)for(const m of[1,2,5]){const v=m*Math.pow(10,k);if(Math.log10(v)>=a&&Math.log10(v)<=b)ticks.push(v);}}
  else ticks=nice(a,b,5);
  ticks.forEach(v=>{const y=Y(v);el('line',{x1:L,x2:L+pw,y1:y,y2:y,stroke:'var(--grid)'});
   const t=el('text',{x:L-6,y:y+3.5,'text-anchor':'end'});t.textContent=isMoney()?(v>=10000?'$'+(v/1000).toLocaleString('en-US',{maximumFractionDigits:1})+'k':fmt$(v)):v.toFixed(0)+'%';});
  const span=(T[hi]-T[lo])/864e5, d0=new Date(T[lo]),d1=new Date(T[hi]);
  const marks=[];if(span>900){for(let y=d0.getUTCFullYear()+1;y<=d1.getUTCFullYear();y++)marks.push([Date.UTC(y,0,1),String(y)]);
   const st=Math.max(1,Math.ceil(marks.length/8));for(let i=marks.length-1;i>=0;i--)if(i%st)marks.splice(i,1);}
  else{const step=span>400?3:span>150?2:span>60?1:0;let d=new Date(Date.UTC(d0.getUTCFullYear(),d0.getUTCMonth()+1,1));
   while(d<=d1){marks.push([d.getTime(),d.toLocaleDateString('en-US',{month:'short',year:'2-digit',timeZone:'UTC'})]);d=new Date(Date.UTC(d.getUTCFullYear(),d.getUTCMonth()+(step||1),1));}
   if(step===0&&span<40){marks.length=0;for(let i=lo;i<=hi;i+=Math.max(1,Math.round((hi-lo)/6)))marks.push([T[i],new Date(T[i]).toLocaleDateString('en-US',{month:'short',day:'numeric',timeZone:'UTC'})]);}}
  const xOf=t=>{let i=lo;while(i<hi&&T[i]<t)i++;return X(i);};
  marks.forEach(([t,l])=>{const x=xOf(t);if(x<L+10||x>L+pw-10)return;const e=el('text',{x:x,y:TP+ph+18,'text-anchor':'middle'});e.textContent=l;});
  if(view==='dd'||view==='ret')el('line',{x1:L,x2:L+pw,y1:Y(0),y2:Y(0),stroke:'var(--text-secondary)','stroke-dasharray':'3 3'});
  else if(START>=mn&&START<=mx)el('line',{x1:L,x2:L+pw,y1:Y(START),y2:Y(START),stroke:'var(--text-secondary)','stroke-dasharray':'3 3','stroke-width':.8});
  const stride=Math.max(1,Math.floor((hi-lo)/(pw*1.5)));
  vis.forEach(([s,arr])=>{let d='',pen=false;for(let i=0;i<arr.length;i+=(i+stride<arr.length?stride:Math.max(1,arr.length-1-i))){
    const v=arr[i];if(!isFinite(v)){pen=false;continue;}d+=(pen?'L':'M')+X(lo+i).toFixed(1)+','+Y(v).toFixed(1);pen=true;if(i===arr.length-1)break;}
   const p=el('path',{d:d,fill:'none','stroke-width':s.name==='RL agent (momentum + memory model)'||s.name==='RL on your rule'?2.8:1.8,'stroke-linejoin':'round'});p.style.stroke=s.color;});
  hov=el('g',{});sel=el('rect',{y:TP,height:ph,fill:'var(--series-1)','fill-opacity':.12,width:0,x:0});
  const ov=el('rect',{x:L,y:TP,width:pw,height:ph,fill:'transparent',style:'cursor:crosshair'});bindOverlay(ov);
  root.querySelector('.range').textContent=new Date(T[lo]).toISOString().slice(0,10)+' → '+new Date(T[hi]).toISOString().slice(0,10)+` · ${hi-lo+1} days`;
  stats();
 }
 let hov,sel,drag=null;
 function idxAt(ev){const r=svg.getBoundingClientRect(),x=(ev.clientX-r.left)/r.width*W;return[Math.max(lo,Math.min(hi,Math.round(lo+(x-L)/pw*(hi-lo)))),x];}
 function bindOverlay(ov){
  ov.addEventListener('pointerdown',ev=>{const[i,x]=idxAt(ev);drag={i0:i,x0:x};ov.setPointerCapture(ev.pointerId);});
  ov.addEventListener('pointermove',ev=>{const[i,x]=idxAt(ev);
   if(drag){const x0=Math.min(drag.x0,x),x1=Math.max(drag.x0,x);sel.setAttribute('x',Math.max(L,x0));sel.setAttribute('width',Math.min(L+pw,x1)-Math.max(L,x0));}
   showTip(i,ev);});
  ov.addEventListener('pointerup',ev=>{const[i]=idxAt(ev);if(drag&&Math.abs(i-drag.i0)>=5){lo=Math.min(i,drag.i0);hi=Math.max(i,drag.i0);setBtn(null);drag=null;draw();}else{drag=null;sel.setAttribute('width',0);}});
  ov.addEventListener('pointerleave',()=>{if(!drag){tip.style.display='none';hov.innerHTML='';}});
  ov.addEventListener('dblclick',()=>{lo=0;hi=N-1;setBtn('ALL');draw();});
 }
 function showTip(i,ev){hov.innerHTML='';const x=X(i);el('line',{x1:x,x2:x,y1:TP,y2:TP+ph,stroke:'var(--text-secondary)','stroke-width':.8},hov);
  const rows=[];S.forEach(s=>{if(!s.on)return;const a=series(s);if(!a)return;const v=a[i-lo];if(!isFinite(v))return;
   const c=el('circle',{cx:x,cy:Y(v),r:3.6,stroke:'var(--surface-1)','stroke-width':1.2},hov);c.style.fill=s.color;rows.push([s,v]);});
  rows.sort((p,q)=>q[1]-p[1]);
  tip.innerHTML='<b>'+new Date(T[i]).toLocaleDateString('en-US',{year:'numeric',month:'short',day:'numeric',timeZone:'UTC'})+'</b>'+
   rows.map(([s,v])=>`<div><span><i style="background:${s.color}"></i>${s.name}</span><span>${isMoney()?fmt$(v):fmtP(v)}</span></div>`).join('');
  tip.style.display='block';const wr=root.querySelector('.wrap').getBoundingClientRect(),r=svg.getBoundingClientRect();
  let left=(x/W)*r.width+14;if(left+tip.offsetWidth>wr.width)left=(x/W)*r.width-tip.offsetWidth-14;
  tip.style.left=Math.max(0,left)+'px';tip.style.top=Math.max(0,ev.clientY-wr.top-tip.offsetHeight/2)+'px';}
 function stats(){
  const tb=S.find(s=>/T-bills/.test(s.name)),useReal=view==='real';
  const tbRet=tb&&(useReal?tb.real:tb.eq)?((useReal?tb.real:tb.eq)[hi]/(useReal?tb.real:tb.eq)[lo]-1):null;
  const rows=S.filter(s=>s.on).map(s=>{const b=(useReal&&s.real)?s.real:s.eq,a=b.slice(lo,hi+1),r=a[a.length-1]/a[0]-1,days=(T[hi]-T[lo])/864e5;
   let pk=-1e18,dd=0,rs=[];a.forEach((v,k)=>{pk=Math.max(pk,v);dd=Math.min(dd,v/pk-1);});
   const nom=s.eq.slice(lo,hi+1);for(let k=1;k<nom.length;k++)rs.push(nom[k]/nom[k-1]-1);  // Sharpe from nominal $
   const m=rs.reduce((x,y)=>x+y,0)/Math.max(rs.length,1),sd=Math.sqrt(rs.reduce((x,y)=>x+(y-m)*(y-m),0)/Math.max(rs.length-1,1));
   const fin=rebase||view!=='eq'&&view!=='real'?START*(1+r):a[a.length-1];
   return{s,fin:(rebase?START*(1+r):a[a.length-1]),r,cagr:days>20?Math.pow(1+r,365.25/days)-1:NaN,dd,sh:(sd>1e-5&&rs.filter(x=>Math.abs(x)>1e-9).length>rs.length*0.1&&!/T-bills/.test(s.name))?m/sd*Math.sqrt(252):NaN,
    vt:tbRet!==null?(1+r)/(1+tbRet)-1:NaN};}).sort((p,q)=>q.r-p.r);
  const f=v=>isFinite(v)?(v*100).toFixed(1)+'%':'–';
  root.querySelector('tbody').innerHTML=rows.map(o=>`<tr><td style="text-align:left"><i style="background:${o.s.color}"></i>${o.s.name}</td><td>${fmt$(o.fin)}</td><td>${f(o.r)}</td><td>${f(o.cagr)}</td><td>${f(o.dd)}</td><td>${isFinite(o.sh)?o.sh.toFixed(2):'–'}</td><td>${f(o.vt)}</td></tr>`).join('');
  root.querySelector('.stt').textContent=(useReal?'after inflation':'nominal')+(rebase?', restarted at $'+START.toLocaleString('en-US'):'');}
 function chips(){const c=root.querySelector('.chips');c.innerHTML='';S.forEach((s,k)=>{const b=document.createElement('button');
  b.innerHTML=`<i style="background:${s.color}"></i>${s.name}`;if(!s.on)b.classList.add('off');
  b.onclick=()=>{s.on=!s.on;chips();draw();};b.ondblclick=e=>{e.preventDefault();S.forEach((x,j)=>x.on=j===k);chips();draw();};c.appendChild(b);});}
 function setBtn(r){root.querySelectorAll('[data-r]').forEach(b=>b.classList.toggle('on',b.dataset.r===r));}
 root.querySelectorAll('[data-r]').forEach(b=>b.onclick=()=>{const r=b.dataset.r,end=new Date(T[N-1]);hi=N-1;
  let from;if(r==='ALL')from=-Infinity;else if(r==='YTD')from=Date.UTC(end.getUTCFullYear(),0,1);
  else{const m={'3M':3,'6M':6,'1Y':12}[r];from=Date.UTC(end.getUTCFullYear(),end.getUTCMonth()-m,end.getUTCDate());}
  lo=0;while(lo<hi-1&&T[lo]<from)lo++;setBtn(r);draw();});
 root.querySelectorAll('[data-v]').forEach(b=>b.onclick=()=>{view=b.dataset.v;root.querySelectorAll('[data-v]').forEach(x=>x.classList.toggle('on',x===b));draw();});
 root.querySelector('.lg').onchange=e=>{log=e.target.checked;draw();};
 root.querySelector('.rb').onchange=e=>{rebase=e.target.checked;draw();};
 chips();draw();
}
document.querySelectorAll('.eqw:not(.pxw):not(.sigw)').forEach(w=>{try{initEq(w);}catch(e){console.error('equity chart',e);}});
// sortable tables: click a header to sort by that column
const num=t=>{const s=t.replace(/[$,%×\s]/g,'').replace('–','');const v=parseFloat(s);return isNaN(v)?null:v;};
document.querySelectorAll('.panel table').forEach(tbl=>{if(tbl.closest('.eqw'))return;const ths=tbl.querySelectorAll('tr:first-child th');if(!ths.length)return;
 tbl.classList.add('sortable');ths.forEach((th,ci)=>th.addEventListener('click',()=>{const rows=[...tbl.querySelectorAll('tr')].slice(1);
  const asc=!th.classList.contains('asc');ths.forEach(x=>x.classList.remove('asc','desc'));th.classList.add(asc?'asc':'desc');
  rows.sort((p,q)=>{const a=p.children[ci]?.textContent||'',b=q.children[ci]?.textContent||'',x=num(a),y=num(b);
   const c=(x!==null&&y!==null)?x-y:a.localeCompare(b);return asc?c:-c;});rows.forEach(r=>tbl.appendChild(r));}));});
})();
</script>
"""

_EQW_N = [0]


def eq_widget(title: str, strategies: dict, w: int = 900, h: int = 340, note: str = "") -> str:
    """Interactive equity chart + live results table (vanilla JS, data embedded as JSON).
    strategies: name -> dict with 'equity' (Series) and optional 'real_equity' (Series)."""
    _EQW_N[0] += 1
    names = list(strategies)
    idx = strategies[names[0]]["equity"].index
    for k in names[1:]:
        idx = idx.union(strategies[k]["equity"].index)
    def arr(s):
        if s is None:
            return None
        v = s.reindex(idx).ffill().bfill().to_numpy(float)
        return [None if not np.isfinite(x) else round(float(x), 2) for x in v]
    data = {"dates": [d.strftime("%Y-%m-%d") for d in idx], "start": START_CAPITAL, "w": w, "h": h,
            "series": [{"name": k, "color": _color(k, i), "eq": arr(strategies[k]["equity"]),
                        "real": arr(strategies[k].get("real_equity"))} for i, k in enumerate(names)]}
    js = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return (f"<div class='eqw' id='eqw{_EQW_N[0]}'><h4 style='margin:0 0 6px'>{html.escape(title)}</h4>"
            "<div class='ctl'><div class='grp'>"
            "<button data-v='eq' class='on'>Equity $</button><button data-v='real'>After inflation</button>"
            "<button data-v='ret'>Return %</button><button data-v='dd'>Drawdown</button></div>"
            "<div class='grp'>" + "".join(f"<button data-r='{r}'{' class=on' if r == 'ALL' else ''}>{r}</button>"
                                         for r in ("3M", "6M", "YTD", "1Y", "ALL")) + "</div>"
            "<label><input type='checkbox' class='lg'> log scale</label>"
            "<label><input type='checkbox' class='rb'> restart at $10,000 from visible start</label>"
            "<span class='range'></span></div>"
            "<div class='wrap'><svg></svg><div class='tip'></div></div>"
            "<div class='chips'></div><div class='hint'>Hover for values · drag across the chart to zoom · "
            "double-click the chart to reset · click a legend item to hide/show it · double-click one to show only it."
            "</div><h4 style='margin:12px 0 4px'>Results for the visible period <span class='stt' "
            "style='font-weight:400;color:var(--text-secondary)'></span></h4>"
            "<table><thead><tr><th style='text-align:left'>strategy</th><th>final</th><th>return</th><th>per year</th>"
            "<th>max drawdown</th><th>Sharpe</th><th>vs T-bills</th></tr></thead><tbody></tbody></table>"
            + (f"<p class='big-note'>{note}</p>" if note else "")
            + f"<script type='application/json'>{js}</script></div>")



PX_ALGOS = [  # (key in result dict, label, colour, has a predicted size of move)
    ("full_run", "memory model", "var(--series-1)", True),
    ("rl_run", "RL agent", "var(--series-7)", True),
    ("rli_run", "RL agent (MACD/RSI/momentum)", "var(--series-9)", True),
    ("rlm_run", "RL agent (momentum + memory model)", "var(--series-12)", True),
    ("rld_run", "RL mix, momentum-confirmed shorts", "var(--series-13)", False),
    ("ng_run", "model, every day", "var(--series-2)", True),
    ("knn_run", "kNN analog", "var(--series-5)", True),
    ("ar_run", "AR regression", "var(--series-6)", True),
    ("mr_run", "mean-reversion rule", "var(--series-3)", False),
    ("trend_run", "trend rule (200-day avg)", "var(--series-8)", False),
]

PX_JS = r"""
<script>
(function(){
const f$=v=>Math.round(v).toLocaleString('en-US');
function nice(lo,hi,n){if(!(hi>lo))hi=lo+1;let st=Math.pow(10,Math.floor(Math.log10((hi-lo)/n)));
 for(const m of[1,2,2.5,5,10]){if((hi-lo)/(st*m)<=n){st*=m;break;}}const o=[];for(let v=Math.ceil(lo/st)*st;v<=hi+1e-9;v+=st)o.push(v);return o;}
function initPx(root){
 const D=JSON.parse(root.querySelector('script[type="application/json"]').textContent);
 const T=D.dates.map(s=>Date.parse(s+'T00:00:00Z')),N=T.length,C=D.close,A=D.algos.map(a=>Object.assign({},a));
 const W=900,H=360,L=66,R=14,TP=12,B=30,pw=W-L-R,ph=H-TP-B,NS='http://www.w3.org/2000/svg';
 const svg=root.querySelector('svg'),tip=root.querySelector('.tip');svg.setAttribute('viewBox',`0 0 ${W} ${H}`);
 const el=(t,a,p)=>{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);(p||svg).appendChild(e);return e;};
 let hi=N-1,lo=0;const setRange=r=>{const end=new Date(T[N-1]);let from=-Infinity;
  if(r!=='ALL'){const m={'1M':1,'3M':3,'6M':6,'1Y':12}[r];from=Date.UTC(end.getUTCFullYear(),end.getUTCMonth()-m,end.getUTCDate());}
  lo=0;hi=N-1;while(lo<hi-1&&T[lo]<from)lo++;root.querySelectorAll('[data-r]').forEach(b=>b.classList.toggle('on',b.dataset.r===r));};
 setRange('6M');
 // marker at the TARGET day: position j receives forecasts made at j-h
 const H_=D.h;
 function mk(a,j){const t=j-H_;if(t<0)return null;const d=a.fc[t];if(!d)return null;
  const y=(a.size&&a.pc[t]!=null)?a.pc[t]:C[j];return{d,y,hit:a.hit[t],made:t,pc:a.pc[t]};}
 let X,Y,hov,sel,drag=null;
 function draw(){svg.innerHTML='';let mn=1e18,mx=-1e18;
  for(let j=lo;j<=hi;j++){mn=Math.min(mn,C[j]);mx=Math.max(mx,C[j]);A.forEach(a=>{if(!a.on)return;const m=mk(a,j);if(m){mn=Math.min(mn,m.y);mx=Math.max(mx,m.y);}});}
  const pad=(mx-mn)*.06||1;const a0=mn-pad,b0=mx+pad;Y=v=>TP+ph-(v-a0)/(b0-a0)*ph;X=j=>L+(j-lo)/Math.max(hi-lo,1)*pw;
  nice(a0,b0,5).forEach(v=>{el('line',{x1:L,x2:L+pw,y1:Y(v),y2:Y(v),stroke:'var(--grid)'});const t=el('text',{x:L-6,y:Y(v)+3.5,'text-anchor':'end'});t.textContent=f$(v);});
  const span=(T[hi]-T[lo])/864e5,d0=new Date(T[lo]),d1=new Date(T[hi]);let d=new Date(Date.UTC(d0.getUTCFullYear(),d0.getUTCMonth()+1,1));
  const step=span>900?12:span>400?3:span>150?2:1;while(d<=d1){let j=lo;while(j<hi&&T[j]<d.getTime())j++;const x=X(j);
   if(x>L+10&&x<L+pw-10){const t=el('text',{x:x,y:TP+ph+18,'text-anchor':'middle'});t.textContent=step>=12?String(d.getUTCFullYear()):d.toLocaleDateString('en-US',{month:'short',year:'2-digit',timeZone:'UTC'});}
   d=new Date(Date.UTC(d.getUTCFullYear(),d.getUTCMonth()+step,1));}
  let p='';const st=Math.max(1,Math.floor((hi-lo)/(pw*1.5)));for(let j=lo;j<=hi;j+=st)p+=(j===lo?'M':'L')+X(j).toFixed(1)+','+Y(C[j]).toFixed(1);
  el('path',{d:p,fill:'none',stroke:'var(--text-secondary)','stroke-width':1.6,'stroke-opacity':.85});
  const sz=(hi-lo)>400?3.2:(hi-lo)>150?4.2:5.4;
  A.forEach(a=>{if(!a.on)return;for(let j=lo;j<=hi;j++){const m=mk(a,j);if(!m)continue;const x=X(j),y=Y(m.y),s=sz;
   const pts=m.d>0?`${x},${y-s} ${x-s},${y+s*.8} ${x+s},${y+s*.8}`:`${x},${y+s} ${x-s},${y-s*.8} ${x+s},${y-s*.8}`;
   const g=el('polygon',{points:pts,'stroke-width':1.3});g.style.stroke=a.color;g.style.fill=m.hit===1?a.color:'var(--surface-2)';}});
  hov=el('g',{});sel=el('rect',{y:TP,height:ph,fill:'var(--series-1)','fill-opacity':.12,width:0});
  const ov=el('rect',{x:L,y:TP,width:pw,height:ph,fill:'transparent',style:'cursor:crosshair'});bind(ov);
  root.querySelector('.range').textContent=new Date(T[lo]).toISOString().slice(0,10)+' → '+new Date(T[hi]).toISOString().slice(0,10);
  stats();}
 function at(ev){const r=svg.getBoundingClientRect(),x=(ev.clientX-r.left)/r.width*W;return[Math.max(lo,Math.min(hi,Math.round(lo+(x-L)/pw*(hi-lo)))),x];}
 function bind(ov){ov.addEventListener('pointerdown',ev=>{const[j,x]=at(ev);drag={j0:j,x0:x};ov.setPointerCapture(ev.pointerId);});
  ov.addEventListener('pointermove',ev=>{const[j,x]=at(ev);if(drag){const a=Math.min(drag.x0,x),b=Math.max(drag.x0,x);sel.setAttribute('x',Math.max(L,a));sel.setAttribute('width',Math.min(L+pw,b)-Math.max(L,a));}showTip(j,ev);});
  ov.addEventListener('pointerup',ev=>{const[j]=at(ev);if(drag&&Math.abs(j-drag.j0)>=3){lo=Math.min(j,drag.j0);hi=Math.max(j,drag.j0);root.querySelectorAll('[data-r]').forEach(b=>b.classList.remove('on'));drag=null;draw();}else{drag=null;sel.setAttribute('width',0);}});
  ov.addEventListener('pointerleave',()=>{if(!drag){tip.style.display='none';hov.innerHTML='';}});
  ov.addEventListener('dblclick',()=>{setRange('ALL');draw();});}
 function showTip(j,ev){hov.innerHTML='';const x=X(j);el('line',{x1:x,x2:x,y1:TP,y2:TP+ph,stroke:'var(--text-secondary)','stroke-width':.8},hov);
  el('circle',{cx:x,cy:Y(C[j]),r:3.5,fill:'var(--text-primary)'},hov);
  let h='<b>'+new Date(T[j]).toLocaleDateString('en-US',{year:'numeric',month:'short',day:'numeric',timeZone:'UTC'})+' · actual close '+f$(C[j])+'</b>';
  const rows=A.filter(a=>a.on).map(a=>{const m=mk(a,j);if(!m)return `<div><span><i style="background:${a.color}"></i>${a.name}</span><span style="opacity:.6">no forecast</span></div>`;
   return `<div><span><i style="background:${a.color}"></i>${a.name}</span><span>${m.d>0?'▲ up':'▼ down'}${a.size&&m.pc!=null?' → '+f$(m.pc):''} ${m.hit===1?'✓':m.hit===0?'✗':''}</span></div>`;});
  tip.innerHTML=h+rows.join('')+`<div style="opacity:.7;margin-top:3px"><span>forecast made at the close of</span><span>${j-H_>=0?new Date(T[j-H_]).toISOString().slice(0,10):'–'}</span></div>`;
  tip.style.display='block';const wr=root.querySelector('.wrap').getBoundingClientRect(),r=svg.getBoundingClientRect();
  let left=(x/W)*r.width+14;if(left+tip.offsetWidth>wr.width)left=(x/W)*r.width-tip.offsetWidth-14;
  tip.style.left=Math.max(0,left)+'px';tip.style.top=Math.max(0,ev.clientY-wr.top-tip.offsetHeight/2)+'px';}
 function stats(){const days=hi-lo+1;const rows=A.map(a=>{let n=0,h=0,up=0,e=0,en=0,ne=0;
   for(let j=lo;j<=hi;j++){const m=mk(a,j);if(!m)continue;n++;if(m.hit===1)h++;const t=j-H_;if(C[j]>C[t])up++;
    if(a.size&&m.pc!=null){e+=Math.abs(m.pc-C[j])/C[j];ne+=Math.abs(C[t]-C[j])/C[j];en++;}}
   return{a,n,cov:n/days,hit:n?h/n:NaN,up:n?up/n:NaN,err:en?e/en:NaN,naive:en?ne/en:NaN};});
  const p=v=>isFinite(v)?(v*100).toFixed(1)+'%':'–',p2=v=>isFinite(v)?(v*100).toFixed(2)+'%':'–';
  root.querySelector('tbody').innerHTML=rows.map(o=>`<tr style="opacity:${o.a.on?1:.5}"><td style="text-align:left"><i style="background:${o.a.color}"></i>${o.a.name}${o.a.size?'':' <span style="opacity:.6">(direction only)</span>'}</td><td>${o.n}</td><td>${p(o.cov)}</td><td><b>${p(o.hit)}</b></td><td>${p(o.up)}</td><td>${isFinite(o.hit)&&isFinite(o.up)?((o.hit-o.up)*100>=0?'+':'')+((o.hit-o.up)*100).toFixed(1)+' pts':'–'}</td><td>${p2(o.err)}</td><td>${p2(o.naive)}</td></tr>`).join('');}
 function chips(){const c=root.querySelector('.chips');c.innerHTML='';A.forEach((a,k)=>{const b=document.createElement('button');
  b.innerHTML=`<i style="background:${a.color}"></i>${a.name}`;if(!a.on)b.classList.add('off');
  b.onclick=()=>{a.on=!a.on;chips();draw();};b.ondblclick=e=>{e.preventDefault();A.forEach((x,i)=>x.on=i===k);chips();draw();};c.appendChild(b);});}
 root.querySelectorAll('[data-r]').forEach(b=>b.onclick=()=>{setRange(b.dataset.r);draw();});
 root.querySelector('.all').onclick=()=>{A.forEach(a=>a.on=true);chips();draw();};
 chips();draw();}
document.querySelectorAll('.pxw').forEach(w=>{try{initPx(w);}catch(e){console.error('price chart',e);}});
})();
</script>
"""


def px_widget(r: dict, h: int, asset: str) -> str:
    """Interactive price chart: actual close + every algorithm's forecasts (▲/▼ at the predicted close,
    filled = right, hollow = wrong) with a live per-algorithm scorecard for the visible period."""
    _EQW_N[0] += 1
    P = r["report_period"]
    close = r["close"]
    lr = np.log(close).diff()
    sig = np.sqrt(lr.pow(2).ewm(alpha=1 - r["config"]["lam_fast"], adjust=False).mean())
    ev_idx = period(r["full_run"], P).index
    i0 = close.index.get_loc(ev_idx[0]); i1 = min(close.index.get_loc(ev_idx[-1]) + h, len(close) - 1)
    idx = close.index[i0:i1 + 1]
    c = close.iloc[i0:i1 + 1].to_numpy(float)
    algos = []
    for key, label, color, has_size in PX_ALGOS:
        run = r.get(key)
        if run is None:
            continue
        run = run.reindex(idx)
        acc = run["accepted"].fillna(False).to_numpy(bool)
        sgn = run["pred_sign"].fillna(0).to_numpy(float)
        fc = np.where(acc, np.sign(sgn), 0).astype(int)
        pm = run["pred_mean"].to_numpy(float) if "pred_mean" in run else np.full(len(idx), np.nan)
        pc = c * np.exp(pm * sig.reindex(idx).to_numpy(float) * math.sqrt(h))
        hit = np.full(len(idx), None, dtype=object)
        for t in range(len(idx) - h):
            if fc[t] != 0:
                hit[t] = int((c[t + h] - c[t]) * fc[t] > 0)
        fc[len(idx) - h:] = 0                                         # outcome not inside the window
        algos.append({"name": label, "color": color, "size": bool(has_size),
                      "on": label in ("memory model", "RL agent (momentum + memory model)"),
                      "fc": fc.tolist(), "pc": [None if not (has_size and f and np.isfinite(v)) else round(float(v), 2)
                                                for f, v in zip(fc, pc)],
                      "hit": hit.tolist()})
    data = {"dates": [d.strftime("%Y-%m-%d") for d in idx], "close": [round(float(v), 2) for v in c], "h": h,
            "algos": algos}
    js = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    days = "day" if h == 1 else f"{h} days"
    return (f"<div class='eqw pxw'><h4 style='margin:0 0 6px'>{html.escape(asset)}: actual close vs every "
            f"algorithm's forecast for the next {days} (interactive)</h4><div class='ctl'><div class='grp'>"
            + "".join(f"<button data-r='{x}'>{x}</button>" for x in ("1M", "3M", "6M", "1Y", "ALL"))
            + "</div><button class='all' style='border:1px solid var(--grid);border-radius:6px'>show all algorithms"
            "</button><span class='range'></span></div><div class='wrap'><svg></svg><div class='tip'></div></div>"
            "<div class='chips'></div><div class='hint'>▲ forecast up · ▼ forecast down · <b>filled = right, hollow "
            "= wrong</b>. Each marker sits on the day being forecast, at the predicted close; for direction-only "
            "rules it sits on the actual close. Hover for details · drag to zoom · double-click to see everything · "
            "click a legend item to show/hide it · double-click one to show only it.</div>"
            "<h4 style='margin:12px 0 4px'>Scorecard for the visible period</h4><table><thead><tr>"
            "<th style='text-align:left'>algorithm</th><th>forecasts</th><th>% of days</th><th>right</th>"
            "<th>up-rate on those days</th><th>edge</th><th>price error</th><th>'no change' error</th></tr></thead>"
            f"<tbody></tbody></table><script type='application/json'>{js}</script></div>")



SIG_JS = r"""
<script>
(function(){
const f$=v=>(Math.round(v)||0).toLocaleString('en-US'),pc=v=>(v>=0?'+':'')+(v*100).toFixed(2)+'%';
function nice(lo,hi,n){if(!(hi>lo))hi=lo+1;let st=Math.pow(10,Math.floor(Math.log10((hi-lo)/n)));
 for(const m of[1,2,2.5,5,10]){if((hi-lo)/(st*m)<=n){st*=m;break;}}const o=[];for(let v=Math.ceil(lo/st)*st;v<=hi+1e-9;v+=st)o.push(v);return o;}
function initSig(root){
 const D=JSON.parse(root.querySelector('script[type="application/json"]').textContent);
 const T=D.dates.map(s=>Date.parse(s+'T00:00:00Z')),N=T.length,C=D.close,A=D.algos;
 const W=900,H=380,L=66,R=14,TP=12,B=30,pw=W-L-R,ph=H-TP-B,NS='http://www.w3.org/2000/svg';
 const svg=root.querySelector('svg'),tip=root.querySelector('.tip');svg.setAttribute('viewBox',`0 0 ${W} ${H}`);
 const el=(t,a,p)=>{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);(p||svg).appendChild(e);return e;};
 let cur=0,lo=0,hi=N-1;
 function setRange(r){const end=new Date(T[N-1]);let from=-Infinity;
  if(r!=='ALL'){const m={'1M':1,'3M':3,'6M':6,'1Y':12,'5Y':60}[r];from=Date.UTC(end.getUTCFullYear(),end.getUTCMonth()-m,end.getUTCDate());}
  lo=0;hi=N-1;while(lo<hi-1&&T[lo]<from)lo++;root.querySelectorAll('[data-r]').forEach(b=>b.classList.toggle('on',b.dataset.r===r));}
 setRange('6M');
 // trades from the position series: position held from close t to close t+1
 function trades(P){const out=[];let open=null;
  for(let t=0;t<N;t++){const p=P[t],prev=t?P[t-1]:0;
   if(p!==prev){if(open){open.x=t;open.xp=C[t];open.ret=open.d*(C[t]/open.ep-1);out.push(open);open=null;}
    if(p!==0)open={e:t,ep:C[t],d:p};}}
  if(open){open.x=N-1;open.xp=C[N-1];open.ret=open.d*(C[N-1]/open.ep-1);open.live=true;out.push(open);}return out;}
 let X,Y,hov,sel,drag=null,TR=[];
 function draw(){svg.innerHTML='';const a=A[cur],P=a.pos;TR=trades(P);
  let mn=1e18,mx=-1e18;for(let j=lo;j<=hi;j++){mn=Math.min(mn,C[j]);mx=Math.max(mx,C[j]);}
  const pad=(mx-mn)*.08||1,a0=mn-pad,b0=mx+pad;Y=v=>TP+ph-(v-a0)/(b0-a0)*ph;X=j=>L+(j-lo)/Math.max(hi-lo,1)*pw;
  const bw=pw/Math.max(hi-lo,1);
  // position shading
  let j=lo;while(j<=hi){const p=P[j];let k=j;while(k+1<=hi&&P[k+1]===p)k++;
   if(p!==0){const r=el('rect',{x:X(j),y:TP,width:Math.max((k-j+1)*bw,1),height:ph,'fill-opacity':.13});r.style.fill=p>0?'var(--series-7)':'var(--series-8)';}
   j=k+1;}
  nice(a0,b0,5).forEach(v=>{el('line',{x1:L,x2:L+pw,y1:Y(v),y2:Y(v),stroke:'var(--grid)'});const t=el('text',{x:L-6,y:Y(v)+3.5,'text-anchor':'end'});t.textContent=f$(v);});
  const span=(T[hi]-T[lo])/864e5,d0=new Date(T[lo]),d1=new Date(T[hi]),step=span>900?12:span>400?3:span>150?2:1;
  let d=new Date(Date.UTC(d0.getUTCFullYear(),d0.getUTCMonth()+1,1));
  while(d<=d1){let q=lo;while(q<hi&&T[q]<d.getTime())q++;const x=X(q);
   if(x>L+10&&x<L+pw-10){const t=el('text',{x:x,y:TP+ph+18,'text-anchor':'middle'});t.textContent=step>=12?String(d.getUTCFullYear()):d.toLocaleDateString('en-US',{month:'short',year:'2-digit',timeZone:'UTC'});}
   d=new Date(Date.UTC(d.getUTCFullYear(),d.getUTCMonth()+step,1));}
  let pth='';const st=Math.max(1,Math.floor((hi-lo)/(pw*1.5)));for(let q=lo;q<=hi;q+=st)pth+=(q===lo?'M':'L')+X(q).toFixed(1)+','+Y(C[q]).toFixed(1);
  const pl=el('path',{d:pth,fill:'none','stroke-width':1.8});pl.style.stroke='var(--series-1)';
  const s=(hi-lo)>400?4:(hi-lo)>150?5.5:7;
  for(let t=Math.max(lo,1);t<=hi;t++){const p=P[t],prev=P[t-1];if(p===prev)continue;const x=X(t),y=Y(C[t]);
   if(p>0){const g=el('polygon',{points:`${x},${y+3} ${x-s},${y+3+s*1.6} ${x+s},${y+3+s*1.6}`,stroke:'var(--surface-1)','stroke-width':1});g.style.fill='var(--series-7)';}
   else if(p<0){const g=el('polygon',{points:`${x},${y-3} ${x-s},${y-3-s*1.6} ${x+s},${y-3-s*1.6}`,stroke:'var(--surface-1)','stroke-width':1});g.style.fill='var(--series-8)';}
   else{const g=el('circle',{cx:x,cy:y,r:s*.55,stroke:'var(--surface-1)','stroke-width':1});g.style.fill='var(--text-secondary)';}}
  hov=el('g',{});sel=el('rect',{y:TP,height:ph,fill:'var(--series-1)','fill-opacity':.12,width:0});
  const ov=el('rect',{x:L,y:TP,width:pw,height:ph,fill:'transparent',style:'cursor:crosshair'});bind(ov);
  root.querySelector('.range').textContent=new Date(T[lo]).toISOString().slice(0,10)+' → '+new Date(T[hi]).toISOString().slice(0,10);
  table();}
 function at(ev){const r=svg.getBoundingClientRect(),x=(ev.clientX-r.left)/r.width*W;return[Math.max(lo,Math.min(hi,Math.round(lo+(x-L)/pw*(hi-lo)))),x];}
 function bind(ov){ov.addEventListener('pointerdown',ev=>{const[j,x]=at(ev);drag={j0:j,x0:x};ov.setPointerCapture(ev.pointerId);});
  ov.addEventListener('pointermove',ev=>{const[j,x]=at(ev);if(drag){const a=Math.min(drag.x0,x),b=Math.max(drag.x0,x);sel.setAttribute('x',Math.max(L,a));sel.setAttribute('width',Math.min(L+pw,b)-Math.max(L,a));}showTip(j,ev);});
  ov.addEventListener('pointerup',ev=>{const[j]=at(ev);if(drag&&Math.abs(j-drag.j0)>=3){lo=Math.min(j,drag.j0);hi=Math.max(j,drag.j0);root.querySelectorAll('[data-r]').forEach(b=>b.classList.remove('on'));drag=null;draw();}else{drag=null;sel.setAttribute('width',0);}});
  ov.addEventListener('pointerleave',()=>{if(!drag){tip.style.display='none';hov.innerHTML='';}});
  ov.addEventListener('dblclick',()=>{setRange('ALL');draw();});}
 function showTip(j,ev){hov.innerHTML='';const x=X(j),P=A[cur].pos;el('line',{x1:x,x2:x,y1:TP,y2:TP+ph,stroke:'var(--text-secondary)','stroke-width':.8},hov);
  el('circle',{cx:x,cy:Y(C[j]),r:3.5,fill:'var(--text-primary)'},hov);
  const p=P[j],prev=j?P[j-1]:0,sig=p===prev?'—':(p>0?'▲ BUY (go long)':p<0?'▼ SELL (go short)':'● EXIT to cash');
  const tr=TR.find(t=>t.e<=j&&j<t.x)||TR.find(t=>t.x===j);let trs='';
  if(tr){const r=tr.d*(C[j]/tr.ep-1);trs=`<div><span>${tr.d>0?'long':'short'} since ${new Date(T[tr.e]).toISOString().slice(0,10)} @ ${f$(tr.ep)}</span><span>${pc(r)}</span></div>`;}
  tip.innerHTML=`<b>${new Date(T[j]).toLocaleDateString('en-US',{year:'numeric',month:'short',day:'numeric',timeZone:'UTC'})} · close ${f$(C[j])}</b>`+
   `<div><span>signal today</span><span>${sig}</span></div><div><span>position held into next day</span><span>${p>0?'LONG':p<0?'SHORT':'cash'}</span></div>`+trs;
  tip.style.display='block';const wr=root.querySelector('.wrap').getBoundingClientRect(),r=svg.getBoundingClientRect();
  let left=(x/W)*r.width+14;if(left+tip.offsetWidth>wr.width)left=(x/W)*r.width-tip.offsetWidth-14;
  tip.style.left=Math.max(0,left)+'px';tip.style.top=Math.max(0,ev.clientY-wr.top-tip.offsetHeight/2)+'px';}
 function table(){const vis=TR.filter(t=>t.x>=lo&&t.e<=hi),P=A[cur].pos;
  const n=vis.length,w=vis.filter(t=>t.ret>0).length,avg=n?vis.reduce((s,t)=>s+t.ret,0)/n:0,tot=vis.reduce((s,t)=>s*(1+t.ret),1)-1;
  let inm=0;for(let j=lo;j<=hi;j++)if(P[j])inm++;
  root.querySelector('.sum').innerHTML=`<b>${n}</b> trades · winners <b>${n?(w/n*100).toFixed(0):0}%</b> · average trade <b>${pc(avg)}</b> · all trades compounded <b>${pc(tot)}</b> · in the market <b>${((inm/(hi-lo+1))*100).toFixed(0)}%</b> of days · buy and hold <b>${pc(C[hi]/C[lo]-1)}</b>`;
  root.querySelector('tbody').innerHTML=vis.slice().reverse().map(t=>`<tr><td style="text-align:left">${t.d>0?'<span style="color:var(--good)">▲ long</span>':'<span style="color:var(--bad)">▼ short</span>'}</td><td>${new Date(T[t.e]).toISOString().slice(0,10)}</td><td>${f$(t.ep)}</td><td>${new Date(T[t.x]).toISOString().slice(0,10)}${t.live?' (open)':''}</td><td>${f$(t.xp)}</td><td>${t.x-t.e}</td><td style="color:${t.ret>0?'var(--good)':t.ret<0?'var(--bad)':'var(--text-secondary)'}">${pc(t.ret)}</td></tr>`).join('')||'<tr><td colspan=7 style="text-align:left">No trades in this period.</td></tr>';}
 function chips(){const c=root.querySelector('.chips');c.innerHTML='';A.forEach((a,k)=>{const b=document.createElement('button');
  b.innerHTML=`<i style="background:${a.color}"></i>${a.name}`;if(k!==cur)b.classList.add('off');b.style.textDecoration='none';
  b.onclick=()=>{cur=k;chips();draw();};c.appendChild(b);});}
 root.querySelectorAll('[data-r]').forEach(b=>b.onclick=()=>{setRange(b.dataset.r);draw();});
 chips();draw();}
document.querySelectorAll('.sigw').forEach(w=>{try{initSig(w);}catch(e){console.error('signal chart',e);}});
})();
</script>
"""


def sig_widget(r: dict, h: int, asset: str) -> str:
    """Trading-signal chart: real price, buy/sell/exit markers, long/short shading, trade list."""
    _EQW_N[0] += 1
    P = r["report_period"]
    close = r["close"]
    ev_idx = period(r["full_run"], P).index
    valid_days = r["full_run"].index[r["full_run"]["valid"].fillna(False).astype(bool)]
    start = max(valid_days[0], pd.Timestamp("2003-08-01")) if len(valid_days) else ev_idx[0]
    i0 = close.index.get_loc(close.loc[start:].index[0]); i1 = close.index.get_loc(ev_idx[-1])
    idx = close.index[i0:i1 + 1]                        # full history, so rare signals (e.g. shorts) are visible
    algos = []
    for key, label, color, _ in PX_ALGOS:
        run = r.get(key)
        if run is None:
            continue
        rr = run.reindex(idx)
        rr["accepted"] = rr["accepted"].fillna(False).astype(bool)
        hold = 1 if key in ("trend_run", "rule_run", "rr_run", "v_cash_run", "v_grid_run") else h
        pos = signal_positions(rr, hold).astype(int)
        algos.append({"name": label, "color": color, "pos": pos.tolist()})
    data = {"dates": [d.strftime("%Y-%m-%d") for d in idx],
            "close": [round(float(v), 2) for v in close.iloc[i0:i1 + 1]], "algos": algos}
    js = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    hold_txt = "the next day" if h == 1 else f"the next {h} days (a newer forecast replaces it)"
    return (f"<div class='eqw sigw'><h4 style='margin:0 0 6px'>{html.escape(asset)}: trading signals on the real "
            f"price (interactive)</h4><div class='ctl'><div class='grp'>"
            + "".join(f"<button data-r='{x}'>{x}</button>" for x in ("1M", "3M", "6M", "1Y", "5Y", "ALL"))
            + "</div><span class='range'></span></div><div class='chips'></div>"
            "<div class='wrap'><svg></svg><div class='tip'></div></div>"
            "<div class='hint'><span style='color:var(--good)'>▲ buy</span> · <span style='color:var(--bad)'>▼ sell "
            "(short)</span> · ● exit to cash, at the close of the day the signal fired. Green shading = holding long, "
            f"red = holding short, none = cash. Each accepted forecast is held for {hold_txt}. The chart covers the full "
            "history since 2003: use 5Y / ALL or drag to zoom to find rare signals (shorts appear mostly in crashes "
            "such as 2008). Pick an algorithm above · hover for details · double-click for everything.</div>"
            "<p class='big-note sum' style='margin:8px 0 4px'></p>"
            "<div style='max-height:260px;overflow:auto'><table><thead><tr><th style='text-align:left'>trade</th>"
            "<th>entry date</th><th>entry price</th><th>exit date</th><th>exit price</th><th>days</th><th>return</th>"
            f"</tr></thead><tbody></tbody></table></div><script type='application/json'>{js}</script></div>")



DASH_JS = """
<script>
(function(){
  const tabs=[...document.querySelectorAll('.tabs button')], panels=[...document.querySelectorAll('.panel')];
  function show(id){tabs.forEach(t=>t.setAttribute('aria-selected',t.dataset.t===id));
    panels.forEach(p=>p.classList.toggle('on',p.id==='p-'+id)); history.replaceState(null,'','#'+id);}
  tabs.forEach(t=>t.addEventListener('click',()=>show(t.dataset.t)));
  document.querySelectorAll('[data-go]').forEach(a=>a.addEventListener('click',e=>{e.preventDefault();show(a.dataset.go);scrollTo(0,0);}));
  const h=location.hash.slice(1); show(panels.some(p=>p.id==='p-'+h)?h:panels[0].id.slice(2)); scrollTo(0,0);
})();
</script>
"""


def _kpi(label: str, value: str, sub: str = "") -> str:
    return (f"<div class='kpi'><div class='lab'>{html.escape(label)}</div><div class='val'>{value}</div>"
            f"<div class='sub'>{sub}</div></div>")


def _verdict(hit, base, ci_lo) -> tuple[str, str]:
    """Badge for 'does the model beat the simple benchmark?' (icon + label, never colour alone)."""
    if hit is None or (isinstance(hit, float) and math.isnan(hit)):
        return "b-warn", "⚠ Not enough data"
    if hit > base and ci_lo > 0:
        return "b-good", "✓ Beats the benchmark"
    if hit > base:
        return "b-warn", "≈ Slightly better, not proven"
    return "b-bad", "✗ Does not beat the benchmark"


def _asset_summary(r: dict, h: int) -> dict:
    P = r["report_period"]
    t = r["tables"][P].set_index("model")
    f, al = t.loc["full"], t.loc["always long"]
    ng = t.loc["no_gating"]
    b = r["bootstrap"]
    return {"hit": f.get("hit_rate", np.nan), "cov": f.get("coverage", np.nan), "n": f.get("n_accepted", 0),
            "base": al.get("hit_rate", np.nan), "every": ng.get("hit_rate", np.nan),
            "ci": b["hit_rate"], "ci50_lo": b["hit_minus_50"]["lo"],
            "edge_lo": b["hit_rate"]["lo"] - al.get("hit_rate", np.nan)}


def _asset_panel(pid: str, title: str, r: dict, h: int, asset: str, period_label: str, extra_note: str = "") -> str:
    P = r["report_period"]
    S = _asset_summary(r, h)
    parts = _pva_parts(r, h, P, asset)
    cls, lab = _verdict(S["hit"], S["base"], S["edge_lo"])
    pc = lambda v: "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v * 100:.1f}%"  # noqa
    days = "day" if h == 1 else f"{h} days"
    o = [f"<section class='panel' id='p-{pid}'>",
         f"<div class='verdict'><span class='badge {cls}'>{lab}</span><p style='margin:8px 0 0'>"
         f"<b>{html.escape(title)}</b> ({period_label}). The model forecast the direction of the next {days} on "
         f"<b>{pc(S['cov'])}</b> of trading days and was right <b>{pc(S['hit'])}</b> of the time. Always guessing "
         f"\"up\" was right <b>{pc(S['base'])}</b> of the time. {extra_note}</p></div>",
         "<div class='kpis'>",
         _kpi("Right on the days it predicted", pc(S["hit"]),
              f"95% range {pc(S['ci']['lo'])} – {pc(S['ci']['hi'])}"),
         _kpi("Days it chose to predict", pc(S["cov"]), f"{int(S['n'] or 0):,} forecasts; abstained on the rest"),
         _kpi("Benchmark: always guess \"up\"", pc(S["base"]), "the bar to beat in a rising market"),
         _kpi("Same model, predicting every day", pc(S["every"]), "shows what the gate adds")]
    fs = futures_suite(r, h, asset)
    st = fs["strategies"]
    o.append(_kpi("$10,000 trading the model", f"${st['model long/short']['final']:,.0f}",
                  f"long only ${st['model long only']['final']:,.0f} · buy-and-hold "
                  f"${st['buy and hold']['final']:,.0f}"))
    o.append("</div>")
    if parts.get("n_acc", 0) == 0:
        o.append("<p class='note'>The model accepted no forecasts in this period.</p></section>")
        return "\n".join(o)
    keep = ("model long/short", "RL agent (momentum + memory model)", "RL agent", "RL agent (MACD/RSI/momentum)", "RL on your rule", "trend rule (200-day avg)", "buy and hold",
            "US bonds, buy and hold (IEF)", "T-bills, cash (risk-free)")
    eqw = eq_widget(f"$10,000 account: {fs['spec']['contract'].split(' (')[0]} futures (interactive)",
                    {k: v for k, v in fs["strategies"].items() if k in keep},
                    note="Whole micro contracts, costs included. All strategies and the full table are in the "
                         "<a href='#futures' data-go='futures'>Futures $10,000</a> tab.")
    o.append(f"<div class='card' style='margin-bottom:18px'>{px_widget(r, h, asset)}<p class='big-note'>Predicted "
             "and actual prices always look close, because tomorrow's price is near today's. Judge each algorithm "
             "by whether its triangles are filled (right) or hollow (wrong), and by its edge over the up-rate.</p></div>")
    o.append(f"<div class='card' style='margin-bottom:18px'>{sig_widget(r, h, asset)}</div>")
    o.append(f"<div class='card' style='margin-bottom:18px'>{eqw}</div>")
    o.append("<div class='grid2'><div class='card'>" + parts["scatter"] + "<p class='big-note'>Top-right and "
             "bottom-left (blue) = direction right. A useful model puts most dots there.</p></div>"
             "<div class='card'><h4>Direction scorecard</h4>" + parts["conf"]
             + f"<p class='big-note'>Average price error of the predicted close: <b>{parts['err_model'] * 100:.2f}%</b>. "
             f"A plain 'no change' guess: {parts['err_naive'] * 100:.2f}%.</p>")
    t = r["tables"][P].set_index("model")
    comp = [m for m in ("full", "RL agent (momentum + memory model)", "RL agent", "RL agent (MACD/RSI/momentum)", "no_gating", "mean reversion rule", "trend rule", "kNN analog",
                        "AR direct", "always long")
            if m in t.index]
    labels = {"full": "model", "RL agent (momentum + memory model)": "RL mix", "RL agent": "RL", "RL agent (MACD/RSI/momentum)": "RL ind.", "no_gating": "every day", "mean reversion rule": "mean rev.",
              "trend rule": "trend",
              "kNN analog": "kNN", "AR direct": "AR",
              "always long": "always up"}
    o.append(svg_bars([labels[m] for m in comp], {"hit rate": [t.loc[m, "hit_rate"] for m in comp]},
                      "Hit rate vs simple alternatives", hgt=220, yfmt=lambda v: f"{v * 100:.0f}%",
                      ref=0.5, ylim=(0.4, 0.7)) + "</div></div>")
    o.append("<div class='grid2'><div class='card'>" + parts["moves"] + "</div><div class='card'>")
    reg = r.get("regimes")
    if reg is not None:
        o.append(svg_bars(list(reg["regime"].astype(str)), {"days predicted": list(reg["coverage"]),
                                                             "right": list(reg["hit_rate"])},
                          "By market volatility", yfmt=lambda v: f"{v * 100:.0f}%", ylim=(0, 1), ref=0.5))
    o.append("<p class='big-note'>Calm / normal / stormy = thirds of volatility relative to the last 3 years. The "
             "model forecasts least in stormy markets, where past patterns are least familiar.</p></div></div>")
    o.append(_asset_details(r, h))
    o.append("</section>")
    return "\n".join(o)


def _equity_chart(fs: dict, title: str, only: tuple | None = None) -> str:
    st = {k: v for k, v in fs["strategies"].items() if only is None or k in only}
    vals = np.concatenate([v["equity"].to_numpy() for v in st.values()])
    logy = vals.max() / max(vals.min(), 1) > 4
    return svg_lines({k: (list(v["equity"].index), v["equity"].to_numpy()) for k, v in st.items()},
                     title + (" (log scale)" if logy else ""), xdates=True, logy=logy,
                     yfmt=lambda v: f"${v / 1000:,.0f}k" if v >= 10000 else f"${v:,.0f}")


def _real_equity_chart(fs: dict, title: str) -> str:
    st = {k: v for k, v in fs["strategies"].items() if "real_equity" in v}
    if not st:
        return "<p class='note'>No inflation data (macro/us_cpi_monthly.csv) found.</p>"
    vals = np.concatenate([v["real_equity"].to_numpy() for v in st.values()])
    logy = vals.max() / max(vals.min(), 1) > 4
    return svg_lines({k: (list(v["real_equity"].index), v["real_equity"].to_numpy()) for k, v in st.items()},
                     title + (" (log scale)" if logy else ""), xdates=True, logy=logy, ref=None if logy else START_CAPITAL,
                     yfmt=lambda v: f"${v / 1000:,.0f}k" if v >= 10000 else f"${v:,.0f}")


def _drawdown_chart(fs: dict, title: str) -> str:
    st = fs["strategies"]
    return svg_lines({k: (list(v["drawdown"].index), v["drawdown"].to_numpy() * 100) for k, v in st.items()},
                     title, xdates=True, yfmt=lambda v: f"{v:.0f}%", ylim=(min(-5, min(
                         v["max_dd"] for v in st.values()) * 100 * 1.08), 2))


def _macro_card(fs: dict) -> str:
    st = fs["strategies"]
    pc = lambda v: "–" if v is None else f"{v * 100:+.1f}%"  # noqa: E731
    o = ["<h4>Inflation and the time value of money</h4><div class='kpis' style='grid-template-columns:1fr 1fr'>",
         _kpi("Prices rose (US CPI)", pc(fs.get("inflation")), "$10,000 at the start = "
              + (f"${START_CAPITAL * (1 + fs['inflation']):,.0f} at the end" if fs.get("inflation") is not None
                 else "–")),
         _kpi("T-bills earned", pc(fs.get("tbill_growth")), "risk-free: the minimum a strategy must beat")]
    b = st.get("US bonds, buy and hold (IEF)")
    if b:
        o.append(_kpi("US bonds (IEF) returned", pc(b["total_return"]),
                      "after inflation " + pc(b.get("real_return"))))
    bh = st.get("buy and hold")
    if bh and "real_return" in bh:
        o.append(_kpi("Buy and hold, after inflation", pc(bh["real_return"]), f"nominal {pc(bh['total_return'])}"))
    o.append("</div><p class='big-note'>A strategy only creates value if it beats T-bills: cash that earns "
             "interest at no risk. It only keeps its buying power if it also beats inflation.</p>")
    return "".join(o)


# ======================================================================================
# Market regimes (sideways / uptrend / downtrend), Grid strategy, RL strategy selector, portfolio
# ======================================================================================
REGIME_WINDOW = 50            # efficiency ratio and trend direction look back 50 days
REGIME_ER_SIDEWAYS = 0.15     # ER below this = sideways (a trendless random walk scores ~0.14)
REGIME_ER_STRONG = 0.30       # ER above this = strong trend
GRID_CENTER = 20              # grid is centred on the 20-day average
GRID_STEP_SIGMA = 1.0         # one grid level = 1 daily σ of price
GRID_LEVELS = 4               # full position after 4 levels
REGIME_ACTIONS = ("buy", "sell", "grid", "cash")
USER_RULE = {"sideways": "grid", "uptrend": "buy", "downtrend": "sell"}
RULE_VARIANTS = {"your rule, downtrend → cash": {"sideways": "grid", "uptrend": "buy", "downtrend": "cash"},
                 "your rule, downtrend → grid": {"sideways": "grid", "uptrend": "buy", "downtrend": "grid"}}
PORTFOLIO_COST_BP = 2.0       # cost per unit of notional traded


def regime_frame(close: pd.Series, cfg: Config) -> pd.DataFrame:
    """Causal regime labels. Efficiency ratio ER = |net 50-day change| / sum of |daily changes|:
    ~0 choppy, ~1 a straight line. Sideways if ER < 0.15, else uptrend/downtrend by the 50-day direction.
    Also: trend strength bucket, volatility bucket, the Grid position, and the forward return y (σ units)."""
    n = REGIME_WINDOW
    er = (close - close.shift(n)).abs() / close.diff().abs().rolling(n).sum()
    direction = np.sign(np.log(close / close.shift(n)))
    regime = np.where(er < REGIME_ER_SIDEWAYS, "sideways", np.where(direction > 0, "uptrend", "downtrend"))
    strength = np.where(er < REGIME_ER_SIDEWAYS, "weak", np.where(er < REGIME_ER_STRONG, "moderate", "strong"))
    r = np.log(close).diff()
    sig = np.sqrt(r.pow(2).ewm(alpha=1 - cfg.lam_fast, adjust=False).mean())
    vp = sig.rolling(cfg.vol_rank_window, min_periods=252).rank(pct=True)
    vol = np.select([vp < 1 / 3, vp < 2 / 3], ["calm", "normal"], "stormy")
    center = close.rolling(GRID_CENTER).mean()
    level = ((close - center) / (GRID_STEP_SIGMA * sig * close)).round().clip(-GRID_LEVELS, GRID_LEVELS)
    grid = -level / GRID_LEVELS                      # below the centre -> long, above -> short
    df = pd.DataFrame({"close": close, "er": er, "regime": regime, "strength": strength, "vol": vol,
                       "grid_pos": grid, "sig": sig, "vol_pct": vp}, index=close.index)
    df["dir"] = np.where(direction > 0, "up", "down")
    df["state"] = df["dir"] + " · " + df["strength"] + " · " + df["vol"]
    df["fwd_ret"] = np.exp(r.shift(-1)) - 1          # next-day simple return
    df["y"] = r.shift(-1) / sig                      # next-day move in σ units (RL reward scale)
    df["valid"] = er.notna() & vp.notna() & center.notna() & sig.gt(0)
    return df


def run_regime_agents(close: pd.Series, cfg: Config, snapshot_date=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two strategy selectors that each day pick Buy (+1), Sell (−1), Grid (grid position) or Cash (0):
    * 'your rule': sideways → Grid, uptrend → Buy, downtrend → Sell (fixed).
    * 'RL agent':  contextual bandit over 18 states (direction × trend strength × volatility). For every
      state it learns the reward of each strategy (Buy: y, Sell: −y, Grid: grid_pos·y, minus costs) from
      every day once the outcome is known, and picks the strategy with the highest lower confidence bound
      if that bound is above 0 (beats cash); otherwise Cash. It is never told the regime rule."""
    df = regime_frame(close, cfg)
    codes, names = pd.factorize(df["state"])
    k, A = len(names), 3                              # learned actions: buy, sell, grid
    w = np.zeros(k); s1 = np.zeros((k, A)); s2 = np.zeros((k, A))
    d, n0, z, c = cfg.rl_decay, cfg.rl_prior_n, cfg.rl_confidence_z, cfg.rl_cost
    y = df["y"].to_numpy(); g = df["grid_pos"].fillna(0).to_numpy(); valid = df["valid"].to_numpy()
    n = len(df)
    rl_act = np.array(["cash"] * n, dtype=object)
    snap = None
    snap_ts = pd.Timestamp(snapshot_date) if snapshot_date is not None else None

    def lcb(j):
        m = s1[j] / (w[j] + n0)
        var = (s2[j] + n0 * 1.0) / (w[j] + n0) - m * m
        se = np.sqrt(np.maximum(var, 1e-6) / (w[j] + n0))
        return m, m - z * se

    for t in range(n):
        s_ = t - 1                                    # outcome of day t-1 is known at the close of day t
        if s_ >= 0 and valid[s_] and not np.isnan(y[s_]):
            j = codes[s_]
            rw = np.array([y[s_] - c, -y[s_] - c, g[s_] * y[s_] - c * abs(g[s_])])
            w[j] = d * w[j] + 1; s1[j] = d * s1[j] + rw; s2[j] = d * s2[j] + rw ** 2
        if snap_ts is not None and snap is None and df.index[t] > snap_ts:
            snap = (w.copy(), s1.copy(), s2.copy())
        if not valid[t]:
            continue
        m, lo = lcb(codes[t])
        best = int(np.argmax(lo))
        rl_act[t] = REGIME_ACTIONS[best] if lo[best] > 0 else "cash"
    df["rl_action"] = rl_act
    df["rule_action"] = np.where(df["valid"], df["regime"].map(USER_RULE), "cash")

    # --- RL on your rule: your rule is the default; override only with strong paired evidence ---
    rstate = (df["regime"] + " · " + df["vol"]).to_numpy()
    rcodes, rnames = pd.factorize(pd.Series(rstate))
    kr = len(rnames)
    acts = list(REGIME_ACTIONS)                        # buy, sell, grid, cash
    wr = np.zeros(kr); d1 = np.zeros((kr, 4)); d2 = np.zeros((kr, 4)); r1 = np.zeros((kr, 4))
    zr = cfg.rule_override_z
    default_of = np.array([acts.index(USER_RULE[nm.split(" · ")[0]]) for nm in rnames])
    rr_act = np.array(["cash"] * n, dtype=object)
    rr_why = np.array([""] * n, dtype=object)
    rsnap = None

    def rule_decision(j):
        de = default_of[j]
        md = d1[j] / (wr[j] + n0)                                   # mean advantage over your rule's choice
        vd = (d2[j] + n0 * 1.0) / (wr[j] + n0) - md * md
        sd = np.sqrt(np.maximum(vd, 1e-6) / (wr[j] + n0))
        lo = md - zr * sd; lo[de] = -np.inf
        best = int(np.argmax(lo))
        if lo[best] > 0:
            return acts[best], f"override: {acts[best]} beat {acts[de]}"
        return acts[de], "your rule"

    for t in range(n):
        s_ = t - 1
        if s_ >= 0 and valid[s_] and not np.isnan(y[s_]):
            j = rcodes[s_]
            rw4 = np.array([y[s_] - c, -y[s_] - c, g[s_] * y[s_] - c * abs(g[s_]), 0.0])
            diff = rw4 - rw4[default_of[j]]
            wr[j] = d * wr[j] + 1; d1[j] = d * d1[j] + diff; d2[j] = d * d2[j] + diff ** 2
            r1[j] = d * r1[j] + rw4
        if snap_ts is not None and rsnap is None and df.index[t] > snap_ts:
            rsnap = (wr.copy(), d1.copy(), d2.copy(), r1.copy())
        if not valid[t]:
            continue
        rr_act[t], rr_why[t] = rule_decision(rcodes[t])
    df["rr_action"] = rr_act
    df["rr_why"] = rr_why
    if rsnap is not None:
        wr, d1, d2, r1 = rsnap
    rrows = []
    for j, nm in enumerate(rnames):
        act, why = rule_decision(j)
        de = acts[default_of[j]]
        rrows.append({"situation": nm, "your rule": de, "experience (days)": int(round(wr[j])),
                      **{f"avg reward {a}": r1[j][i] / max(wr[j], 1e-9) for i, a in enumerate(acts[:3])},
                      "RL on your rule does": act, "kept or overridden": "kept" if act == de else "OVERRIDDEN"})
    df.attrs["rr_policy"] = pd.DataFrame(rrows).sort_values("experience (days)", ascending=False)
    pos_of = lambda a: np.select([a == "buy", a == "sell", a == "grid"], [1.0, -1.0, g], 0.0)  # noqa: E731
    df["rl_pos"] = pos_of(df["rl_action"].to_numpy())
    df["rule_pos"] = pos_of(df["rule_action"].to_numpy())
    df["rr_pos"] = pos_of(df["rr_action"].to_numpy())
    for vname, vrule in RULE_VARIANTS.items():
        va = np.where(df["valid"], df["regime"].map(vrule), "cash")
        df["pos::" + vname] = pos_of(va)
    if snap is not None:
        w, s1, s2 = snap
    rows = []
    for j, nm in enumerate(names):
        m, lo = lcb(j)
        best = int(np.argmax(lo))
        rows.append({"state": nm, "experience (days)": int(round(w[j])),
                     "avg reward buy": m[0], "avg reward sell": m[1], "avg reward grid": m[2],
                     "RL picks": REGIME_ACTIONS[best] if lo[best] > 0 else "cash"})
    pol = pd.DataFrame(rows).sort_values("experience (days)", ascending=False)
    return df, pol


def strategy_equity(pos: pd.Series, fwd_ret: pd.Series, start: float = START_CAPITAL) -> pd.Series:
    """1x-notional daily account: return = position × next-day return − cost × |change in position|."""
    p = pos.fillna(0).to_numpy(); r = fwd_ret.fillna(0).to_numpy()
    turn = np.abs(np.diff(p, prepend=0.0))
    daily = p * r - PORTFOLIO_COST_BP * 1e-4 * turn
    eq = start * np.cumprod(1 + np.r_[0.0, daily[:-1]])     # P&L of day t lands on day t+1
    return pd.Series(eq, index=pos.index)


def _eq_stats(eq: pd.Series, pos: pd.Series | None = None) -> dict:
    out = _benchmark_stats(eq, START_CAPITAL)
    if pos is not None:
        out["exposure"] = float((pos.fillna(0) != 0).mean())
        out["trades"] = int((pos.fillna(0).diff().abs() > 1e-9).sum())
    return out


def regime_suite(closes: dict[str, pd.Series], P: str, cfg: Config) -> dict:
    """Per-asset regime agents + an equal-weight two-asset portfolio over evaluation period P."""
    snap = SPLITS[P][1] if P in SPLITS else None
    assets = {}
    for name, close in closes.items():
        df, pol = run_regime_agents(close, cfg, snapshot_date=snap)
        ev = period(df, P)
        ev = ev[ev["valid"]]
        strat = {"RL on your rule": ev["rr_pos"], "RL agent (regimes)": ev["rl_pos"], "your rule (grid / buy / sell)": ev["rule_pos"],
                 **{vn: ev["pos::" + vn] for vn in RULE_VARIANTS},
                 "grid only": ev["grid_pos"], "buy and hold": pd.Series(1.0, index=ev.index)}
        eqs = {k: strategy_equity(v, ev["fwd_ret"]) for k, v in strat.items()}
        agree = {}
        for rg, rule_a in USER_RULE.items():
            sub = ev[ev["regime"] == rg]
            if len(sub):
                share = sub["rl_action"].value_counts(normalize=True)
                realised = {a: float((sub["fwd_ret"] * (1 if a == "buy" else -1 if a == "sell" else sub["grid_pos"])).mean())
                            for a in ("buy", "sell", "grid")}
                agree[rg] = {"days": len(sub), "share of test": len(sub) / len(ev), "your rule": rule_a,
                             "RL mostly picks": share.index[0], "RL pick share": float(share.iloc[0]),
                             "RL agrees with your rule": float((sub["rl_action"] == rule_a).mean()),
                             "RL on your rule keeps it": float((sub["rr_action"] == rule_a).mean()),
                             "RL on your rule overrides to": (sub.loc[sub["rr_action"] != rule_a, "rr_action"]
                                                              .value_counts().index[0]
                                                              if (sub["rr_action"] != rule_a).any() else "–"),
                             "best in hindsight": max(realised, key=realised.get),
                             **{f"avg daily return {a}": v for a, v in realised.items()}}
        assets[name] = {"frame": ev, "policy": pol, "rr_policy": df.attrs.get("rr_policy"), "equity": eqs,
                        "stats": {k: _eq_stats(eqs[k], strat[k]) for k in strat}, "agreement": agree}
    # portfolio: equal weight, union calendar (a market closed that day contributes 0)
    idx = sorted(set().union(*[a["frame"].index for a in assets.values()]))
    idx = pd.DatetimeIndex(idx)
    port = {}
    for k in ("RL on your rule", "RL agent (regimes)", "your rule (grid / buy / sell)", *RULE_VARIANTS, "buy and hold"):
        daily = np.zeros(len(idx))
        for a in assets.values():
            f = a["frame"].reindex(idx)
            col = {"RL agent (regimes)": "rl_pos", "your rule (grid / buy / sell)": "rule_pos", "RL on your rule": "rr_pos",
                   **{vn: "pos::" + vn for vn in RULE_VARIANTS}}.get(k)
            pos = (f[col] if col else pd.Series(1.0, index=idx)).ffill().fillna(0).to_numpy()
            r = f["fwd_ret"].fillna(0).to_numpy()
            turn = np.abs(np.diff(pos, prepend=0.0))
            daily += (1 / len(assets)) * (pos * r - PORTFOLIO_COST_BP * 1e-4 * turn)
        port[k] = pd.Series(START_CAPITAL * np.cumprod(1 + np.r_[0.0, daily[:-1]]), index=idx)
    b = bond_equity(idx); t = tbill_equity(idx)
    if b is not None:
        port["US bonds, buy and hold (IEF)"] = b
    if t is not None:
        port["T-bills, cash (risk-free)"] = t
    pst = {k: _eq_stats(v) for k, v in port.items()}
    if "T-bills, cash (risk-free)" in pst:
        pst["T-bills, cash (risk-free)"]["sharpe"] = np.nan
    fs = {"strategies": pst}
    add_real_terms(fs)
    return {"assets": assets, "portfolio": fs, "period": P, "start": idx[0], "end": idx[-1]}


def svg_regime(df: pd.DataFrame, title: str, w=520, hgt=260) -> str:
    """Price line with a colour band underneath showing the regime of each day."""
    L, R, T, B = 52, 14, 30, 52
    pw, ph = w - L - R, hgt - T - B
    x = np.array([d.timestamp() for d in df.index]); yv = df["close"].to_numpy(float)
    xmin, xmax = x.min(), x.max(); ymin, ymax = yv.min(), yv.max(); pad = (ymax - ymin) * 0.06 or 1
    ymin -= pad; ymax += pad
    sx = lambda v: L + (v - xmin) / (xmax - xmin) * pw  # noqa: E731
    sy = lambda v: T + ph - (v - ymin) / (ymax - ymin) * ph  # noqa: E731
    col = {"uptrend": "var(--series-7)", "downtrend": "var(--series-8)", "sideways": "var(--neutral)"}
    o = [f'<svg viewBox="0 0 {w} {hgt}" width="100%" role="img" aria-label="{html.escape(title)}">',
         f'<text class="ttl" x="{L}" y="18">{html.escape(title)}</text>']
    for tv in _nice_ticks(ymin, ymax):
        o.append(f'<line class="gl" x1="{L}" x2="{L + pw}" y1="{sy(tv):.1f}" y2="{sy(tv):.1f}"/>'
                 f'<text x="{L - 6}" y="{sy(tv) + 3.5:.1f}" text-anchor="end">{tv:,.0f}</text>')
    bw = max(pw / len(df), 0.6)
    for xi, rg, dt in zip(x, df["regime"], df.index):
        o.append(f'<rect x="{sx(xi):.1f}" y="{T + ph + 4}" width="{bw + 0.3:.2f}" height="10" fill="{col[rg]}">'
                 f'<title>{dt:%Y-%m-%d}: {rg}</title></rect>')
    months = pd.date_range(df.index[0].normalize(), df.index[-1], freq="MS")
    for dmo in months[::max(1, len(months) // 6)]:
        o.append(f'<text x="{sx(dmo.timestamp()):.1f}" y="{T + ph + 30}" text-anchor="middle">{dmo:%b %Y}</text>')
    pts = " ".join(f"{sx(a):.1f},{sy(b):.1f}" for a, b in zip(x, yv))
    o.append(f'<polyline fill="none" stroke="var(--series-1)" stroke-width="2" points="{pts}"/></svg>')
    o.append("<div class='legend'>" + "".join(f"<span><i style='background:{c}'></i>{k}</span>" for k, c in col.items())
             + "</div>")
    return "".join(o)


def _variant_line(rs: dict, rs_long: dict | None) -> str:
    names = ["your rule (grid / buy / sell)", *RULE_VARIANTS, "RL on your rule"]
    parts = []
    for lab, x in (("test window", rs), ("since 2010", rs_long)):
        if x is None:
            continue
        pf = x["portfolio"]["strategies"]
        parts.append(f"<b>{lab}</b>: " + " · ".join(f"{html.escape(n)} ${pf[n]['final']:,.0f}" for n in names if n in pf))
    return ("<p style='margin:6px 0 0'><b>Revised rules</b> (uptrend → Buy and sideways → Grid kept; only the "
            "downtrend action changed): " + "<br>".join(parts) + "</p>")


def _regime_panel(rs: dict, rs_long: dict | None = None) -> str:
    pc = lambda v: "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v * 100:.1f}%"  # noqa
    pf = rs["portfolio"]["strategies"]
    rl, rule, bh = pf["RL agent (regimes)"], pf["your rule (grid / buy / sell)"], pf["buy and hold"]
    rr = pf["RL on your rule"]
    keep = sum(v["days"] * v["RL on your rule keeps it"] for a in rs["assets"].values()
               for v in a["agreement"].values())
    # overall agreement across assets/regimes, weighted by days
    tot = sum(v["days"] for a in rs["assets"].values() for v in a["agreement"].values())
    agree = sum(v["days"] * v["RL agrees with your rule"] for a in rs["assets"].values()
                for v in a["agreement"].values()) / max(tot, 1)
    keep = keep / max(tot, 1)
    o = ["<section class='panel' id='p-regime'>",
         "<div class='verdict'><span class='badge " + ("b-good'>✓" if rr["final"] > rule["final"] else "b-warn'>≈")
         + f" RL on your rule {'improves on' if rr['final'] > rule['final'] else 'does not improve on'} your rule "
         f"(${rr['final']:,.0f} vs ${rule['final']:,.0f})</span>"
         f"<p style='margin:8px 0 0'><b>RL on your rule</b> starts from your strategy and keeps it unless it has "
         f"strong evidence (≈93% confident) that another choice does better in that situation. It kept your rule on "
         f"<b>{keep * 100:.0f}%</b> of days.</p>" + _variant_line(rs, rs_long) +
         f"<p style='margin:8px 0 0'><b>Your strategy:</b> sideways → <b>Grid</b>, downtrend → <b>Sell</b>, uptrend → "
         f"<b>Buy</b>. The <b>RL agent</b> was <i>not</i> told this rule. It sees only trend direction, trend "
         f"strength and volatility, picks Buy / Sell / Grid / Cash each day, and learns from the results. Overall it "
         f"chose the same strategy as your rule on <b>{agree * 100:.0f}%</b> of days. "
         f"Portfolio: 50% Nasdaq-100 + 50% Gold, ${START_CAPITAL:,.0f} start, {rs['start']:%b %Y} – {rs['end']:%b %Y}.</p></div>",
         "<div class='kpis'>",
         _kpi("RL on your rule", f"${rr['final']:,.0f}", f"after inflation ${rr.get('real_final', np.nan):,.0f}"),
         _kpi("RL regime portfolio", f"${rl['final']:,.0f}", f"after inflation ${rl.get('real_final', np.nan):,.0f}"),
         _kpi("Your rule portfolio", f"${rule['final']:,.0f}", f"after inflation ${rule.get('real_final', np.nan):,.0f}"),
         _kpi("50/50 buy and hold", f"${bh['final']:,.0f}", f"after inflation ${bh.get('real_final', np.nan):,.0f}")]
    if "T-bills, cash (risk-free)" in pf:
        o.append(_kpi("T-bills (risk-free)", f"${pf['T-bills, cash (risk-free)']['final']:,.0f}",
                      "the time value of money"))
    o.append("</div>")
    fake = {"strategies": pf}
    o.append("<div class='card' style='margin-bottom:18px'>"
             + eq_widget("Portfolio equity, 50% Nasdaq-100 + 50% Gold (interactive)", pf) + "</div>")
    rows = [{"strategy": k, "final": f"${v['final']:,.0f}",
             "after inflation": f"${v['real_final']:,.0f}" if "real_final" in v else "–",
             "vs T-bills": v.get("vs_tbills", np.nan), "total return": v["total_return"], "CAGR": v["cagr"],
             "max drawdown": v["max_dd"], "Sharpe": v["sharpe"]} for k, v in pf.items()]
    if rs_long is not None:
        pl = rs_long["portfolio"]["strategies"]
        o.append("<div class='card' style='margin-bottom:18px'>" + eq_widget(
            f"Long run: portfolio {rs_long['start']:%b %Y} – {rs_long['end']:%b %Y}, includes the 2020 and 2022 "
            "downtrends (interactive)", pl) + "<p class='big-note'>Same rules and agents, run from 2010. This spans "
            "periods already used elsewhere (tuning years, validation, the crisis test), so read it as a long-run "
            "backtest. The agents learn walk-forward, so nothing was fitted to this window.</p></div>")
    o.append("<details><summary>Portfolio results over the whole test (static table)</summary>"
             + _table(pd.DataFrame(rows), pct_cols=("vs T-bills", "total return", "CAGR", "max drawdown"))
             + "</details>")
    for name, a in rs["assets"].items():
        o.append(f"<h2 style='margin-top:22px'>{html.escape(name)}</h2>")
        ag = pd.DataFrame([{"regime": rg, "share of days": v["share of test"], "your rule": v["your rule"],
                            "RL on your rule keeps it": v["RL on your rule keeps it"],
                            "…else picks": v["RL on your rule overrides to"],
                            "RL (from scratch) mostly picks": f"{v['RL mostly picks']} ({v['RL pick share'] * 100:.0f}%)",
                            "avg day: buy": v["avg daily return buy"] * 100, "avg day: sell": v["avg daily return sell"] * 100,
                            "avg day: grid": v["avg daily return grid"] * 100,
                            "best in hindsight": v["best in hindsight"]} for rg, v in a["agreement"].items()])
        st = a["stats"]
        srows = [{"strategy": k, "final": f"${v['final']:,.0f}", "total return": v["total_return"],
                  "max drawdown": v["max_dd"], "Sharpe": v["sharpe"], "time in market": v["exposure"]}
                 for k, v in st.items()]
        o.append("<div class='grid2'><div class='card'>" + svg_regime(a["frame"], f"{name}: regime each day")
                 + "</div><div class='card'><h4>Does RL agree with your rule?</h4>" + _table(ag, pct_cols=(
                     "share of days", "RL on your rule keeps it")) + "<p class='big-note'>'avg day' = average daily return (%) of "
                 "each strategy on days in that regime during the test. 'Best in hindsight' is the strategy that "
                 "actually earned the most there.</p>" + _table(pd.DataFrame(srows), pct_cols=(
                     "total return", "max drawdown", "time in market")) + "</div></div>")
        if a.get("rr_policy") is not None:
            o.append("<details open><summary>RL on your rule: where it kept or overrode your rule for " + html.escape(name)
                     + "</summary>" + _table(a["rr_policy"]) + "<p class='note'>Situation = your regime × volatility. "
                     "'avg reward' = average next-day move earned by each choice in that situation (σ units, after "
                     "costs). An override happens only when another choice beat your rule's choice with ≈93% "
                     "confidence on the same days.</p></details>")
        o.append("<details><summary>RL agent (from scratch): learned policy for " + html.escape(name) + "</summary>"
                 + _table(a["policy"].head(18)) + "<p class='note'>Average reward per day in σ units, after costs. "
                 "RL picks the strategy whose confidence-range low end is highest, and only if it beats cash.</p></details>")
    o.append("<details><summary>How the regimes, Grid and portfolio work</summary><ul class='how'>"
             f"<li><b>Regime:</b> efficiency ratio over {REGIME_WINDOW} days = |net change| ÷ total distance "
             f"travelled. Below {REGIME_ER_SIDEWAYS} → <b>sideways</b> (a random walk scores ~0.14). Otherwise "
             f"<b>uptrend</b> or <b>downtrend</b> by the {REGIME_WINDOW}-day direction. Above {REGIME_ER_STRONG} counts as a "
             "strong trend.</li>"
             f"<li><b>Grid:</b> centred on the {GRID_CENTER}-day average with one level per daily σ of price. Each level "
             f"below the centre adds 1/{GRID_LEVELS} of a long position; each level above adds 1/{GRID_LEVELS} of a short. "
             "So it buys dips and sells rallies. With daily closes only, it can't capture the intraday fills a "
             "live grid bot would, so a real grid would trade more often.</li>"
             "<li><b>Buy</b> = fully long, <b>Sell</b> = fully short, <b>Cash</b> = no position.</li>"
             "<li><b>RL agent:</b> contextual bandit over 18 states (direction × strength × volatility). It learns "
             "each strategy's reward from every day once the outcome is known, and picks the one with the best "
             "lower confidence bound if that beats cash. It learns walk-forward from 2000/2002 onward and is never "
             "shown your rule.</li>"
             f"<li><b>Portfolio:</b> 50% of capital per asset, rebalanced daily, 1× notional (fractional, like ETFs or "
             f"CFDs, not whole futures contracts, so $5,000 per asset is tradeable). Costs {PORTFOLIO_COST_BP:.0f} bp per "
             "unit traded. A market closed on a given day contributes nothing that day.</li></ul></details></section>")
    return "\n".join(o)



# ======================================================================================
# Market-crisis stress test
# ======================================================================================
CRISES = [  # name, start, end, what happened
    ("Dot-com bust", "2000-03-10", "2002-10-09", "Nasdaq lost ~80% from its peak"),
    ("Global financial crisis", "2007-10-31", "2009-03-09", "Lehman collapse, global bank crisis"),
    ("Euro debt crisis & US downgrade", "2011-07-22", "2011-10-03", "US credit downgrade, euro-area debt fears"),
    ("Gold crash", "2013-04-01", "2013-06-28", "gold's biggest two-day fall in 30 years"),
    ("China devaluation", "2015-08-10", "2016-02-11", "yuan devaluation, oil collapse"),
    ("Q4 2018 sell-off", "2018-10-01", "2018-12-24", "Fed tightening fears"),
    ("COVID crash and rebound", "2020-02-19", "2020-06-30", "fastest bear market on record, then a V-shaped rebound"),
    ("2022 rate-shock bear market", "2022-01-03", "2022-12-28", "fastest Fed hikes in 40 years"),
    ("2025 tariff shock", "2025-02-19", "2025-05-30", "tariff announcements, sharp crash and rebound"),
]
CRISIS_ALGOS = [("rule_run", "your rule (grid / buy / sell)"), ("rr_run", "RL on your rule"),
                ("full_run", "memory model"), ("rl_run", "RL agent"),
                ("rli_run", "RL agent (MACD/RSI/momentum)"), ("rlm_run", "RL agent (momentum + memory model)"),
                ("rld_run", "RL mix, momentum-confirmed shorts"), ("trend_run", "trend rule (200-day avg)"),
                ("mr_run", "mean-reversion rule")]
CRISIS_COLORS = {"memory model": "var(--series-1)", "mean-reversion rule": "var(--series-3)"}


def attach_rule_runs(r: dict, cfg: Config):
    """Express 'your rule' and 'RL on your rule' (daily regime strategies, fractional Grid positions) in the
    same run format as the other algorithms, so they appear in the crisis and long-run tabs."""
    if "rule_run" in r:
        return
    df, _ = run_regime_agents(r["close"], cfg)
    for key, col in (("rule_run", "rule_pos"), ("rr_run", "rr_pos"),
                     ("v_cash_run", "pos::" + list(RULE_VARIANTS)[0]), ("v_grid_run", "pos::" + list(RULE_VARIANTS)[1])):
        pos = df[col].astype(float)
        run = pd.DataFrame({"pred_sign": pos, "pred_mean": np.nan, "y": df["y"], "valid": df["valid"],
                            "predicted": df["valid"]}, index=df.index)
        run["accepted"] = df["valid"] & (pos != 0)
        r[key] = run


# (drift window, short confidence z): best settings WITH the momentum filter, on Nasdaq + Gold 2003-2017
RLD_SETTINGS = {1: (126, 0.0), 5: (252, 1.0)}
RLD_FILTER = "momentum60 < −2.0"         # shorts only after a strong, sustained 60-day fall


def attach_rl_drift_run(r: dict, h: int):
    """'RL mix, momentum-confirmed shorts': the combined RL agent judged against the market's RECENT trend (drift
    adjustment), with shorts allowed only after a strong 60-day fall (momentum below −2σ). Settings chosen on
    Nasdaq + Gold 2003-2017. Direction-only run."""
    if "rld_run" in r:
        return
    cfg = Config(**r["config"])
    feat = build_features(r["close"], cfg)
    codes = pd.factorize(rl_mix_states(feat, r["full_run"], cfg)["state"])[0]
    valid = (~feat[feature_cols(feat)].isna().any(axis=1) & feat["vol_pct"].notna()).to_numpy()
    dw, zs = RLD_SETTINGS.get(h, (126, 0.0))
    act = rl_agent_positions(codes, feat["y"].to_numpy(), valid, h, cfg, zs, dw)
    allow = short_conditions(r["close"], cfg)[RLD_FILTER]
    act = np.where((act < 0) & ~allow, 0.0, act)                  # momentum confirmation for shorts
    run = pd.DataFrame({"pred_sign": np.where(act != 0, act, 1.0), "pred_mean": np.nan, "y": feat["y"].to_numpy(),
                        "valid": valid, "predicted": valid, "accepted": act != 0, "fwd_ret": feat["fwd_ret"].to_numpy(),
                        "vol_pct": feat["vol_pct"].to_numpy()}, index=feat.index)
    r["rld_run"] = run


def crisis_suite(assets: dict[str, dict], h: int = 1) -> list[dict]:
    """For each crisis and asset: $10,000 at 1x notional for every strategy (positions = the strategy's
    accepted forecasts, held h days), buy-and-hold and T-bills; plus forecast hit rates."""
    out = []
    for name, a, b, what in CRISES:
        row = {"name": name, "start": pd.Timestamp(a), "end": pd.Timestamp(b), "what": what, "assets": {}}
        for asset, r in assets.items():
            close = r["close"]
            win = close.loc[a:b]
            if len(win) < 10:
                continue
            fwd = (close.shift(-1) / close - 1).reindex(win.index)
            strategies, hits = {}, {}
            for key, label in CRISIS_ALGOS:
                run = r.get(key)
                if run is None:
                    continue
                rr = run.reindex(win.index)
                valid = rr["valid"].fillna(False).astype(bool) if "valid" in rr else rr["predicted"].fillna(False).astype(bool)
                if valid.mean() < 0.8:                      # model not warmed up yet in this window
                    hits[label] = None
                    continue
                rr["accepted"] = rr["accepted"].fillna(False).astype(bool)
                hold = 1 if key in ("trend_run", "rule_run", "rr_run", "v_cash_run", "v_grid_run") else h          # the trend rule is re-checked every day
                pos = pd.Series(signal_positions(rr, hold), index=win.index)
                eq = strategy_equity(pos, fwd)
                strategies[label] = {"equity": eq, **_eq_stats(eq, pos)}
                acc = rr[rr["accepted"] & rr["y"].notna()]
                hits[label] = {"n": len(acc), "cov": len(acc) / len(win),
                               "hit": float((acc["pred_sign"] * acc["y"] > 0).mean()) if len(acc) else np.nan}
            bh = strategy_equity(pd.Series(1.0, index=win.index), fwd)
            strategies["buy and hold"] = {"equity": bh, **_eq_stats(bh, pd.Series(1.0, index=win.index))}
            tb = tbill_equity(win.index)
            if tb is not None:
                strategies["T-bills, cash (risk-free)"] = {"equity": tb, **_eq_stats(tb)}
                strategies["T-bills, cash (risk-free)"]["sharpe"] = np.nan
            defl = cpi_deflator(win.index)
            if defl is not None:
                for v in strategies.values():
                    v["real_equity"] = v["equity"] / defl
            dd_mkt = float((win / win.cummax() - 1).min())
            row["assets"][asset] = {"strategies": strategies, "hits": hits, "market_return": float(win.iloc[-1] / win.iloc[0] - 1),
                                    "market_dd": dd_mkt, "days": len(win)}
        out.append(row)
    return out


def _crisis_panel(cs: list[dict]) -> str:
    pc = lambda v: "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v * 100:+.1f}%"  # noqa
    algos = [lab for _, lab in CRISIS_ALGOS]
    # scoreboard: did each strategy lose less than buy-and-hold in crises where the market fell?
    score = {lab: [0, 0] for lab in algos}
    falling = {lab: [] for lab in algos + ["buy and hold"]}       # (return, max drawdown) in falling markets
    rows = []
    for c in cs:
        for asset, d in c["assets"].items():
            st = d["strategies"]
            bh = st["buy and hold"]["total_return"]
            row = {"crisis": c["name"], "asset": asset, "window": f"{c['start']:%b %Y} – {c['end']:%b %Y}",
                   "market move": d["market_return"], "market worst drop": d["market_dd"]}
            for lab in algos:
                v = st.get(lab)
                row[lab] = v["total_return"] if v else np.nan
                if v and d["market_return"] < -0.05:
                    score[lab][1] += 1
                    score[lab][0] += int(v["total_return"] > bh)
                    falling[lab].append((v["total_return"], v["max_dd"]))
            if d["market_return"] < -0.05 and any(st.get(lab) for lab in algos):
                falling["buy and hold"].append((bh, st["buy and hold"]["max_dd"]))
            rows.append(row)
    falls = max(v[1] for v in score.values()) if score else 0
    avg = {k: (float(np.mean([x[0] for x in v])) if v else np.nan) for k, v in falling.items()}
    avg_dd = {k: (float(np.mean([x[1] for x in v])) if v else np.nan) for k, v in falling.items()}
    wins = {k: sum(x[0] > 0 for x in v) for k, v in falling.items()}
    best = max(algos, key=lambda k: avg[k] if np.isfinite(avg[k]) else -9)
    o = ["<section class='panel' id='p-crisis'>",
         "<div class='verdict'><span class='badge b-warn'>⚠ Uses data that was previously unseen</span>"
         "<p style='margin:8px 0 0'>Every algorithm is run through major market crises with <b>$10,000 at 1× position "
         "size</b>, using next-day forecasts. Nothing was retuned: the models learn walk-forward and only use "
         "information available at each close. Q4 2018, COVID 2020 and 2022 fall inside the 2018–2023 period kept "
         f"unseen until now. In the {falls} crisis tests where the market fell more than 5% (buy-and-hold averaged "
         f"<b>{avg['buy and hold'] * 100:+.1f}%</b>), <b>{html.escape(best)}</b> did best: an average of "
         f"<b>{avg[best] * 100:+.1f}%</b>, and it made money in {wins[best]} of {len(falling[best])}. Losing less than "
         "the market is easy, since any strategy that spends time in cash does it. The real test is whether a "
         "strategy actually <i>made money</i> while the market fell.</p></div>",
         "<div class='kpis'>" + "".join(_kpi(lab, f"{avg[lab] * 100:+.1f}%" if np.isfinite(avg[lab]) else "–",
                                             f"avg return when the market fell · made money in {wins[lab]} of "
                                             f"{len(falling[lab])} · avg worst drop {avg_dd[lab] * 100:.0f}%")
                                        for lab in algos + ["buy and hold"]) + "</div>"]
    o.append("<div class='card'><h4>Crisis scoreboard: return over each crisis window ($10,000 at 1×)</h4>"
             + _table(pd.DataFrame(rows), pct_cols=("market move", "market worst drop", *algos))
             + "<p class='big-note'>'–' = the model didn't have enough history yet (it needs several years to "
             "warm up, and the cross-market inputs start in Aug 2003). Click a column header to sort.</p></div>")
    for k, c in enumerate(cs):
        if not c["assets"]:
            continue
        o.append(f"<details{' open' if k == 1 else ''}><summary>{html.escape(c['name'])} · "
                 f"{c['start']:%d %b %Y} – {c['end']:%d %b %Y} · {html.escape(c['what'])}</summary>")
        for asset, d in c["assets"].items():
            st = d["strategies"]
            hrows = [{"algorithm": lab, "forecasts": hv["n"], "% of days": hv["cov"], "right": hv["hit"]}
                     for lab, hv in d["hits"].items() if hv]
            missing = [lab for lab, hv in d["hits"].items() if hv is None]
            o.append(f"<h3>{html.escape(asset)}: market {pc(d['market_return'])}, worst drop {pc(d['market_dd'])}</h3>")
            if len(st) <= 2:
                o.append("<p class='note'>Only buy-and-hold can be shown: the models had not warmed up yet.</p>")
            o.append("<div class='card' style='margin-bottom:10px'>"
                     + eq_widget(f"{asset} during the {c['name'].lower()} (interactive)", st)
                     + ("<h4 style='margin:12px 0 4px'>Forecast accuracy during the crisis</h4>"
                        + _table(pd.DataFrame(hrows), pct_cols=("% of days", "right")) if hrows else "")
                     + (f"<p class='big-note'>Not enough history yet for: {html.escape(', '.join(missing))}.</p>"
                        if missing else "") + "</div>")
        o.append("</details>")
    o.append("<details><summary>How the crisis test works</summary><ul class='how'>"
             "<li>Windows run from the market peak (or the start of the shock) to the trough or early recovery, as "
             "listed. Both assets use the same dates, so you can see how gold behaved while stocks fell.</li>"
             "<li>Each strategy holds the direction of its latest accepted next-day forecast, otherwise cash. "
             "Long/short where the strategy allows it; the trend rule is long or cash only.</li>"
             f"<li>$10,000 at 1× notional, {PORTFOLIO_COST_BP:.0f} bp per unit traded. T-bills earn the 3-month "
             "yield. 'After inflation' uses US CPI.</li>"
             "<li>The models were not retuned for any crisis. The memory model, RL agents and rules all learn "
             "walk-forward from 2000 onward.</li></ul></details></section>")
    return "\n".join(o)



# ======================================================================================
# Long-run backtest from a fixed start date (default 2010)
# ======================================================================================
SINCE_START = "2010-01-01"


ALL_ALGOS = [(k, lab) for k, lab, _, _ in [
    ("full_run", "memory model", 0, 0), ("ng_run", "model, every day", 0, 0), ("knn_run", "kNN analog", 0, 0),
    ("ar_run", "AR regression", 0, 0), ("rl_run", "RL agent", 0, 0), ("rli_run", "RL agent (MACD/RSI/momentum)", 0, 0),
    ("rlm_run", "RL agent (momentum + memory model)", 0, 0), ("rld_run", "RL mix, momentum-confirmed shorts", 0, 0),
    ("trend_run", "trend rule (200-day avg)", 0, 0), ("mr_run", "mean-reversion rule", 0, 0),
    ("rule_run", "your rule (grid / buy / sell)", 0, 0), ("rr_run", "RL on your rule", 0, 0)]]


def since_suite(assets: dict[str, dict[int, dict]], start: str = SINCE_START, end: str | None = None,
                algos=None) -> list[dict]:
    """assets: asset name -> {h: result dict}. $10,000 at 1x notional from `start` to `end` (or latest data)."""
    algos = algos or CRISIS_ALGOS
    out = []
    for asset, by_h in assets.items():
        for h, r in by_h.items():
            close = r["close"]
            win = close.loc[start:end]
            fwd = (close.shift(-1) / close - 1).reindex(win.index)
            strategies, hits = {}, {}
            for key, label in algos:
                run = r.get(key)
                if run is None:
                    continue
                rr = run.reindex(win.index)
                rr["accepted"] = rr["accepted"].fillna(False).astype(bool)
                hold = 1 if key in ("trend_run", "rule_run", "rr_run", "v_cash_run", "v_grid_run") else h          # the trend rule is re-checked every day
                pos = pd.Series(signal_positions(rr, hold), index=win.index)
                eq = strategy_equity(pos, fwd)
                strategies[label] = {"equity": eq, **_eq_stats(eq, pos)}
                acc = rr[rr["accepted"] & rr["y"].notna()]
                hits[label] = {"forecasts": len(acc), "% of days": len(acc) / len(win),
                               "right": float((acc["pred_sign"] * acc["y"] > 0).mean()) if len(acc) else np.nan,
                               "up-rate on those days": float((acc["y"] > 0).mean()) if len(acc) else np.nan}
            ones = pd.Series(1.0, index=win.index)
            bh = strategy_equity(ones, fwd)
            strategies["buy and hold"] = {"equity": bh, **_eq_stats(bh, ones)}
            b = bond_equity(win.index)
            if b is not None:
                strategies["US bonds, buy and hold (IEF)"] = {"equity": b, **_eq_stats(b)}
            t = tbill_equity(win.index)
            if t is not None:
                strategies["T-bills, cash (risk-free)"] = {"equity": t, **_eq_stats(t)}
                strategies["T-bills, cash (risk-free)"]["sharpe"] = np.nan
            fs = {"strategies": strategies}
            add_real_terms(fs)
            yearly = pd.DataFrame({k: v["equity"].resample("YE").last() for k, v in strategies.items()})
            first = pd.DataFrame({k: [START_CAPITAL] for k in strategies}, index=[yearly.index[0] - pd.offsets.YearEnd(1)])
            yearly = pd.concat([first, yearly]).pct_change().iloc[1:]
            yearly.index = yearly.index.year
            out.append({"asset": asset, "h": h, "start": win.index[0], "end": win.index[-1], "fs": fs,
                        "hits": hits, "yearly": yearly, "inflation": fs.get("inflation")})
    return out


def _since_panel(ss: list[dict], pid: str = "since", mixed_note: str | None = None) -> str:
    pc = lambda v: "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v * 100:+.1f}%"  # noqa
    o = [f"<section class='panel' id='p-{pid}'>"]
    # headline: best active strategy by final value per test
    lines = []
    for x in ss:
        st = x["fs"]["strategies"]
        act = {k: v for k, v in st.items() if k not in ("buy and hold", "US bonds, buy and hold (IEF)",
                                                         "T-bills, cash (risk-free)")}
        best = max(act, key=lambda k: act[k]["final"])
        lines.append(f"<li><b>{html.escape(x['asset'])}, next {'day' if x['h'] == 1 else str(x['h']) + ' days'}</b>: "
                     f"best active strategy <b>{html.escape(best)}</b> ${act[best]['final']:,.0f} "
                     f"({act[best]['cagr'] * 100:+.1f}%/yr, worst drop {act[best]['max_dd'] * 100:.0f}%) vs buy-and-hold "
                     f"${st['buy and hold']['final']:,.0f} ({st['buy and hold']['cagr'] * 100:+.1f}%/yr, worst drop "
                     f"{st['buy and hold']['max_dd'] * 100:.0f}%).</li>")
    x0 = ss[0]
    note = mixed_note or ("The window mixes the tuning period (2010–2012), validation (2013–2017) and the later "
                          "test years.")
    o.append("<div class='verdict'><span class='badge b-warn'>⚠ Long-run backtest, not a clean out-of-sample test</span>"
             f"<p style='margin:8px 0 0'>Every strategy starts with <b>$10,000 on {x0['start']:%d %b %Y}</b> and runs "
             f"to {x0['end']:%d %b %Y} at 1× position size. {note} Nothing was retuned along the way: the "
             "models learn walk-forward day by day.</p><ul class='kf' style='margin:8px 0 0'>" + "".join(lines)
             + "</ul></div>")
    for x in ss:
        st = x["fs"]["strategies"]
        title = (f"{x['asset']} · next {'day' if x['h'] == 1 else str(x['h']) + ' days'} · "
                 f"{x['start']:%Y}–{x['end']:%Y}")
        rows = [{"strategy": k, "final": f"${v['final']:,.0f}",
                 "after inflation": f"${v['real_final']:,.0f}" if "real_final" in v else "–",
                 "per year": v["cagr"], "max drawdown": v["max_dd"], "Sharpe": v["sharpe"],
                 "vs T-bills": v.get("vs_tbills", np.nan), "time in market": v["exposure"]} for k, v in st.items()]
        hrows = [{"algorithm": k, **v} for k, v in x["hits"].items()]
        yr = x["yearly"].copy()
        yr.insert(0, "year", yr.index.astype(str))
        o.append(f"<h2 style='margin-top:22px'>{html.escape(title)}</h2>"
                 f"<p class='note'>Prices rose {pc(x['inflation'])} over the period (US CPI).</p>"
                 "<div class='card' style='margin-bottom:12px'>" + eq_widget(f"{title} (interactive)", st) + "</div>"
                 "<div class='grid2'><div class='card'><h4>Whole-period results</h4>"
                 + _table(pd.DataFrame(rows), pct_cols=("per year", "max drawdown", "vs T-bills", "time in market"))
                 + "</div><div class='card'><h4>Forecast accuracy " + f"{x['start']:%Y}–{x['end']:%Y}</h4>"
                 + _table(pd.DataFrame(hrows), pct_cols=("% of days", "right", "up-rate on those days"))
                 + "<p class='big-note'>'right' only matters if it beats the up-rate on the same days: that's the share "
                 "you'd get by always guessing \"up\".</p></div></div>"
                 "<details><summary>Year-by-year returns</summary>"
                 + _table(yr.reset_index(drop=True), pct_cols=tuple(c for c in yr.columns if c != "year"))
                 + "</details>")
    o.append("</section>")
    return "\n".join(o)



# ======================================================================================
# Short-signal optimisation v2: one filter per algorithm, chosen on Nasdaq + Gold 2003-2017,
# momentum-confirmation filters included; AXON is a pure test set (never used in selection)
# ======================================================================================
SHORT_SELECT = ("2003-08-01", "2017-12-31")
SHORT_TEST = ("2018-01-01", "2025-12-31")
AXON_TEST = ("2003-08-01", "2025-12-31")
MOM_LOOKBACKS = (10, 20, 60)
MOM_THRESH = (0.5, 1.0, 1.5, 2.0)
BASE_FILTERS = ["none", "no shorts", "below 200-day", "downtrend regime", "stormy", "below 200-day + stormy"]
MOM_FILTERS = [f"momentum{L} < −{k}" for L in MOM_LOOKBACKS for k in MOM_THRESH] + \
              [f"momentum{L} < −{k} + below 200-day" for L in MOM_LOOKBACKS for k in MOM_THRESH]
SHORT_FILTERS = BASE_FILTERS + MOM_FILTERS
SHORT_ALGOS = [("rlm_run", "RL agent (momentum + memory model)"), ("rli_run", "RL agent (MACD/RSI/momentum)"),
               ("rl_run", "RL agent"), ("full_run", "memory model"), ("ng_run", "model, every day"),
               ("knn_run", "kNN analog"), ("ar_run", "AR regression"), ("mr_run", "mean-reversion rule"),
               ("rr_run", "RL on your rule"), ("rule_run", "your rule (grid / buy / sell)")]


def short_conditions(close: pd.Series, cfg: Config) -> dict[str, np.ndarray]:
    """When each filter ALLOWS a short (all known at the close)."""
    rf = regime_frame(close, cfg)
    below = (close < close.rolling(200).mean()).to_numpy()
    stormy = (rf["vol_pct"] > 2 / 3).to_numpy()
    r = np.log(close).diff()
    sig = np.sqrt(r.pow(2).ewm(alpha=1 - cfg.lam_fast, adjust=False).mean())
    n = len(close)
    out = {"none": np.ones(n, bool), "no shorts": np.zeros(n, bool), "below 200-day": below,
           "downtrend regime": (rf["regime"] == "downtrend").to_numpy(), "stormy": stormy,
           "below 200-day + stormy": below & stormy}
    for L in MOM_LOOKBACKS:
        mom = np.nan_to_num((np.log(close / close.shift(L)) / (sig * math.sqrt(L))).to_numpy())
        for k in MOM_THRESH:
            out[f"momentum{L} < −{k}"] = mom < -k
            out[f"momentum{L} < −{k} + below 200-day"] = (mom < -k) & below
    return out


def _short_stats(pos: np.ndarray, fwd: np.ndarray) -> dict:
    p = np.nan_to_num(pos); r = np.nan_to_num(fwd)
    turn = np.abs(np.diff(p, prepend=0.0))
    daily = p * r - PORTFOLIO_COST_BP * 1e-4 * turn
    sh = p < 0
    eq = np.cumprod(1 + daily)
    dd = float((eq / np.maximum.accumulate(eq) - 1).min()) if len(eq) else np.nan
    return {"return": float(eq[-1] - 1) if len(eq) else np.nan,
            "sharpe": float(daily.mean() / (daily.std() + 1e-12) * math.sqrt(252)),
            "short days": int(sh.sum()), "short right": float((r[sh] < 0).mean()) if sh.any() else np.nan,
            "short P&L": float((p[sh] * r[sh]).sum()), "equity": eq, "max_dd": dd}


def _variants(r: dict, key: str, h: int, conds: dict) -> dict | None:
    run = r.get(key)
    if run is None:
        return None
    rr = run.reindex(r["close"].index)
    rr["accepted"] = rr["accepted"].fillna(False).astype(bool)
    base = signal_positions(rr, 1 if key in ("rule_run", "rr_run") else h)
    return {f: np.where((base < 0) & ~conds[f], 0.0, base) for f in SHORT_FILTERS}


def short_suite(train: dict[str, dict[int, dict]], test: dict[str, dict[int, dict]]) -> dict:
    """train/test: asset -> {h: result dict}. Filters are selected on `train` (2003-2017) only."""
    prep = {}
    for asset, by_h in {**train, **test}.items():
        r0 = next(iter(by_h.values()))
        close = r0["close"]
        prep[asset] = {"conds": short_conditions(close, Config(**r0["config"])),
                       "fwd": (close.shift(-1) / close - 1).to_numpy(), "index": close.index}
    def win(asset, a, b):
        return prep[asset]["index"].get_indexer(prep[asset]["index"][(prep[asset]["index"] >= a) & (prep[asset]["index"] <= b)])
    rows, curves, grids = [], {}, {}
    hs = sorted(set().union(*[set(v) for v in train.values()]))
    for h in hs:
        for key, label in SHORT_ALGOS:
            V = {a: _variants(by_h[h], key, h, prep[a]["conds"]) for a, by_h in {**train, **test}.items() if h in by_h}
            if any(v is None for v in V.values()) or not V:
                continue
            if not any((V[a]["none"] < 0).any() for a in V):
                continue
            # selection: average Sharpe over the TRAINING markets, 2003-2017
            sel = {f: float(np.mean([_short_stats(V[a][f][win(a, *SHORT_SELECT)], prep[a]["fwd"][win(a, *SHORT_SELECT)])["sharpe"]
                                     for a in train])) for f in SHORT_FILTERS}
            best = max(SHORT_FILTERS, key=lambda f: (round(sel[f], 3), -SHORT_FILTERS.index(f)))
            grids[(h, label)] = sel
            row = {"horizon": "next day" if h == 1 else f"{h} days", "algorithm": label, "filter chosen": best,
                   "train Sharpe (NDX+Gold 2003–17): original": sel["none"], "…optimised": sel[best]}
            for a in list(train) + list(test):
                windows = [("2018–25", SHORT_TEST)] if a in train else [("2003–25", AXON_TEST), ("2018–25", SHORT_TEST)]
                for wl, (w0, w1) in windows:
                    ix = win(a, w0, w1)
                    so = _short_stats(V[a]["none"][ix], prep[a]["fwd"][ix])
                    sp = _short_stats(V[a][best][ix], prep[a]["fwd"][ix])
                    sl = _short_stats(V[a]["no shorts"][ix], prep[a]["fwd"][ix])
                    tag = f"{a} {wl}"
                    row.update({f"{tag}: original": so["return"], f"{tag}: optimised": sp["return"],
                                f"{tag}: long only": sl["return"], f"{tag}: Sharpe orig": so["sharpe"],
                                f"{tag}: Sharpe opt": sp["sharpe"], f"{tag}: Sharpe long only": sl["sharpe"],
                                f"{tag}: max drop opt": sp["max_dd"], f"{tag}: max drop long only": sl["max_dd"],
                                f"{tag}: short right orig": so["short right"],
                                f"{tag}: short right opt": sp["short right"], f"{tag}: short days opt": sp["short days"]})
                    if a in test:
                        curves[(h, label, wl)] = (so["equity"], sp["equity"], sl["equity"], best,
                                                  prep[a]["index"][ix])
            rows.append(row)
    return {"rows": pd.DataFrame(rows), "curves": curves, "grids": grids, "train": list(train), "test": list(test)}


def _short_panel(sx: dict) -> str:
    pc = lambda v: "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v * 100:+.1f}%"  # noqa
    df = sx["rows"]
    tst = sx["test"][0] if sx["test"] else None
    picks = df["filter chosen"].value_counts()
    mom_picked = int(df["filter chosen"].str.startswith("momentum").sum())
    o = ["<section class='panel' id='p-short'>"]
    if tst is not None:
        k = f"{tst} 2003–25"
        better = int((df[f"{k}: Sharpe opt"] > df[f"{k}: Sharpe orig"] + 1e-9).sum())
        worse = int((df[f"{k}: Sharpe opt"] < df[f"{k}: Sharpe orig"] - 1e-9).sum())
        beat_lo = int((df[f"{k}: Sharpe opt"] > df[f"{k}: Sharpe long only"] + 1e-9).sum())
        o.append("<div class='verdict'><span class='badge " + ("b-good'>✓" if better > worse else "b-warn'>≈")
                 + f" On {html.escape(tst)} (never used for selection) the optimised shorts improved the Sharpe in "
                 f"{better} of {len(df)} cases, worse in {worse}</span><p style='margin:8px 0 0'><b>Method:</b> "
                 f"for each algorithm, one short filter was chosen from {len(SHORT_FILTERS)} candidates "
                 f"({len(MOM_FILTERS)} of them momentum-based) by its <b>average Sharpe on "
                 f"{' + '.join(map(html.escape, sx['train']))}, 2003–2017 only</b>. The same filter was then applied "
                 f"unchanged to <b>{html.escape(tst)}</b> as a pure test set (2003–2025, never seen during selection) and to "
                 "Nasdaq / Gold 2018–2025 (after the selection period). When a short isn't allowed, the strategy holds "
                 "cash; long signals are never changed.</p><p style='margin:6px 0 0'>Chosen filters: "
                 + ", ".join(f"<b>{html.escape(f)}</b> ({v}×)" for f, v in picks.items())
                 + f". Momentum filters were picked for {mom_picked} of {len(df)} algorithm-horizons.</p>"
                 + "<p style='margin:6px 0 0'><span class='badge " + ("b-good'>✓" if beat_lo > len(df) / 2 else "b-bad'>✗")
                 + f" But the filtered shorts beat simply having no shorts (long only) in only {beat_lo} of {len(df)} "
                 f"cases on {html.escape(tst)}</span> Filtering removes most of the damage shorts do, but on a stock "
                 "that rose several hundred times, the shorts that survive still cost more than they earn.</p></div>")
        cols = ["horizon", "algorithm", "filter chosen", f"{k}: original", f"{k}: optimised", f"{k}: long only",
                f"{k}: Sharpe orig", f"{k}: Sharpe opt", f"{k}: Sharpe long only", f"{k}: max drop opt",
                f"{k}: max drop long only", f"{k}: short right orig", f"{k}: short right opt", f"{k}: short days opt"]
        t = df[cols].copy(); t.columns = [c.replace(f"{k}: ", "") for c in cols]
        o.append(f"<div class='card'><h4>Test set: {html.escape(tst)}, 2003–2025 (never used for selection)</h4>"
                 + _table(t, pct_cols=("original", "optimised", "long only", "short right orig", "short right opt",
                                       "max drop opt", "max drop long only"))
                 + "<p class='big-note'>'short right' = share of short days on which the price fell (above 50% is needed for "
                 "shorts to pay). Click a column to sort.</p></div>")
        k2 = f"{tst} 2018–25"
        t2 = df[["horizon", "algorithm", "filter chosen", f"{k2}: original", f"{k2}: optimised", f"{k2}: long only",
                 f"{k2}: Sharpe orig", f"{k2}: Sharpe opt"]].copy()
        t2.columns = [c.replace(f"{k2}: ", "") for c in t2.columns]
        o.append(f"<details><summary>{html.escape(tst)}, 2018–2025 only</summary>"
                 + _table(t2, pct_cols=("original", "optimised", "long only")) + "</details>")
    for a in sx["train"]:
        k = f"{a} 2018–25"
        t = df[["horizon", "algorithm", "filter chosen", f"{k}: original", f"{k}: optimised", f"{k}: long only",
                f"{k}: Sharpe orig", f"{k}: Sharpe opt", f"{k}: short right orig", f"{k}: short right opt"]].copy()
        t.columns = [c.replace(f"{k}: ", "") for c in t.columns]
        o.append(f"<details><summary>{html.escape(a)}, 2018–2025 (after the selection period)</summary>"
                 + _table(t, pct_cols=("original", "optimised", "long only", "short right orig", "short right opt"))
                 + "</details>")
    # momentum grid for the combined RL agent
    for (h, label), sel in sx["grids"].items():
        if label != "RL agent (momentum + memory model)":
            continue
        g = pd.DataFrame([[sel[f"momentum{L} < −{kk}"] for kk in MOM_THRESH] for L in MOM_LOOKBACKS],
                         index=[f"{L}-day momentum" for L in MOM_LOOKBACKS], columns=[f"< −{kk}σ" for kk in MOM_THRESH])
        g.insert(0, "look-back", g.index)
        o.append(f"<details><summary>Momentum grid, {html.escape(label)}, {'next day' if h == 1 else f'{h} days'}: "
                 "training Sharpe (Nasdaq + Gold 2003–2017)</summary>" + _table(g.reset_index(drop=True))
                 + f"<p class='note'>For reference: keep every short {sel['none']:.3f}, no shorts {sel['no shorts']:.3f}."
                   "</p></details>")
    # interactive curves on the test set
    if tst is not None:
        for h in sorted({k[0] for k in sx["curves"]}):
            for wl in ("2018–25", "2003–25"):
                items = [(lab, v) for (hh, lab, w), v in sx["curves"].items() if hh == h and w == wl][:3]
                if not items:
                    continue
                dates = items[0][1][4]
                st = {}
                for lab, (eo, ep, el, best, _) in items:
                    st[f"{lab} (original)"] = {"equity": pd.Series(START_CAPITAL * eo, index=dates)}
                    st[f"{lab} (shorts: {best})"] = {"equity": pd.Series(START_CAPITAL * ep, index=dates)}
                fwd = prep_fwd = None
                closes = sx.get("_close")
                tb = tbill_equity(dates)
                if tb is not None:
                    st["T-bills, cash (risk-free)"] = {"equity": tb}
                defl = cpi_deflator(dates)
                if defl is not None:
                    for v in st.values():
                        v["real_equity"] = v["equity"] / defl
                o.append(f"<div class='card' style='margin:14px 0'>" + eq_widget(
                    f"{tst}, {'next day' if h == 1 else f'{h} days'}, {wl}: original vs optimised shorts (test set, interactive)",
                    st) + "</div>")
    o.append("<details><summary>How the short optimisation works</summary><ul class='how'>"
             f"<li><b>Candidates ({len(SHORT_FILTERS)}):</b> keep all shorts · no shorts · below 200-day · downtrend "
             "regime · stormy · below 200-day + stormy · and momentum confirmation: the "
             f"{'/'.join(map(str, MOM_LOOKBACKS))}-day move (in σ units) below −"
             f"{'/−'.join(map(str, MOM_THRESH))}σ, alone or combined with below 200-day.</li>"
             f"<li><b>Selection:</b> one filter per algorithm and horizon, by the average Sharpe across "
             f"{' and '.join(map(html.escape, sx['train']))} over 2003-08 to 2017-12. Ties go to the simpler filter.</li>"
             f"<li><b>Testing:</b> {html.escape(tst or '')} uses the chosen filter unchanged and was never seen in selection. "
             "Nasdaq and Gold are also shown for 2018–2025.</li>"
             "<li>$10,000 at 1× position size, 2 bp per unit traded; when a short is blocked the strategy holds cash.</li>"
             "</ul></details></section>")
    return "\n".join(o)


# ======================================================================================
# Optimising the short side of the combined RL agent (momentum + memory model)
# ======================================================================================
RLS_DRIFT = (None, 252, 126, 63)
RLS_ZSHORT = (1.0, 0.5, 0.0)
RLS_FILTER = ("none", "momentum60 < −2.0", "below 200-day")


def rl_agent_positions(codes: np.ndarray, y: np.ndarray, valid: np.ndarray, h: int, cfg: Config,
                       z_short: float, drift_window: int | None, neutral: bool = False) -> np.ndarray:
    """Same contextual bandit as run_rl_agent, with two short-side options:
    * drift_window: judge each situation against the market's RECENT drift (EW mean of all outcomes,
      ~window days) instead of its long-run average, so shorts appear when the recent trend turns down;
    * z_short: confidence needed to short (z_long stays cfg.rl_confidence_z).
    Returns the daily direction (+1 long / -1 short / 0 cash) of each decision (before holding)."""
    k = int(codes.max()) + 1
    w = np.zeros(k); sy = np.zeros(k); syy = np.zeros(k)
    d, n0, zl, c = cfg.rl_decay, cfg.rl_prior_n, cfg.rl_confidence_z, cfg.rl_cost
    drift, a = 0.0, (1.0 / drift_window if drift_window else 0.0)
    n = len(y); act = np.zeros(n); pend = deque()
    for t in range(n):
        while pend and pend[0][0] + h <= t:
            s_, dr = pend.popleft()
            if not np.isnan(y[s_]):
                j = codes[s_]; v = y[s_] - (dr if drift_window else 0.0)
                w[j] = d * w[j] + 1; sy[j] = d * sy[j] + v; syy[j] = d * syy[j] + v * v
                if drift_window:
                    drift += a * (y[s_] - drift)
        if not valid[t] or codes[t] < 0:
            continue
        j = codes[t]
        m = sy[j] / (w[j] + n0)
        var = (syy[j] + n0) / (w[j] + n0) - m * m
        se = math.sqrt(max(var, 1e-6) / (w[j] + n0))
        # expected next move; 'neutral' = judge only the situation's edge over the recent trend, so the
        # market's general upward drift no longer counts in favour of being long (no long bias)
        e = m if neutral else m + (drift if drift_window else 0.0)
        if e - zl * se > c:
            act[t] = 1.0
        elif -e - z_short * se > c:
            act[t] = -1.0
        pend.append((t, drift))
    return act


def rl_short_optimisation(train: dict[str, dict[int, dict]], test: dict[str, dict[int, dict]]) -> dict:
    """Grid over drift window × short confidence × short filter for the combined RL agent; selected on the
    training markets 2003-2017 (average Sharpe), tested on the test markets (and on 2018-2025)."""
    prep = {}
    for asset, by_h in {**train, **test}.items():
        for h, r in by_h.items():
            cfg = Config(**r["config"])
            feat = build_features(r["close"], cfg)
            st = rl_mix_states(feat, r["full_run"], cfg)
            codes = pd.factorize(st["state"])[0]
            valid = (~feat[feature_cols(feat)].isna().any(axis=1) & feat["vol_pct"].notna()).to_numpy()
            close = r["close"]
            prep[(asset, h)] = {"codes": codes, "y": feat["y"].to_numpy(), "valid": valid, "cfg": cfg,
                                "conds": short_conditions(close, cfg), "fwd": (close.shift(-1) / close - 1).to_numpy(),
                                "index": close.index}
    def ix(p, a, b):
        i = p["index"]; return np.flatnonzero((i >= a) & (i <= b))
    out = {"grid": [], "best": {}, "rows": [], "curves": {}}
    for h in sorted({k[1] for k in prep}):
        res = {}
        for dw in RLS_DRIFT:
            for zs in RLS_ZSHORT:
                acts = {a: rl_agent_positions(p["codes"], p["y"], p["valid"], h, p["cfg"], zs, dw)
                        for (a, hh), p in prep.items() if hh == h}
                for flt in RLS_FILTER:
                    pos = {}
                    for a, act in acts.items():
                        p = prep[(a, h)]
                        act2 = np.where((act < 0) & ~p["conds"][flt], 0.0, act)
                        run = pd.DataFrame({"accepted": act2 != 0, "pred_sign": np.where(act2 != 0, act2, 1.0)})
                        pos[a] = signal_positions(run, h)
                    sh = float(np.mean([_short_stats(pos[a][ix(prep[(a, h)], *SHORT_SELECT)],
                                                     prep[(a, h)]["fwd"][ix(prep[(a, h)], *SHORT_SELECT)])["sharpe"] for a in train]))
                    res[(dw, zs, flt)] = (sh, pos)
                    out["grid"].append({"horizon": "next day" if h == 1 else f"{h} days",
                                        "drift adjustment": f"{dw}-day" if dw else "none", "short confidence z": zs,
                                        "short filter": flt, "train Sharpe (NDX+Gold 2003–17)": sh,
                                        "train short days": int(sum((pos[a][ix(prep[(a, h)], *SHORT_SELECT)] < 0).sum() for a in train))})
        base = (None, 1.0, "none")
        best = max(res, key=lambda kk: (round(res[kk][0], 3), kk == base))
        out["best"][h] = best
        for a in list(train) + list(test):
            p = prep[(a, h)]
            wins = [("2018–25", SHORT_TEST)] + ([("2003–25", AXON_TEST)] if a in test else [])
            for wl, (w0, w1) in wins:
                ii = ix(p, w0, w1)
                so = _short_stats(res[base][1][a][ii], p["fwd"][ii]); sp = _short_stats(res[best][1][a][ii], p["fwd"][ii])
                lo = _short_stats(np.maximum(res[base][1][a][ii], 0), p["fwd"][ii])
                out["rows"].append({"horizon": "next day" if h == 1 else f"{h} days", "market": a, "window": wl,
                                    "set": "test (never used)" if a in test else "after selection",
                                    "original: return": so["return"], "optimised: return": sp["return"],
                                    "long only: return": lo["return"], "original: Sharpe": so["sharpe"],
                                    "optimised: Sharpe": sp["sharpe"], "long only: Sharpe": lo["sharpe"],
                                    "original: short days": so["short days"], "optimised: short days": sp["short days"],
                                    "optimised: short right": sp["short right"], "optimised: max drop": sp["max_dd"],
                                    "original: max drop": so["max_dd"]})
                out["curves"][(h, a, wl)] = (so["equity"], sp["equity"], lo["equity"], p["index"][ii])
    out["grid"] = pd.DataFrame(out["grid"]); out["rows"] = pd.DataFrame(out["rows"])
    return out


def _rl_short_section(o: dict, test_names: list[str]) -> str:
    pc = lambda v: "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v * 100:+.1f}%"  # noqa
    r = o["rows"]
    h_lab = lambda h: "next day" if h == 1 else f"{h} days"  # noqa: E731
    parts = ["<h2 style='margin-top:26px'>Optimising the combined RL agent's shorts (momentum + memory model)</h2>",
             "<div class='verdict'><p style='margin:0'><b>Why it never shorted Nasdaq:</b> it learns the average next "
             "move in each situation, and over 2000–2017 Nasdaq rose in almost every situation, so it judged everything "
             "against a bull-market drift. <b>Tested fixes</b> (36 combinations per horizon, chosen on Nasdaq + Gold "
             "2003–2017, tested on " + ", ".join(map(html.escape, test_names)) + "):</p><ul class='kf' style='margin:6px 0 0'>"
             "<li><b>Drift adjustment</b> (none / 252 / 126 / 63 days): judge each situation against the <i>recent</i> "
             "trend, so shorts become possible when the trend turns down.</li>"
             "<li><b>Short confidence</b> z = 1.0 (current) / 0.5 / 0.0: how sure it must be before shorting.</li>"
             "<li><b>Short filter</b>: none / 60-day momentum < −2σ / below 200-day.</li></ul>"]
    for h, (dw, zs, flt) in o["best"].items():
        sub = r[(r["horizon"] == h_lab(h))]
        t = sub[sub["set"].str.startswith("test") & (sub["window"] == "2003–25")]
        verdict = ""
        if len(t):
            x = t.iloc[0]
            good = x["optimised: Sharpe"] > x["original: Sharpe"]
            verdict = (f" → on {html.escape(x['market'])} 2003–25 (never used): {pc(x['original: return'])} → "
                       f"<b>{pc(x['optimised: return'])}</b>, Sharpe {x['original: Sharpe']:.2f} → "
                       f"<b>{x['optimised: Sharpe']:.2f}</b> (long only {x['long only: Sharpe']:.2f}) "
                       + ("<span class='badge b-good'>✓ helps</span>" if good else "<span class='badge b-bad'>✗ hurts</span>"))
        parts.append(f"<p style='margin:6px 0 0'><b>{h_lab(h)}</b>: chosen = drift "
                     f"{f'{dw}-day' if dw else 'none'}, short z = {zs}, filter = {html.escape(flt)}{verdict}</p>")
    parts.append("</div>")
    cols = ["horizon", "market", "window", "set", "original: return", "optimised: return", "long only: return",
            "original: Sharpe", "optimised: Sharpe", "long only: Sharpe", "original: short days",
            "optimised: short days", "optimised: short right", "original: max drop", "optimised: max drop"]
    parts.append("<div class='card'><h4>Results with the chosen settings</h4>" + _table(r[cols], pct_cols=(
        "original: return", "optimised: return", "long only: return", "optimised: short right", "original: max drop",
        "optimised: max drop")) + "<p class='big-note'>'original' = the agent as used elsewhere on the dashboard. Note "
        "that drift adjustment changes the long decisions too: next-day gains come mostly from longs that adapt to the "
        "recent trend, not from the few shorts it adds.</p></div>")
    g = o["grid"].sort_values(["horizon", "train Sharpe (NDX+Gold 2003–17)"], ascending=[True, False])
    parts.append("<details><summary>All 36 combinations per horizon (training Sharpe, Nasdaq + Gold 2003–2017)</summary>"
                 + _table(g) + "</details>")
    for (h, a, wl), (eo, ep, el, idx) in o["curves"].items():
        if a not in test_names:
            continue
        st = {"RL agent (momentum + memory model) (original)": {"equity": pd.Series(START_CAPITAL * eo, index=idx)},
              "RL agent (momentum + memory model) (optimised shorts)": {"equity": pd.Series(START_CAPITAL * ep, index=idx)},
              "RL agent (momentum + memory model) (long only)": {"equity": pd.Series(START_CAPITAL * el, index=idx)}}
        tb = tbill_equity(idx)
        if tb is not None:
            st["T-bills, cash (risk-free)"] = {"equity": tb}
        parts.append("<div class='card' style='margin:12px 0'>" + eq_widget(
            f"{a}, {h_lab(h)}, {wl}: combined RL agent with original vs optimised shorts (test set, interactive)", st)
            + "</div>")
    return "\n".join(parts)


def _futures_panel(suites: list[tuple[str, dict]]) -> str:
    o = ["<section class='panel' id='p-futures'>"]
    rows = []
    for label, fs in suites:
        for k, v in fs["strategies"].items():
            rows.append({"test": label, "strategy": k, "final equity": f"${v['final']:,.0f}",
                         "after inflation": f"${v['real_final']:,.0f}" if "real_final" in v else "–",
                         "vs T-bills": v.get("vs_tbills", np.nan),
                         "total return": v["total_return"], "CAGR": v["cagr"], "max drawdown": v["max_dd"],
                         "Sharpe": v["sharpe"], "trades": v["trades"], "winning trades": v["win_rate"],
                         "costs paid": f"${v['costs']:,.0f}", "time in market": v["exposure"],
                         "max leverage": f"{v['max_leverage']:.1f}×"})
    best = {}
    for label, fs in suites:
        m = fs["strategies"]
        model_best = max(m["model long/short"]["final"], m["model long only"]["final"])
        best[label] = model_best > m["buy and hold"]["final"]
    n_beat = sum(best.values())
    o.append("<div class='verdict'><span class='badge " + ("b-good'>✓" if n_beat else "b-bad'>✗")
             + f" Model beats buy-and-hold in {n_beat} of {len(best)} tests</span>"
             "<p style='margin:8px 0 0'>Each test starts a <b>$10,000</b> futures account and trades whole "
             "<b>micro futures</b> contracts on the model's accepted forecasts. Buy-and-hold uses the same contracts "
             "and sizing, so the curves are directly comparable. Two more benchmarks put $10,000 into "
             "<b>US Treasury bonds</b> (IEF, interest reinvested) and <b>T-bills</b> (cash earning the risk-free "
             "rate). Every curve is also shown <b>after inflation</b>.</p></div>")
    o.append("<details><summary>Full results table: all tests and strategies (click a column to sort)</summary>"
             + _table(pd.DataFrame(rows), pct_cols=(
        "total return", "CAGR", "max drawdown", "winning trades", "time in market", "vs T-bills"))
        + "<p class='note'><b>After inflation</b> = final equity in start-date dollars (US CPI). <b>vs T-bills</b> = "
        "how much more (or less) the account ended with than $10,000 left in 3-month Treasury bills: the time "
        "value of money. Below 0% means the strategy did worse than risk-free cash.</p></details>")
    for label, fs in suites:
        o.append(f"<h2 style='margin-top:22px'>{html.escape(label)}</h2><p class='note'>"
                 f"{html.escape(fs['spec']['contract'])} · {fs['start']:%d %b %Y} – {fs['end']:%d %b %Y}</p>"
                 "<div class='card' style='margin-bottom:14px'>"
                 + eq_widget("Account equity (interactive)", fs["strategies"]) + "</div>"
                 "<div class='card' style='margin-bottom:8px'>" + _macro_card(fs) + "</div>")
    o.append("<details><summary>Backtest assumptions</summary><ul class='how'>"
             f"<li><b>Start:</b> ${START_CAPITAL:,.0f} cash, no additions or withdrawals. Profits and losses are "
             "settled daily (mark-to-market), as with real futures.</li>"
             "<li><b>Contracts:</b> Micro E-mini Nasdaq-100 (MNQ, $2 × index) and Micro Gold (MGC, 10 oz). The "
             "Nasdaq backtest uses the NDX cash index as the price (no futures basis or roll). Gold uses the "
             "continuous front-month futures price (GC=F), which includes roll jumps.</li>"
             "<li><b>Sizing:</b> when a position opens, contracts = floor(equity ÷ contract value), so about 1× "
             f"leverage. If that rounds to 0, one contract is allowed only if its value is ≤ {MAX_SINGLE_LEVERAGE:.0f}× "
             f"equity, otherwise the account stays flat. Margin is {MARGIN_RATE * 100:.0f}% of contract value. "
             "Buy-and-hold resizes once a month.</li>"
             f"<li><b>Costs:</b> ${COMMISSION_PER_SIDE:.2f} commission plus {SLIPPAGE_TICKS} tick of slippage per "
             "contract per side.</li>"
             "<li><b>Signals:</b> long/short holds the direction of the latest accepted forecast for h days, then goes "
             "flat. Long only ignores \"down\" forecasts. Signals are decided at the close and earn the next "
             "day's move: no look-ahead.</li>"
             "<li><b>Periods:</b> each test covers the period shown under its heading. Nasdaq-100 settings were tuned "
             "on 2000–2012 only. Gold was never used for tuning.</li>"
             "<li><b>Small accounts:</b> one MNQ is worth $2 × the index (~$55,000 at NDX 27,600) and one MGC is worth "
             "~$37,000 at today's gold price. A $10k account can only hold one contract at about 4–5× leverage. "
             "If the account falls so far that even one contract would exceed the cap, it sits in cash.</li>"
             "<li><b>Inflation:</b> US CPI-U (BLS series CUUR0000SA0), monthly, interpolated daily. The missing "
             "Oct 2025 print is interpolated. Real equity = nominal equity ÷ (CPI now ÷ CPI at the start).</li>"
             "<li><b>T-bills:</b> 3-month US Treasury bill yield (^IRX), earned day by day on the full $10,000. "
             "This is the time value of money: what the money earns at no risk.</li>"
             "<li><b>US bonds:</b> iShares 7–10 Year Treasury Bond ETF (IEF), adjusted close, so coupons are "
             "reinvested. Bought once with $10,000 and held; no fees.</li>"
             "<li><b>Futures accounts</b> earn no interest on idle cash here. A real broker may pay some, which would "
             "add roughly the T-bill return to every futures line.</li>"
             "</ul></details></section>")
    return "\n".join(o)


def _rl_section(r: dict, run_key: str = "rl_run", pol_key: str = "rl_policy",
                title: str = "What the RL agent learned to confirm",
                inputs: str = "trend · volatility · memory-model signal · mean-reversion signal") -> str:
    pol = r.get(pol_key)
    if pol is None or not len(pol):
        return ""
    run = period(r[run_key], r["report_period"])
    run = run[run["valid"]]
    acc = run[run["accepted"]]
    hit = float((acc["pred_sign"] * acc["y"] > 0).mean()) if len(acc) else np.nan
    conf = pol[pol["agent's action"] != "flat"]
    o = [f"<details open><summary>{html.escape(title)}</summary>",
         f"<p class='note'>Situation = <b>{html.escape(inputs)}</b>. The agent confirmed a trade on <b>{len(acc) / max(len(run), 1) * 100:.1f}%</b> of days and "
         f"was right <b>{hit * 100:.1f}%</b> of the time. It trusts only the situations below. In every other "
         "situation it stays in cash, because the evidence isn't strong enough. Policy as at the end of the "
         "test window.</p>"]
    if len(conf):
        o.append(_table(conf[["state", "experience (days)", "avg next move (σ)", "confidence range low",
                              "agent's action"]].head(15)))
    else:
        o.append("<p class='note'>No situation passed the confidence test: the agent stays in cash.</p>")
    o.append("<p class='note'>Most-visited situations (including the ones it declines):</p>"
             + _table(pol[["state", "experience (days)", "avg next move (σ)", "confidence range low",
                           "confidence range high", "agent's action"]].head(10)) + "</details>")
    return "\n".join(o)


def _asset_details(r: dict, h: int) -> str:
    P = r["report_period"]
    o = [_rl_section(r, "rlm_run", "rlm_policy", "What the momentum + memory model RL agent learned",
                     "MACD vs signal line · RSI(14) zone · 20-day momentum · memory-model signal"),
         _rl_section(r), _rl_section(r, "rli_run", "rli_policy", "What the MACD / RSI / momentum RL agent learned",
                                     "MACD vs signal line · RSI(14) zone · 20-day momentum · volatility"),"<details><summary>Full results tables (all models and ablations)</summary>"]
    t = r["tables"][P].copy()
    cols = ["model", "coverage", "n_accepted", "hit_rate", "z_vs_50", "up_rate_accepted", "z_vs_up_rate",
            "mean_signed_outcome", "IC"] + (["sharpe", "time_in_market"] if h == 1 else [])
    o.append(_table(t[[c for c in cols if c in t.columns]],
                    pct_cols=("coverage", "hit_rate", "up_rate_accepted", "time_in_market"), highlight="full"))
    o.append("</details>")
    b = r["bootstrap"]
    brow = pd.DataFrame([{"quantity": k.replace("_", " "), "estimate": v["mean"], "95% low": v["lo"],
                          "95% high": v["hi"]} for k, v in b.items() if isinstance(v, dict)])
    o.append("<details><summary>Statistical confidence (block bootstrap)</summary>" + _table(brow)
             + (f"<p class='note'>Random abstention at the same coverage beats the model in "
                f"{b['random_abstention_p_value'] * 100:.0f}% of draws.</p>" if "random_abstention_p_value" in b else "")
             + "</details>")
    if "risk_coverage" in r:
        rc = r["risk_coverage"]
        o.append("<details><summary>Risk–coverage curve and memory size</summary><div class='grid2'><div class='card'>"
                 + svg_lines({k: (v["coverage"], v["hit_rate"]) for k, v in rc.items()},
                             "Hit rate if the model predicted more or fewer days", xlab="share of days predicted",
                             xfmt=lambda v: f"{v * 100:.0f}%", yfmt=lambda v: f"{v * 100:.0f}%", ref=0.5)
                 + "</div><div class='card'>")
        mt = r["memory_trace"]
        o.append(svg_lines({"with retraction": (list(mt.index), mt["full"]),
                            "no retraction": (list(mt.index), mt["no_retraction"])},
                           "Memory size (clusters)", xdates=True) + "</div></div></details>")
    if "defer_reasons" in r:
        dr = r["defer_reasons"]
        o.append("<details><summary>Why the model abstained</summary>" + _table(
            pd.DataFrame([{"reason": k.replace("_", " "), "share of days": v} for k, v in dr.items()]),
            pct_cols=("share of days",)) + "</details>")
    if "events" in r:
        ev = r["events"][r["events"]["bars"] > 0]
        o.append("<details><summary>Market crises</summary>" + _table(ev, pct_cols=("coverage", "hit_rate"))
                 + "<p class='note'>Events inside the untouched 2018–26 test period are hidden.</p></details>")
    if r.get("tuning_grid") is not None:
        o.append("<details><summary>Tuning grid (2000–2012 only)</summary>"
                 + _table(r["tuning_grid"], pct_cols=("coverage", "hit_rate")) + "</details>")
    return "\n".join(o)


def _gold_like_panel(pid: str, a: dict) -> str:
    name = html.escape(a["name"])
    o = [f"<section class='panel' id='p-{pid}'>"]
    if a["status"] == "insufficient":
        need = MIN_HISTORY
        o.append(f"<div class='verdict'><span class='badge b-warn'>⚠ Not enough history to test yet</span>"
                 f"<p style='margin:8px 0 0'><b>{name}</b>: <code>{html.escape(a['path'])}</code> holds "
                 f"<b>{a['n']} trading days</b> ({a['start']:%d %b %Y} – {a['end']:%d %b %Y}). The model needs "
                 f"about a year of prices before its first feature can be computed (60-day trend, 1-year "
                 f"standardisation, 3-year volatility rank), then time for its memory to learn. Minimum: "
                 f"<b>{need:,} trading days</b> (~3 years). Recommended: 10+ years.</p></div>")
        c = a["close"]
        o.append("<div class='kpis'>" + _kpi("Days in the file", f"{a['n']}", f"need ≥ {need:,}")
                 + _kpi("Last close", f"{c.iloc[-1]:,.1f}", f"{a['end']:%d %b %Y}")
                 + _kpi("Change over the file", f"{(c.iloc[-1] / c.iloc[0] - 1) * 100:+.1f}%",
                        f"from {c.iloc[0]:,.1f}")
                 + _kpi("Daily volatility", f"{np.log(c).diff().std() * 100:.2f}%", "std of daily moves") + "</div>")
        o.append("<div class='grid2'><div class='card'>" + svg_lines(
            {"close": (list(c.index), c.values)}, f"{name}: the data you added", xdates=True,
            yfmt=lambda v: f"{v:,.0f}") + "</div><div class='card'><h4>How to make this tab work</h4><ol class='how'>"
            "<li>On Investing.com, open <i>Gold Futures → Historical Data</i>.</li>"
            "<li>Set the time frame to <b>Daily</b> and the date range to e.g. <b>01/01/2000 – today</b>.</li>"
            "<li>Download, and save over <code>" + html.escape(a["path"]) + "</code> (same column format).</li>"
            "<li>Run <code>python vol_selective.py all</code>. This tab then shows the same dashboard as Nasdaq-100, "
            "with the NDX-tuned model applied to gold <b>without retuning</b> (the scope's generalisation test).</li>"
            "</ol><p class='big-note'>The file also has High, Low and Volume. With a long history, the Stochastic "
            "indicator can use the real intraday high/low.</p></div></div>")
        o.append("</section>")
        return "\n".join(o)
    tabs = []
    for h, r in a["runs"].items():
        tabs.append(_asset_panel(f"{pid}-h{h}", f"{a['name']}, next {'day' if h == 1 else f'{h} days'}", r, h,
                                 a["name"], period_label(r["report_period"]) + ", NDX-tuned model, no retuning")
                    .replace("<section class='panel'", "<section class='panel on' style='display:block'", 1))
    o.extend(tabs)
    o.append("</section>")
    return "\n".join(o)


def write_report(path: str, syn: dict | None, ndx: dict[int, dict], extras: list[dict] | None = None):
    extras = extras or []
    _cfg0 = Config(**next(iter(ndx.values()))["config"])
    for _r in list(ndx.values()) + [rv for a in extras if a["status"] == "ok" for rv in a["runs"].values()]:
        attach_rule_runs(_r, _cfg0)
    for _h, _r in list(ndx.items()) + [(hh, rv) for a in extras if a["status"] == "ok" for hh, rv in a["runs"].items()]:
        attach_rl_drift_run(_r, _h)
    pc = lambda v: "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v * 100:.1f}%"  # noqa
    tabs = [("overview", "Overview")]
    for h in ndx:
        tabs.append((f"ndx{h}", f"NDX · {'next day' if h == 1 else f'{h} days'}"))
    for i, a in enumerate(extras):
        tabs.append((f"x{i}", a["name"]))
    if syn:
        tabs.append(("syn", "Synthetic"))
    tabs.append(("regime", "Regimes"))
    tabs.append(("crisis", "Crises"))
    tabs.append(("since", "Since 2010"))
    tabs.append(("w1525", "2015–2025"))
    tabs.append(("short", "Short signals"))
    tabs.append(("futures", "Futures $10k"))
    tabs.append(("how", "How it works"))

    head = (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width,initial-scale=1'><title>Selective prediction dashboard</title>"
            f"<style>{CSS}{EXPLAIN_CSS}{DASH_CSS}{EQW_CSS}</style></head><body><div class='viz-root'>")
    o = [head, "<div class='top'><div><h1>Selective prediction dashboard</h1><p class='sub' style='margin:0'>"
         "A model that forecasts market direction only when it recognises a familiar, reliable pattern, and "
         "abstains otherwise. Hover any chart for values.</p></div></div>",
         "<nav class='tabs' role='tablist'>" + "".join(
             f"<button role='tab' data-t='{tid}'>{html.escape(lab)}</button>" for tid, lab in tabs) + "</nav>"]

    # ---- overview
    rows, bars_c, b_model, b_base, b_every = [], [], [], [], []
    for h, r in ndx.items():
        S = _asset_summary(r, h)
        cls, lab = _verdict(S["hit"], S["base"], S["edge_lo"])
        nm = f"Nasdaq-100 · next {'day' if h == 1 else f'{h} days'}"
        rows.append((f"ndx{h}", nm, period_label(r["report_period"]), S, cls, lab))
        bars_c.append(f"NDX {h}d"); b_model.append(S["hit"]); b_base.append(S["base"]); b_every.append(S["every"])
    for i, a in enumerate(extras):
        if a["status"] != "ok":
            rows.append((f"x{i}", a["name"], f"{a['n']} days in file", None, "b-warn", "⚠ Not enough data"))
            continue
        for h, r in a["runs"].items():
            S = _asset_summary(r, h)
            cls, lab = _verdict(S["hit"], S["base"], S["edge_lo"])
            rows.append((f"x{i}", f"{a['name']} · next {'day' if h == 1 else f'{h} days'}",
                         period_label(r["report_period"]) + ", no retuning", S, cls, lab))
            bars_c.append(f"{a['name'][:8]} {h}d"); b_model.append(S["hit"]); b_base.append(S["base"])
            b_every.append(S["every"])
    if syn:
        ss = syn["summary"]
        S = {"hit": ss.loc["full", ("hit_rate", "mean")], "cov": ss.loc["full", ("coverage", "mean")],
             "base": ss.loc["no_gating", ("hit_rate", "mean")], "every": ss.loc["no_gating", ("hit_rate", "mean")]}
        good = S["hit"] - S["base"] > 2 * ss.loc["full", ("hit_rate", "std")] / math.sqrt(len(syn["seeds"]))
        rows.append(("syn", "Synthetic data (planted patterns)", f"{len(syn['seeds'])} unseen series", S,
                     "b-good" if good else "b-warn", "✓ Finds the planted patterns" if good else "≈ Weak"))
        bars_c.append("Synthetic"); b_model.append(S["hit"]); b_base.append(np.nan); b_every.append(S["every"])
    n_good = sum(1 for r in rows if r[4] == "b-good" and r[0] != "syn")
    markets = ["Nasdaq-100"] + [a["name"] for a in extras if a["status"] == "ok"]
    mk = markets[0] if len(markets) == 1 else ", ".join(markets[:-1]) + " and " + markets[-1]
    headline = ("The model has <b>not yet shown an edge on real market data</b>: on " + mk + " it does not beat "
                "simply guessing \"up\". It does find patterns when they really exist (synthetic check)."
                if n_good == 0 else f"The model beats the benchmark on {n_good} real-data test(s).")
    o.append("<section class='panel' id='p-overview'><div class='verdict'>" + headline + "</div>")
    tb = ["<table class='score'><tr><th>Test</th><th>Period / data</th><th>Days predicted</th>"
          "<th>Right when predicting</th><th>Benchmark</th><th>Verdict</th></tr>"]
    for tid, nm, per, S, cls, lab in rows:
        if S is None:
            cells = "<td>–</td><td>–</td><td>–</td>"
        else:
            bench = pc(S["base"]) + (" (always up)" if tid != "syn" else " (every day)")
            cells = f"<td>{pc(S['cov'])}</td><td><b>{pc(S['hit'])}</b></td><td>{bench}</td>"
        tb.append(f"<tr><td style='text-align:left'><a href='#{tid}' data-go='{tid}'>{html.escape(nm)}</a></td>"
                  f"<td style='text-align:left'>{html.escape(per)}</td>{cells}"
                  f"<td style='text-align:left'><span class='badge {cls}'>{lab}</span></td></tr>")
    tb.append("</table>")
    o.append("<div class='card'>" + "".join(tb) + "</div>")
    o.append("<div class='grid2' style='margin-top:18px'><div class='card'>" + svg_bars(
        bars_c, {"our model": b_model, "always guess up": b_base, "predict every day": b_every},
        "Hit rate: our model vs simple alternatives", yfmt=lambda v: f"{v * 100:.0f}%", ref=0.5, ylim=(0.4, 0.75))
        + "</div><div class='card'><h4>How to read this dashboard</h4><ul class='how'>"
        "<li><b>Right when predicting</b>: how often the forecast direction (up/down) was correct, counted only on "
        "days the model chose to forecast.</li>"
        "<li><b>Days predicted</b>: the model abstains when a pattern is unfamiliar or unreliable. Fewer days is fine "
        "if accuracy goes up.</li>"
        "<li><b>Benchmark</b>: markets rise on more than half of days, so always guessing \"up\" is the bar to "
        "beat (its hit rate is shown per test). 50% is a coin flip.</li>"
        "<li><b>Verdict</b>: ✓ beats the benchmark with statistical confidence · ≈ better but could be luck · "
        "✗ worse.</li>"
        "<li>Click a test name, or a tab above, for its charts. Detailed tables sit in the collapsible sections at "
        "the bottom of each tab.</li></ul></div></div></section>")

    # ---- asset tabs
    for h, r in ndx.items():
        P = r["report_period"]
        o.append(_asset_panel(f"ndx{h}", f"Nasdaq-100, next {'day' if h == 1 else f'{h} days'}", r, h, "NDX",
                              period_label(P), untouched_note(P)))
    for i, a in enumerate(extras):
        o.append(_gold_like_panel(f"x{i}", a))

    # ---- synthetic
    if syn:
        s = syn["summary"]
        g = lambda m, c: s.loc[m, (c, "mean")]  # noqa: E731
        o.append("<section class='panel' id='p-syn'><div class='verdict'><span class='badge b-good'>✓ Sanity check "
                 "passed</span><p style='margin:8px 0 0'>On generated price series with <b>hidden patterns planted "
                 "in them</b> (and a rule change halfway), the model should find the patterns and skip the noise. "
                 f"It is right <b>{pc(g('full', 'hit_rate'))}</b> of the time on the {pc(g('full', 'coverage'))} of "
                 f"days it predicts, vs {pc(g('no_gating', 'hit_rate'))} when forced to predict every day.</p></div>")
        o.append("<div class='kpis'>" + _kpi("Right when predicting", pc(g("full", "hit_rate")),
                                             f"± {s.loc['full', ('hit_rate', 'std')] * 100:.1f} pts across series")
                 + _kpi("Days predicted", pc(g("full", "coverage")), "abstains on the rest")
                 + _kpi("Predicting every day", pc(g("no_gating", "hit_rate")), "what the gate adds")
                 + _kpi("kNN baseline", pc(g("kNN analog", "hit_rate")), "classic pattern matching") + "</div>")
        sel = [m for m in ["full", "no_gating", "no_vol_gate", "no_vol_targeting", "no_indicators",
                           "no_retraction", "kNN analog"] if m in s.index]
        lab = {"full": "full", "no_gating": "no gate", "no_vol_gate": "no vol gate",
               "no_vol_targeting": "no scaling", "no_indicators": "no indic.",
               "no_retraction": "no clean-up", "kNN analog": "kNN"}
        tr = syn["traces"][syn["seeds"][0]]
        o.append("<div class='grid2'><div class='card'>" + svg_bars(
            [lab[m] for m in sel], {"hit rate": [g(m, "hit_rate") for m in sel]},
            "Hit rate when each part is removed", yfmt=lambda v: f"{v * 100:.0f}%", ref=0.5, ylim=(0.4, 0.8))
            + "</div><div class='card'>" + svg_lines(
                {"with clean-up": (np.arange(len(tr)), tr["full"]), "no clean-up": (np.arange(len(tr)), tr["no_retraction"])},
                "Memory size (clusters) over time", xlab="day") + "</div></div>")
        tbl = pd.DataFrame({"model": list(s.index), "coverage": s[("coverage", "mean")].values,
                            "hit rate": s[("hit_rate", "mean")].values, "hit rate sd": s[("hit_rate", "std")].values,
                            "mean signed outcome (σ)": s[("mean_signed_outcome", "mean")].values,
                            "share on planted patterns": s[("share_on_planted", "mean")].values})
        o.append("<details><summary>Full synthetic results table</summary>" + _table(
            tbl, pct_cols=("coverage", "hit rate", "hit rate sd", "share on planted patterns"), highlight="full")
            + "</details></section>")

    # ---- market crises (next-day models; walk-forward runs cover the whole history)
    r0_cfg = next(iter(ndx.values()))["config"]
    crisis_assets = {"Nasdaq-100": ndx.get(1) or next(iter(ndx.values()))}
    for a in extras:
        if a["status"] == "ok" and 1 in a["runs"]:
            crisis_assets[a["name"]] = a["runs"][1]
    for rr_ in list(ndx.values()) + [rv for a in extras if a["status"] == "ok" for rv in a["runs"].values()]:
        attach_rule_runs(rr_, Config(**r0_cfg))
    cs = crisis_suite(crisis_assets, h=1)
    crisis_html = _crisis_panel(cs)
    pd.DataFrame([{"crisis": c["name"], "asset": asset, "strategy": k, "return": v["total_return"],
                   "max_drawdown": v["max_dd"]} for c in cs for asset, d in c["assets"].items()
                  for k, v in d["strategies"].items()]
                 ).to_csv(os.path.join(os.path.dirname(path) or ".", "crisis_results.csv"), index=False)

    # ---- regimes & portfolio
    closes = {"Nasdaq-100": next(iter(ndx.values()))["close"]}
    for a in extras:
        if a["status"] == "ok" and "gold" in a["name"].lower():        # the portfolio is 50% Nasdaq + 50% Gold
            closes[a["name"]] = a["close"]
    r0 = next(iter(ndx.values()))
    rs = regime_suite(closes, r0["report_period"], Config(**r0["config"]))
    SPLITS["since2010"] = ("2010-01-01", "2100-01-01")
    rs_long = regime_suite(closes, "since2010", Config(**r0["config"]))
    o.append(_regime_panel(rs, rs_long))
    o.append(crisis_html)
    since_assets = {"Nasdaq-100": dict(ndx)}
    for a in extras:
        if a["status"] == "ok":
            since_assets[a["name"]] = dict(a["runs"])
    ss = since_suite(since_assets)
    o.append(_since_panel(ss))
    ss2 = since_suite(since_assets, start="2015-01-01", end="2025-12-31", algos=ALL_ALGOS)
    o.append(_since_panel(ss2, "w1525", "All 8 algorithms are shown. The window covers validation years "
                          "(2015–2017), the 2018–2023 years already used in the crisis test, and the 2024–2025 test."))
    train = {k: v for k, v in since_assets.items() if k in ("Nasdaq-100",) or "gold" in k.lower()}
    test = {k: v for k, v in since_assets.items() if k not in train}
    sx = short_suite(train, test)
    rlo = rl_short_optimisation(train, test)
    sp_html = _short_panel(sx)
    head, tail = sp_html.rsplit("</section>", 1)
    o.append(head + _rl_short_section(rlo, list(test)) + "</section>" + tail)
    rlo["rows"].to_csv(os.path.join(os.path.dirname(path) or ".", "rl_mix_short_optimisation.csv"), index=False)
    rlo["grid"].to_csv(os.path.join(os.path.dirname(path) or ".", "rl_mix_short_grid.csv"), index=False)
    sx["rows"].to_csv(os.path.join(os.path.dirname(path) or ".", "short_signal_optimisation.csv"), index=False)
    pd.concat({f"{x['asset']} h{x['h']}": x["yearly"] for x in ss2}, axis=1).to_csv(
        os.path.join(os.path.dirname(path) or ".", "2015_2025_yearly_returns.csv"), float_format="%.4f")
    pd.concat({f"{x['asset']} h{x['h']}": x["yearly"] for x in ss}, axis=1).to_csv(
        os.path.join(os.path.dirname(path) or ".", "since_2010_yearly_returns.csv"), float_format="%.4f")
    pd.concat({k: v for k, v in rs["portfolio"]["strategies"].items() for v in [v["equity"]]}, axis=1, sort=True
              ).to_csv(os.path.join(os.path.dirname(path) or ".", "regime_portfolio_equity.csv"), float_format="%.2f")
    pd.DataFrame([{"asset": n, "regime": rg, **v} for n, a in rs["assets"].items() for rg, v in a["agreement"].items()]
                 ).to_csv(os.path.join(os.path.dirname(path) or ".", "regime_agreement.csv"), index=False)

    # ---- futures backtests
    suites = [(f"Nasdaq-100 · next {'day' if h == 1 else f'{h} days'}", futures_suite(r, h, "NDX"))
              for h, r in ndx.items()]
    for a in extras:
        if a["status"] == "ok":
            suites += [(f"{a['name']} · next {'day' if h == 1 else f'{h} days'}", futures_suite(r, h, a["name"]))
                       for h, r in a["runs"].items()]
    o.append(_futures_panel(suites))
    pd.DataFrame([{"test": lab, "strategy": k, "contract": fs["spec"]["contract"], "start": fs["start"].date(),
                   "end": fs["end"].date(), "start_equity": START_CAPITAL,
                   **{m: v.get(m, np.nan) for m in ("final", "total_return", "cagr", "max_dd", "sharpe", "trades",
                                                    "win_rate", "costs", "exposure", "max_contracts", "max_leverage",
                                                    "real_final", "real_return", "vs_tbills", "pv_tbill")}}
                  for lab, fs in suites for k, v in fs["strategies"].items()]
                 ).to_csv(os.path.join(os.path.dirname(path) or ".", "futures_backtests.csv"), index=False)
    eq = pd.concat({f"{lab} | {k}": v["equity"] for lab, fs in suites for k, v in fs["strategies"].items()}, axis=1, sort=True)
    eq.to_csv(os.path.join(os.path.dirname(path) or ".", "futures_equity_curves.csv"), float_format="%.2f")

    # ---- how it works
    o.append("<section class='panel' id='p-how'>" + _explainer(syn, ndx).replace("<h2>0 · What was built</h2>", "")
             + "</section>")
    o.append("</div>" + DASH_JS + EQW_JS + PX_JS + SIG_JS + "</body></html>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(o))

# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def _print_table(df: pd.DataFrame):
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(df.to_string(index=False))


def find_extra_assets(main_csv: str, folder: str = ".") -> list[str]:
    """Every other CSV in the project folder is treated as an extra test asset (e.g. gold)."""
    main = os.path.abspath(main_csv)
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith(".csv") and os.path.abspath(os.path.join(folder, f)) != main)


def run_extras(paths: list[str], ndx: dict, outdir: str, eval_period: bool = False) -> list[dict]:
    configs = {h: r["config"] for h, r in ndx.items()}
    out = []
    for pth in paths:
        try:
            a = experiment_asset(pth, configs, outdir, eval_period)
        except Exception as e:  # a malformed extra file must not break the main run
            print(f"skipping {pth}: {e}")
            continue
        print(f"extra asset {a['name']}: {a['n']} days, status={a['status']}")
        out.append(a)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    rp = sub.add_parser("report", help="rebuild results/report.html from the cached run (re-reads extra CSVs)")
    rp.add_argument("--csv", default="NASDAQ100.csv")
    s = sub.add_parser("synthetic"); s.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    for name in ("ndx", "all"):
        p = sub.add_parser(name)
        p.add_argument("--csv", default="NASDAQ100.csv")
        p.add_argument("--h", type=int, nargs="+", default=[1, 5])
        p.add_argument("--final-test", action="store_true", help="evaluate the held-out 2018+ period")
        p.add_argument("--no-tune", action="store_true")
        p.add_argument("--eval-from", default=None, help="custom test window start, e.g. 2024-01-01")
        p.add_argument("--eval-to", default=None, help="custom test window end (default: latest data)")
        p.add_argument("--out", default="results")
    a = ap.parse_args(argv)

    # The data CSVs, macro/ and results/ (with the trained run_cache.pkl) live next to this file:
    # work from here whatever folder it was started from. A --csv given relative to the caller still works.
    if getattr(a, "csv", None) and os.path.exists(a.csv):
        a.csv = os.path.abspath(a.csv)
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    for _stream in (sys.stdout, sys.stderr):       # Windows consoles default to cp1252, which cannot print σ
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8")

    if a.cmd == "selftest":
        return 0 if selftest() else 1
    if a.cmd == "report":
        import pickle
        with open(os.path.join("results", "run_cache.pkl"), "rb") as f:
            cache = pickle.load(f)
        syn, ndx = cache[:2]
        meta = cache[2] if len(cache) > 2 else {}
        set_eval_period(*meta.get("eval", (None, None)))
        extras = run_extras(find_extra_assets(a.csv), ndx, "results", "eval" in meta)
        write_report(os.path.join("results", "report.html"), syn, ndx, extras)
        print("report written to results/report.html")
        return 0
    if a.cmd == "synthetic":
        res = experiment_synthetic(a.seeds, "results")
        _print_table(res["summary"].reset_index())
        return 0

    set_eval_period(a.eval_from, a.eval_to)
    syn = None
    if a.cmd == "all":
        if not selftest():
            return 1
        print("\n== synthetic ==")
        syn = experiment_synthetic([1, 2, 3, 4, 5], a.out)
        _print_table(syn["summary"].reset_index())
    ndx = {}
    for h in a.h:
        print(f"\n== NDX h={h} ==")
        r = experiment_ndx(a.csv, h, a.final_test, a.out, tune=not a.no_tune, eval_period=bool(a.eval_from))
        ndx[h] = r
        print("chosen gate:", {k: r["config"][k] for k in ("r_gate", "t_min")})
        _print_table(r["tables"][r["report_period"]])
        print("bootstrap:", json.dumps({k: (v if not isinstance(v, dict) else {kk: round(vv, 4) for kk, vv in v.items()})
                                        for k, v in r["bootstrap"].items()}, indent=1))
    extras = run_extras(find_extra_assets(a.csv), ndx, a.out, bool(a.eval_from))
    import pickle
    meta = {"eval": (a.eval_from, a.eval_to)} if a.eval_from else {}
    with open(os.path.join(a.out, "run_cache.pkl"), "wb") as f:
        pickle.dump((syn, ndx, meta), f)
    path = os.path.join(a.out, "report.html")
    write_report(path, syn, ndx, extras)
    print(f"\nreport written to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
