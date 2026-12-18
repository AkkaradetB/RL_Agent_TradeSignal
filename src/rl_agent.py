"""The RL agent: a contextual bandit (one-step reinforcement learning).

STATE  (54 states) = MACD (bullish / bearish)
                   x RSI(14) zone (oversold < 30 / neutral / overbought > 70)
                   x 20-day momentum in σ units (up > +1 / flat / down < -1)
                   x memory-model signal (up / down / none)
ACTION = long / cash / short, held for h = 5 trading days
REWARD = long: y - c,  short: -y - c,  cash: 0
         y = 5-day forward log return / (σ · √5),  c = 0.02 (cost in σ units)
VALUE  = per state, a decayed Bayesian mean of y with a prior of 0 worth 20 pseudo-days
POLICY = long if m - z·se > c, short if -m - z·se > c, else cash (z = 1 ≈ 84% confident)

Because all three rewards follow from the same observed y, the agent learns from every day,
not only from days it traded (counterfactual learning). An outcome is used only once it is
observable (s + h <= t), so there is no look-ahead.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
import pandas as pd

from .config import Config
from .features import ewma_vol, technical_indicators, valid_rows


def rl_states(feat: pd.DataFrame, memory_run: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """The agent's view of each day, all known at the close."""
    close = feat["close"]
    ind = technical_indicators(close, cfg)
    macd = np.where(ind["macd_hist"] > 0, "MACD bullish", "MACD bearish")
    rsi = np.select([ind["rsi"] < 30, ind["rsi"] > 70], ["RSI oversold", "RSI overbought"], "RSI neutral")
    sig = ewma_vol(close, cfg.lam_fast)
    mom = np.log(close / close.shift(20)) / (sig * math.sqrt(20))
    momc = np.select([mom > 1, mom < -1], ["momentum up", "momentum down"], "momentum flat")
    acc = memory_run["accepted"].reindex(feat.index).fillna(False).to_numpy(bool)
    sgn = memory_run["pred_sign"].reindex(feat.index).fillna(0).to_numpy()
    model = np.where(acc & (sgn > 0), "model up", np.where(acc & (sgn < 0), "model down", "model none"))
    st = pd.DataFrame({"macd": macd, "rsi": rsi, "mom": momc, "model": model}, index=feat.index)
    st["state"] = st["macd"] + " · " + st["rsi"] + " · " + st["mom"] + " · " + st["model"]
    return st


def run_rl_agent(feat: pd.DataFrame, states: pd.DataFrame, cfg: Config,
                 snapshot_date=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk forward day by day. Returns (daily decisions, learned policy at snapshot_date)."""
    valid = valid_rows(feat)
    y = feat["y"].to_numpy()
    codes, names = pd.factorize(states["state"])
    k = len(names)
    w = np.zeros(k); sy = np.zeros(k); syy = np.zeros(k)       # decayed count, sum y, sum y^2 per state
    d, n0, z, c = cfg.rl_decay, cfg.rl_prior_n, cfg.rl_confidence_z, cfg.rl_cost
    n = len(feat)
    action = np.zeros(n); mean_out = np.full(n, np.nan); se_out = np.full(n, np.nan); lcb = np.full(n, np.nan)
    pending = deque()
    snap = None
    snap_ts = pd.Timestamp(snapshot_date) if snapshot_date is not None else None

    def stats(j):
        m = sy[j] / (w[j] + n0)                                  # shrunk toward 0
        var = (syy[j] + n0 * 1.0) / (w[j] + n0) - m * m          # prior variance 1 (σ units)
        se = math.sqrt(max(var, 1e-6) / (w[j] + n0))
        return m, se

    for t in range(n):
        # learn: add every reward whose 5-day outcome is now known
        while pending and pending[0] + cfg.h <= t:
            s_ = pending.popleft()
            if not np.isnan(y[s_]):
                j = codes[s_]
                w[j] = d * w[j] + 1; sy[j] = d * sy[j] + y[s_]; syy[j] = d * syy[j] + y[s_] ** 2
        if snap_ts is not None and snap is None and feat.index[t] > snap_ts:
            snap = (w.copy(), sy.copy(), syy.copy())
        if not valid[t]:
            continue
        # act: look up the state's value and confirm a trade only with enough confidence
        j = codes[t]
        m, se = stats(j)
        mean_out[t], se_out[t] = m, se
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
        act = "long" if m - z * se > c else ("short" if -m - z * se > c else "cash")
        pol.append({"state": nm, "experience (days)": int(round(float(w[j]))), "avg 5-day move (σ)": m,
                    "confidence low (m - se)": m - z * se, "confidence high (m + se)": m + z * se,
                    "action": act})
    policy = pd.DataFrame(pol).sort_values("experience (days)", ascending=False)
    out = pd.DataFrame({"state": states["state"].to_numpy(), "pred_mean": mean_out, "se": se_out,
                        "lcb": lcb}, index=feat.index)
    out["action"] = np.select([action > 0, action < 0], ["long", "short"], "cash")
    out["pred_sign"] = np.where(action != 0, action, np.where(mean_out > 0, 1.0, -1.0))
    out["predicted"] = valid
    out["valid"] = valid
    out["accepted"] = valid & (action != 0)
    out["y"] = y
    out["fwd_ret"] = feat["fwd_ret"].to_numpy()
    out["vol_pct"] = feat["vol_pct"].to_numpy()
    return out, policy
