"""$10,000 account trading Micro E-mini Nasdaq-100 futures, marked to market daily."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import (COMMISSION_PER_SIDE, MARGIN_RATE, MAX_SINGLE_LEVERAGE, SLIPPAGE_TICKS,
                     START_CAPITAL)


def signal_positions(run: pd.DataFrame, h: int, long_only: bool = False) -> np.ndarray:
    """Direction held from each close to the next: the latest accepted decision made within the
    last h days (most recent wins), else flat. With h = 5 a trade is held for 5 days unless a newer
    decision replaces it. long_only: short signals become cash."""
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
                     rebalance_monthly: bool = False) -> dict:
    """Daily mark-to-market futures account.

    * When the wanted direction changes: close the old position, open n = floor(equity / (price * mult))
      contracts. If that is 0, one contract is still allowed when its value is <= 5 x equity
      and equity covers the margin; otherwise stay flat.
    * P&L from close t to t+1 = n * direction * mult * (P[t+1] - P[t]).
    * Costs per contract per side = $1.25 commission + 1 tick slippage.
    * rebalance_monthly (buy & hold): resize the contract count on the first trading day of each month.
    * A fractional direction (grid trading, e.g. 0.5 = half position) scales the contract count; the
      count is changed whenever the grid level changes.
    """
    px = close.to_numpy(float)
    n_days = len(px)
    mult, tick = spec["mult"], spec["tick"]
    per_side = COMMISSION_PER_SIDE + SLIPPAGE_TICKS * tick * mult
    eq = np.empty(n_days); eq[0] = start
    held = np.zeros(n_days)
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
        want, size = float(np.sign(raw)), abs(float(raw))    # direction, and fraction of a full position
        target_n = 0
        if want != 0:
            full_n = int(equity // notional)
            target_n = int(round(size * full_n))
            if target_n < 1 and size >= 0.5 and notional <= MAX_SINGLE_LEVERAGE * equity:
                target_n = 1
            if target_n == 0 and want != cur_d:      # can't afford to OPEN; an open position is kept
                want = 0.0
        resize = rebalance_monthly and t > 0 and months[t] != months[t - 1] and want == cur_d and want != 0
        regrid = want != 0 and want == cur_d and size != cur_size and target_n != cur_n   # grid level changed
        if want != cur_d or resize or regrid:
            new_n = target_n
            if want != cur_d:
                traded = cur_n + new_n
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
    return {"equity": eq_s, "held": pd.Series(held, index=close.index),
            "final_equity": final, "total_return": final / start - 1,
            "cagr": (final / start) ** (1 / years) - 1 if final > 0 else -1.0,
            "max_drawdown": float(dd.min()),
            "sharpe": float(rets.mean() / (rets.std() + 1e-12) * math.sqrt(252)),
            "trades": int(len(trades)), "win_rate": float((trades > 0).mean()) if len(trades) else np.nan,
            "costs": costs, "time_in_market": float((held != 0).mean()),
            "days_long": int((held > 0).sum()), "days_short": int((held < 0).sum()),
            "max_leverage": max_lev}
