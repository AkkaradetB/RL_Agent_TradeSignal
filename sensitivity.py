"""Sensitivity analysis: change one setting at a time and re-run the whole walk-forward pipeline.

    python sensitivity.py        -> results/sensitivity.csv

Each row changes ONE setting from the base configuration (the gate stays as tuned on 2000-2012).
Scored on validation 2013-17, test 2023-24 and test 2024-25 ($10k futures backtest, final value).
"""
from __future__ import annotations

import os
from dataclasses import replace

import numpy as np
import pandas as pd

from run import DATA, OUT, fit_all
from src.backtest import futures_backtest, signal_positions
from src.config import FUTURES_SPEC, Config
from src.data import load_cross_assets, load_nasdaq
from src.evaluate import metrics, period

BASE = replace(Config(h=5), r_gate=0.45, t_min=1.0)   # gate chosen by tuning on 2000-2012
CASES = [
    ("base (as reported)", {}),
    ("confidence z = 0 (trade on the mean alone)", {"rl_confidence_z": 0.0}),
    ("confidence z = 0.5", {"rl_confidence_z": 0.5}),
    ("confidence z = 1.5", {"rl_confidence_z": 1.5}),
    ("confidence z = 2.0", {"rl_confidence_z": 2.0}),
    ("cost c = 0 (no cost in the reward)", {"rl_cost": 0.0}),
    ("cost c = 0.05", {"rl_cost": 0.05}),
    ("cost c = 0.10", {"rl_cost": 0.10}),
    ("prior 5 pseudo-days", {"rl_prior_n": 5.0}),
    ("prior 50 pseudo-days", {"rl_prior_n": 50.0}),
    ("decay 0.99 (~5-month memory)", {"rl_decay": 0.99}),
    ("decay 1.0 (never forget)", {"rl_decay": 1.0}),
    ("horizon h = 1 day", {"h": 1}),
    ("horizon h = 10 days", {"h": 10}),
    ("memory model without its gate", {"gating": False}),
]
WINDOWS = ("validation", "test_2023_2024", "test")


def main():
    close = load_nasdaq(DATA)
    cross = load_cross_assets(DATA)
    rows = []
    for name, change in CASES:
        cfg = replace(BASE, **change)
        _, mem, _, rl, policy, _ = fit_all(close, cross, cfg)
        row = {"case": name}
        for w in WINDOWS:
            win = period(mem, w)
            win = win[win["valid"]]
            px = close.reindex(win.index)
            r = futures_backtest(px, signal_positions(rl.reindex(win.index), cfg.h), FUTURES_SPEC)
            m = metrics(period(rl, w))
            row[f"{w} final $"] = round(r["final_equity"], 2)
            row[f"{w} sharpe"] = round(r["sharpe"], 3)
            row[f"{w} max drawdown"] = round(r["max_drawdown"], 3)
            row[f"{w} hit rate"] = round(m.get("hit_rate", np.nan), 3)
        row["states long/short/cash at end"] = "/".join(str(int((policy["action"] == a).sum()))
                                                       for a in ("long", "short", "cash"))
        rows.append(row)
        print(f"{name:45s} " + "  ".join(f"{w}: ${row[f'{w} final $']:>9,.0f}" for w in WINDOWS), flush=True)
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "sensitivity.csv"), index=False)
    print("written results/sensitivity.csv")


if __name__ == "__main__":
    main()
