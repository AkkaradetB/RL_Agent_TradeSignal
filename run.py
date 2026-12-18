"""Nasdaq-100 RL trading agent (momentum + memory model), 5-day horizon.

    python run.py              full pipeline: train -> validate -> test -> $10k futures backtest
    python run.py --check      no-look-ahead check (decisions must not change when future data is removed)
    python run.py --dashboard  rebuild dashboard.html from the existing results/ (no re-run)
    python run.py --extended   NDX + AXON + Gold study: rebuild report.html from the trained
                               extended_study/results/run_cache.pkl (no retraining)
    python run.py --extended --retrain   retrain that study from scratch (~10 min, overwrites the cache)

All outputs go to results/.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from src.backtest import futures_backtest, signal_positions
from src.baselines import run_buy_and_hold, run_grid_trading, run_mean_reversion, run_trend_rule
from src.config import FUTURES_SPEC, SPLITS, Config
from src.dashboard import build_dashboard
from src.data import load_cross_assets, load_nasdaq
from src.evaluate import metrics, period
from src.features import build_features
from src.memory_model import run_memory_model, tune_gate
from src.rl_agent import rl_states, run_rl_agent

# Windows consoles default to cp1252, which cannot print σ or ·; force UTF-8 output.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "results")
DASHBOARD = os.path.join(HERE, "dashboard.html")
EXTENDED = os.path.join(HERE, "extended_study")


class Timer:
    def __init__(self):
        self.rows = []

    def __call__(self, label):
        t0 = time.perf_counter()
        timer = self

        class _T:
            def __enter__(self):
                print(f"  ... {label}", flush=True)

            def __exit__(self, *a):
                dt = time.perf_counter() - t0
                timer.rows.append({"step": label, "seconds": round(dt, 2)})
                print(f"      done in {dt:.1f}s", flush=True)
        return _T()


def fit_all(close, cross, cfg, timer=None, snapshot=None):
    """Features -> memory model -> RL agent -> baselines (one walk-forward pass)."""
    t = timer or (lambda label: _Null())
    with t("build causal features"):
        feat = build_features(close, cfg, cross)
    with t("memory model walk-forward"):
        mem, info = run_memory_model(feat, cfg)
    with t("RL agent walk-forward"):
        st = rl_states(feat, mem, cfg)
        rl, policy = run_rl_agent(feat, st, cfg, snapshot_date=snapshot)
    with t("baselines (buy & hold, trend rule, mean reversion, grid trading)"):
        base = {"trend": run_trend_rule(feat, cfg), "bh": run_buy_and_hold(feat),
                "mr": run_mean_reversion(feat, cfg), "grid": run_grid_trading(feat, cfg)}
    return feat, mem, info, rl, policy, base


class _Null:
    def __enter__(self):
        pass

    def __exit__(self, *a):
        pass


def main_run():
    os.makedirs(OUT, exist_ok=True)
    timer = Timer()
    t_all = time.perf_counter()

    print("\n[1] Load data")
    close = load_nasdaq(DATA)
    cross = load_cross_assets(DATA)
    for name, (a, b) in SPLITS.items():
        s = close.loc[a:b]
        print(f"  {name:16s} {s.index[0].date()} -> {s.index[-1].date()}  {len(s):5d} days")

    print("\n[2] Train: tune the memory model's gate on 2000-2012 only")
    with timer("tune gate (9 settings)"):
        cfg, grid = tune_gate(close, Config(h=5), cross)
    grid.to_csv(os.path.join(OUT, "tuning_grid_train.csv"), index=False)
    print(f"  chosen: r_gate={cfg.r_gate}, t_min={cfg.t_min}")

    print("\n[3] Walk forward through 2000-2025 (learning every day, no look-ahead)")
    test_end = SPLITS["test"][1]
    feat, mem, info, rl, policy, base = fit_all(close, cross, cfg, timer, snapshot=test_end)
    trend, bh, mr, grid = base["trend"], base["bh"], base["mr"], base["grid"]
    print(f"  memory clusters alive at the end: {info['clusters_alive']} "
          f"(created {info['created']}, removed {info['removed']}, merged {info['merged']}, aged {info['aged']})")

    # ---- forecast-quality metrics per split
    rows = []
    for split in ("train", "validation", "test_2023_2024", "test"):
        for name, run in (("RL agent (momentum + memory model)", rl), ("memory model alone", mem),
                          ("trend rule (200-day avg)", trend), ("buy and hold", bh),
                          ("mean-reversion rule", mr), ("grid trading", grid)):
            rows.append({"split": split, "model": name, **metrics(period(run, split))})
    mt = pd.DataFrame(rows)
    mt.to_csv(os.path.join(OUT, "metrics_by_split.csv"), index=False)
    print("\n[4] Forecast quality (y = 5-day move in σ units)")
    show = mt[mt["split"].isin(["validation", "test_2023_2024", "test"])][
        ["split", "model", "coverage", "n_trades", "hit_rate", "mean_signed_outcome"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ---- $10k futures backtests on validation and test windows
    print("\n[5] $10,000 Micro Nasdaq-100 futures backtest")
    bt_rows, curves = [], {}
    with timer("futures backtests"):
        for split in ("validation", "test_2023_2024", "test"):
            win = period(mem, split)
            win = win[win["valid"]]
            px = close.reindex(win.index)
            strategies = {
                "RL agent (momentum + memory model)": (signal_positions(rl.reindex(win.index), cfg.h), False),
                "memory model alone (long/short)": (signal_positions(win, cfg.h), False),
                "memory model alone (long only)": (signal_positions(win, cfg.h, long_only=True), False),
                "trend rule (200-day avg)": (signal_positions(trend.reindex(win.index), 1), False),
                "mean-reversion rule": (signal_positions(mr.reindex(win.index), cfg.h), False),
                "grid trading": (grid["pred_sign"].reindex(win.index).fillna(0).to_numpy(), False),
                "buy and hold": (np.ones(len(win)), True),
            }
            for name, (pos, monthly) in strategies.items():
                r = futures_backtest(px, pos, FUTURES_SPEC, rebalance_monthly=monthly)
                bt_rows.append({"split": split, "strategy": name, "start": win.index[0].date(),
                                "end": win.index[-1].date(),
                                **{k: v for k, v in r.items() if k not in ("equity", "held")}})
                curves.setdefault(split, {})[name] = r["equity"]
                if split == "test":
                    if name.startswith("RL"):
                        rl_held = r["held"]
    bt = pd.DataFrame(bt_rows)
    bt.to_csv(os.path.join(OUT, "backtest_results.csv"), index=False)
    pd.DataFrame(curves["test"]).rename_axis("date").to_csv(os.path.join(OUT, "equity_curves_test.csv"))
    pd.DataFrame(curves["test_2023_2024"]).rename_axis("date").to_csv(os.path.join(OUT, "equity_curves_test_2023-2024.csv"))
    for split in ("validation", "test_2023_2024", "test"):
        a, b = SPLITS[split]
        print(f"\n  {split} ({a[:4]}-{b[:4]}), start $10,000:")
        print(bt[bt["split"] == split][["strategy", "final_equity", "total_return", "sharpe",
                                        "max_drawdown", "trades", "time_in_market"]]
              .to_string(index=False, float_format=lambda v: f"{v:,.3f}"))

    # ---- decisions log and learned policy
    test_rl = period(rl, "test")
    dec = pd.DataFrame({
        "close": close.reindex(test_rl.index),
        "state": test_rl["state"],
        "value_mean_m (σ)": test_rl["pred_mean"],
        "std_error_se": test_rl["se"],
        "action_today": test_rl["action"],
        "contracts_held": rl_held.reindex(test_rl.index),
        "realised_5d_move_y (σ)": test_rl["y"],
    }).rename_axis("date")
    dec.to_csv(os.path.join(OUT, "rl_decisions_test.csv"))
    tm = period(mem, "test")
    mdec = pd.DataFrame({
        "close": close.reindex(tm.index),
        "signal": np.where(tm["accepted"], np.where(tm["pred_sign"] > 0, "up", "down"), "none"),
        "gate_result": tm["reason"],
        "distance_to_cluster": tm["dist"], "similarity_radius": tm["radius"],
        "cluster_mean_outcome (σ)": tm["pred_mean"], "t_stat": tm["tstat"],
        "P(hit rate > 0.5)": tm["util_p"], "clusters_in_memory": tm["mem_size"],
        "realised_5d_move_y (σ)": tm["y"],
    }).rename_axis("date")
    mdec.to_csv(os.path.join(OUT, "memory_model_decisions_test.csv"))
    print("\n  Memory model gate on test days:", mdec["gate_result"].value_counts().to_dict())
    pol = policy
    pol.to_csv(os.path.join(OUT, f"rl_policy_{test_end}.csv"), index=False)
    print(f"\n[6] Learned policy at {test_end}: {len(pol)} visited states -> "
          f"{(pol['action'] == 'long').sum()} long, {(pol['action'] == 'short').sum()} short, "
          f"{(pol['action'] == 'cash').sum()} cash")
    print(pol.head(10).to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    print("\n  Last 5 test-day decisions:")
    print(dec.tail(5)[["close", "state", "value_mean_m (σ)", "action_today"]]
          .to_string(float_format=lambda v: f"{v:,.3f}"))

    timer.rows.append({"step": "TOTAL", "seconds": round(time.perf_counter() - t_all, 2)})
    pd.DataFrame(timer.rows).to_csv(os.path.join(OUT, "runtime.csv"), index=False)
    pd.Series(asdict(cfg)).to_csv(os.path.join(OUT, "config_used.csv"), header=["value"])
    print(f"\nTotal runtime {timer.rows[-1]['seconds']:.0f}s. Outputs written to {OUT}")
    print(f"Dashboard written to {build_dashboard(OUT, DASHBOARD)}")
    return 0


def main_dashboard():
    print(f"Dashboard written to {build_dashboard(OUT, DASHBOARD)}")
    return 0


def main_extended(retrain: bool = False):
    """Run the extended NDX + AXON + Gold study on its trained package in extended_study/.
    Default: load results/run_cache.pkl and rebuild the report. --retrain: run everything again."""
    script = os.path.join(EXTENDED, "vol_selective.py")
    cache = os.path.join(EXTENDED, "results", "run_cache.pkl")
    if not retrain and not os.path.exists(cache):
        print(f"No trained cache at {cache}: run `python run.py --extended --retrain` first")
        return 1
    print("Retraining the extended study (about 10 minutes)..." if retrain
          else f"Loading the trained study from {cache}", flush=True)
    # Separate process: the cache was pickled by vol_selective.py run as a script.
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    rc = subprocess.call([sys.executable, script, "all" if retrain else "report"], cwd=EXTENDED, env=env)
    if rc != 0:
        return rc
    shutil.copyfile(os.path.join(EXTENDED, "results", "report.html"), os.path.join(HERE, "report.html"))
    print(f"Report written to {os.path.join(HERE, 'report.html')}")
    return 0


def main_check():
    """No look-ahead: cut every data file at a date, rerun, and compare decisions up to the cut.
    Decisions must be identical: the model never used data it would not have had on that day."""
    cfg = replace(Config(h=5), r_gate=0.55, t_min=1.0)
    close = load_nasdaq(DATA)
    cross = load_cross_assets(DATA)
    cut = pd.Timestamp("2016-06-30")
    print(f"Run 1: all data to 2025. Run 2: every file cut at {cut.date()}.")
    _, mem_a, _, rl_a, _, _ = fit_all(close, cross, cfg)
    cross_b = {k: (kind, s.loc[:cut]) for k, (kind, s) in cross.items()}
    _, mem_b, _, rl_b, _, _ = fit_all(close.loc[:cut], cross_b, cfg)
    stop = close.loc[:cut].index[-1 - cfg.h]      # y at day t needs the close at t+h
    ok = True
    for name, a, b, cols in (("memory model", mem_a, mem_b, ["accepted", "pred_sign"]),
                             ("RL agent", rl_a, rl_b, ["accepted", "pred_sign", "action"])):
        same = a.loc[:stop, cols].fillna(-999).equals(b.loc[:stop, cols].fillna(-999))
        print(f"[{'PASS' if same else 'FAIL'}] {name}: decisions up to {stop.date()} are unchanged")
        ok &= same
    print("ALL PASS" if ok else "CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="run the no-look-ahead check only")
    ap.add_argument("--dashboard", action="store_true",
                    help="rebuild dashboard.html from the existing results/ only")
    ap.add_argument("--extended", action="store_true",
                    help="NDX + AXON + Gold study: rebuild report.html from the trained cache in extended_study/")
    ap.add_argument("--retrain", action="store_true", help="with --extended: retrain instead of loading the cache")
    a = ap.parse_args()
    if a.retrain and not a.extended:
        ap.error("--retrain only applies with --extended")
    if a.extended:
        sys.exit(main_extended(a.retrain))
    sys.exit(main_check() if a.check else main_dashboard() if a.dashboard else main_run())
