"""All settings in one place. Values are the ones used for the reported results."""
from __future__ import annotations

from dataclasses import dataclass

# Chronological splits. The model is walk-forward: it reads every day in order and keeps learning,
# but each split has one job.
SPLITS = {
    "train": ("2000-01-01", "2012-12-31"),           # tune the memory model's gate (grid search)
    "validation": ("2013-01-01", "2017-12-31"),      # check the model on unseen years, no retuning
    "online_learning": ("2018-01-01", "2023-12-31"),  # not scored: the agent keeps learning day by day
    "test": ("2024-01-01", "2025-12-31"),            # final out-of-sample test and $10k backtest
}
# Extra test window, scored and backtested the same way (overlaps the main test in 2024).
# Nothing is tuned on it: settings come from 2000-2012 only.
SPLITS["test_2023_2024"] = ("2023-01-01", "2024-12-31")


@dataclass(frozen=True)
class Config:
    h: int = 5                      # decision horizon: each trade is held for 5 trading days

    # ---- features (all causal: row t uses closes up to t)
    window: int = 20                # 20-day price-shape window ...
    n_seg: int = 5                  # ... summarised as 5 segments of 4 days
    trend_window: int = 60          # 60-day trend
    lam_fast: float = 0.94          # EWMA decay, fast volatility (σ used to scale everything)
    lam_slow: float = 0.99          # EWMA decay, slow volatility
    vol_rank_window: int = 756      # ~3 years for the volatility-level percentile
    std_min_periods: int = 252      # causal standardisation warm-up
    vol_targeting: bool = True      # normalise returns by EWMA volatility
    vol_features: bool = True       # include vol ratio / vol level
    context_weight: float = 0.4     # distance weight of trend / vol features vs the price shape
    indicators: bool = True         # MACD, RSI, Stochastic features in the memory model
    indicator_weight: float = 0.5
    mean_reversion: bool = True     # stretch-from-average features
    mr_weight: float = 0.5
    mr_window: int = 20
    mr_long_window: int = 50
    cross_assets: bool = True       # previous-day moves of gold, US bonds, T-bill yield
    cross_weight: float = 0.4
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    rsi_period: int = 14
    stoch_period: int = 14
    stoch_smooth: int = 3

    # ---- memory model (online clustering)
    r_new: float = 0.55             # join nearest cluster if closer than this, else create a new one
    centroid_alpha: float = 0.05
    outcome_decay: float = 0.99
    shadow_decay: float = 0.98
    shadow_min_n: float = 3.0
    var_prior_n: float = 3.0

    # ---- memory model gate (r_gate and t_min are re-picked by tuning on the train split)
    gating: bool = True
    vol_gate: bool = True
    util_gate: bool = True
    r_gate: float = 0.45            # similarity radius (shrinks in high volatility)
    vol_shrink: float = 0.5
    n_min: float = 8.0
    t_min: float = 2.0              # minimum |t-stat| of the cluster's mean outcome
    util_min_obs: float = 4.0
    util_prob: float = 0.6          # require P(hit rate > 0.5 | track record) >= this

    # ---- memory retraction
    retract_remove: bool = True
    retract_merge: bool = True
    retract_age: bool = True
    retract_every: int = 20
    retract_min_obs: float = 8.0
    retract_prob: float = 0.2
    merge_util_prob: float = 0.35
    cusum_delta: float = 0.05
    cusum_h: float = 3.0
    merge_radius: float = 0.2
    max_age: int = 1000
    max_clusters: int = 600

    # ---- RL agent (contextual bandit)
    rl_prior_n: float = 20.0        # pseudo-days of "no edge" per state (shrinks early estimates to 0)
    rl_decay: float = 0.999         # forgetting per update (~4-year memory)
    rl_confidence_z: float = 1.0    # trade only if mean - z·se > cost (z=1 ≈ 84% confident)
    rl_cost: float = 0.02           # trading cost per decision, in σ units

    # ---- non-AI baselines
    trend_ma: int = 200             # trend rule: long above the 200-day average, else cash
    mr_entry_z: float = 1.0         # mean-reversion rule: trade when |Bollinger z20| >= this
    grid_center: int = 20           # grid trading: grid centred on the 20-day average ...
    grid_step_sigma: float = 1.0    # ... one level = 1 daily σ of price ...
    grid_levels: int = 4            # ... full position after 4 levels

    @property
    def retraction(self) -> bool:
        return self.retract_remove or self.retract_merge or self.retract_age


# $10,000 account trading Micro E-mini Nasdaq-100 futures (MNQ): $2 per index point
FUTURES_SPEC = {"contract": "Micro E-mini Nasdaq-100 (MNQ, $2 x index)", "mult": 2.0, "tick": 0.25}
START_CAPITAL = 10_000.0
MARGIN_RATE = 0.06           # initial margin ≈ 6% of contract value
MAX_SINGLE_LEVERAGE = 5.0    # one contract allowed only if its value ≤ 5 × equity
COMMISSION_PER_SIDE = 1.25   # $ per contract per side
SLIPPAGE_TICKS = 1           # ticks lost per contract per side
