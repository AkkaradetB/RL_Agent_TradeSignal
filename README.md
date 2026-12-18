# Nasdaq-100 RL Trading Agent (momentum + memory model)

A reinforcement-learning agent decides each day whether to be **long, in cash or short** on the Nasdaq-100 for the next **5 trading days**. It trades one Micro E-mini Nasdaq-100 futures contract (MNQ) from a $10,000 account. Its state includes the daily signal of a **selective memory model**, which also runs on its own as a second AI model. Both are compared with four non-AI baselines: **buy & hold**, a **200-day trend rule**, a **mean-reversion rule** and **grid trading**. Every model uses the same **5-day window**: one decision covers the next 5 trading days.

**Test result (2 Jan 2024 – 31 Dec 2025, out of sample):**

| Strategy | $10,000 becomes | Sharpe | Max drawdown | Trades |
|---|---|---|---|---|
| **RL agent (momentum + memory model)** | **$28,772** | 1.29 | −51.7% | 12 |
| Buy & hold (baseline) | $27,410 | 1.21 | −47.8% | 1 |
| Trend rule, 200-day average (baseline) | $25,776 | 1.40 | −30.8% | 2 |
| Memory model alone, long/short | $21,968 | 1.46 | −25.7% | 39 |
| Memory model alone, long only | $21,856 | 1.42 | −24.3% | 27 |
| Grid trading (baseline) | $15,907 | 0.69 | −37.9% | 20 |
| Mean-reversion rule (baseline) | $7,424 | 0.18 | −55.7% | 22 |

The full pipeline runs in about 3 seconds on a laptop.

---

## 1. Quick start

Requires Python 3.10 or newer.

```bash
pip install -r requirements.txt
python run.py            # train -> validate -> test -> backtest; writes results/ and dashboard.html
python run.py --dashboard  # rebuild dashboard.html from the existing results/ (no re-run)
python run.py --extended   # NDX + AXON + Gold study: rebuild report.html from its trained cache (~1 min)
python run.py --check    # no-look-ahead check (should print ALL PASS)
python sensitivity.py     # one-setting-at-a-time sensitivity analysis -> results/sensitivity.csv (~1 min)
```

Running `python run.py` reproduces every number in this README exactly. The pipeline is deterministic: it has no random seeds.

---

## 2. Folder layout

```
RL_Agent_Submission/
├── run.py                  entry point: full pipeline, --check, --dashboard or --extended
├── dashboard.html          interactive results dashboard, written by run.py (open in a browser)
├── sensitivity.py          changes one setting at a time and re-runs everything
├── requirements.txt        numpy, pandas
├── src/
│   ├── config.py           all settings and the data splits
│   ├── data.py             loads the split CSVs and joins them in date order
│   ├── features.py         causal features, MACD/RSI, and the 5-day target y
│   ├── memory_model.py     online pattern memory + 3-check gate + gate tuning
│   ├── rl_agent.py         RL agent: state, action, reward, value, policy
│   ├── baselines.py        buy & hold, trend rule, mean reversion, grid trading
│   ├── backtest.py         $10k futures account with costs
│   ├── evaluate.py         hit rate, coverage, average outcome
│   └── dashboard.py        builds dashboard.html from the CSVs in results/
├── data/
│   ├── train/              nasdaq100_2000-2012.csv       3,269 days
│   ├── validation/         nasdaq100_2013-2017.csv       1,259 days
│   ├── online_learning/    nasdaq100_2018-2023.csv       1,510 days
│   ├── test/               nasdaq100_2024-2025.csv         502 days
│   └── cross_assets/       gold futures, US bonds (IEF), 3-month T-bill yield
├── docs/
│   └── RL_AGENT_EXPLAINED.md   full explanation of the agent
├── slides/
│   └── presentation_slides.pdf the slides used in the 8-minute video
├── results/                written by run.py (see section 6)
└── extended_study/         earlier, wider study: NDX + AXON + Gold, trained cache (see section 9)
```

---

## 3. Data

| File | Source | Content |
|---|---|---|
| `nasdaq100_*.csv` | FRED, series NASDAQ100 | Daily close of the Nasdaq-100 index, 3 Jan 2000 – 31 Dec 2025, 6,540 trading days |
| `cross_assets/gold_futures.csv` | Investing.com, Gold Futures | Daily close |
| `cross_assets/us_bond_ief_total_return.csv` | Yahoo Finance, IEF adjusted close | 7–10-year US Treasuries, total return |
| `cross_assets/us_tbill_3m_yield.csv` | Yahoo Finance, ^IRX | 3-month T-bill yield, in % |

All files use `date,value` columns.

### Splits

| Split | Period | Role |
|---|---|---|
| **Train** | 2000–2012 | The memory model's gate is tuned here: a 3 × 3 grid, choosing the best hit rate with 10–20% coverage. Nothing else is tuned. |
| **Validation** | 2013–2017 | Check on unseen years. No retuning. |
| **Online learning** | 2018–2023 | Not scored. The agent keeps learning day by day, as it would in live use. |
| **Test** | 2024–2025 | Final out-of-sample test and $10k backtest. |
| **Extra test** | 2023–2024 | A second two-year test window, scored and backtested the same way. Nothing is tuned on it. It overlaps the main test in 2024. Its 2023 data sit in the online-learning file. |

The model **walks forward** through all 26 years in date order, so `data.py` joins the four files back together. On any day it uses only what was known at that day's close (see section 7).

---

## 4. How it works

### 4.1 Objective

Each day *t* the agent picks an action *a* ∈ {long, cash, short} and holds it for *h* = 5 days. It maximises the expected reward after costs:

```
y_t = log(P_{t+5} / P_t) / (σ_t · √5)       # 5-day move in volatility units (σ = EWMA vol, λ = 0.94)

reward(long)  =  y_t − c
reward(short) = −y_t − c                    # c = 0.02 σ (trading cost)
reward(cash)  =  0
```

### 4.2 The memory model (`memory_model.py`): AI model 1, and an input to the RL state

The memory model forecasts the direction of the next **5 days** (y > 0 or y < 0). It is used in two ways:
- **On its own:** it goes long on an "up" signal and short on a "down" signal, holds for 5 days, and stays in cash when it abstains.
- **Inside the RL agent:** its signal is one of the four parts of the agent's state.

How it works, step by step:

1. **Features**
   - 20-day price shape (5 segments, in σ units), 60-day trend and volatility ratio/level;
   - MACD, RSI and Stochastic;
   - mean-reversion stretch;
   - the previous day's moves in gold, bonds and the T-bill yield.
2. **Pattern memory.** Online clusters. Each cluster stores the average 5-day outcome that followed it.
3. **Gate.** A forecast is issued only if all three checks pass:
   - **similarity:** the radius shrinks in high volatility;
   - **confidence:** |t-stat| ≥ t_min;
   - **utility:** the cluster's track record is good (Beta posterior).
4. **Retraction.** Patterns that stop working are removed, merged or aged out.

The output is a daily signal: **up / down / none**.

| Setting | Value | How chosen |
|---|---|---|
| Similarity radius `r_gate` | 0.45 | Tuned on 2000–2012 (grid 0.35 / 0.45 / 0.55) |
| Minimum \|t-stat\| `t_min` | 1.0 | Tuned on 2000–2012 (grid 1.0 / 1.5 / 2.0) |
| Utility | P(hit rate > 0.5) ≥ 0.6 | Fixed |
| Window | 20-day shape, 60-day trend, 5-day outcome | Fixed |

On the 502 test days, the gate **accepted 186** and abstained on the rest:
- 189 were novel patterns;
- 108 had low confidence;
- 19 had a poor track record.

### 4.3 The RL agent (`rl_agent.py`): a contextual bandit

The memory model gives an opinion. The RL agent decides whether that opinion, together with momentum indicators, is worth acting on. It is a **contextual bandit**, a one-step RL problem (γ = 0). One Micro contract does not move the Nasdaq-100, so today's action does not change tomorrow's state: there is nothing to plan ahead for, only the next reward.

#### State *s*: 54 situations = 2 × 3 × 3 × 3, all known at the day's close

| Part | Values | Rule |
|---|---|---|
| MACD (12, 26, 9) | bullish / bearish | MACD histogram > 0 is bullish: MACD is above its signal line |
| RSI (14) | oversold / neutral / overbought | RSI < 30 / 30–70 / > 70 |
| 20-day momentum | up / flat / down | log(P<sub>t</sub> / P<sub>t−20</sub>) / (σ<sub>t</sub>·√20) > +1 / between / < −1 |
| Memory model | up / down / none | Its 5-day forecast if the gate accepted it, otherwise none |

Example state: `MACD bearish · RSI neutral · momentum flat · model up`. Through 2025 the agent saw 31 of the 54 states. The other 23, for example "RSI oversold while momentum is up", never happened.

#### Action *a*

| Action | Position | Held |
|---|---|---|
| **long** | +1 Micro E-mini Nasdaq-100 contract per ~$ of equity ($2 per index point) | 5 trading days |
| **cash** | no position | — |
| **short** | −1 contract | 5 trading days |

A new decision is made every day. The latest long or short decision is held for 5 days unless a newer one replaces it.

#### Reward *r*: in volatility units, after costs

```
y_t = log(P_{t+5} / P_t) / (σ_t · √5)    σ_t = EWMA daily volatility, λ = 0.94
c   = 0.02                                trading cost in σ units

r(long)  =  y_t − c
r(short) = −y_t − c
r(cash)  =  0
```

Scaling by σ makes a calm year and a crash year comparable: y ≈ +1 means "the market rose by a normal 5-day amount".

#### Value: what the agent learns per state

For each state *j* it keeps three decayed sums of past outcomes: weight *w*, Σy and Σy². Decay is d = 0.999 per update, about a 4-year memory. From these:

```
m_j  = Σy / (w + 20)                              mean outcome, shrunk to 0 by 20 "no-edge" pseudo-days
var  = (Σy² + 20·1) / (w + 20) − m_j²             prior variance 1
se_j = sqrt(var / (w + 20))                       standard error of m_j
```

Because *r(long)* = *y* − *c* and *r(short)* = −*y* − *c*, one estimate *m* of *y* values all three actions.

#### Policy π

```
if   m − z·se >  c : LONG        (z = 1: ~84% one-sided confidence the trade beats cash)
elif −m − z·se > c : SHORT
else               : CASH
```

#### Training: walk-forward, online, no look-ahead

1. Go through the days from 2000 to 2025 in order.
2. At the close of day *t*, first **learn**: add the outcome *y*<sub>s</sub> of every past day *s* with *s* + 5 ≤ *t*. These are exactly the outcomes now known.
3. Then **act**: find today's state, compute *m* and *se*, and apply the policy.
4. **Counterfactual learning.** The agent learns from every day, including days it stayed in cash. One observed *y* tells it what long, short and cash would each have earned.

| Data | Use |
|---|---|
| 2000–2012 (train) | The agent learns. The memory model's gate is tuned here: the only tuning in the system. |
| 2013–2017 (validation) | Keeps learning; scored |
| 2018–2023 | Keeps learning; not scored |
| 2024–2025 (test) | Keeps learning day by day, as it would live; scored and backtested |

#### Worked example: 3 Jan 2024

| Step | Value |
|---|---|
| State | MACD bearish · RSI neutral · momentum flat · **model up** |
| Learned value | m = +0.180σ, se = 0.067 |
| Check | m − se = 0.113 > c = 0.02 → **LONG** for 5 days |
| Outcome | y = +1.27σ: the Nasdaq rose over the next 5 days |

#### What it learned (policy at 31 Dec 2025, `results/rl_policy_2025-12-31.csv`)

- 31 states seen: **12 long, 1 short, 18 cash**.
- In the test it was long on 389 days, short on 2 and in cash on 111.
- **Buys dips.** "MACD bearish · RSI oversold · momentum down" → long; it has the highest value, +0.40σ. "Momentum down, RSI neutral" → long, +0.22σ.
- **Avoids chasing.** When RSI is overbought it stays in cash in 9 of the 10 such states.
- **Its one short:** "MACD bullish · RSI neutral · momentum down · model none" (−0.27σ), a failed rally inside a fall.
- **Seldom-seen states stay in cash.** The 20-day prior keeps *m* near 0 until there is evidence, for example "RSI oversold · momentum flat" with only 5 days of experience.

### 4.4 Baselines (`baselines.py`)

None of these learn. Their settings are textbook defaults, not tuned.

| Baseline | Rule | Holding |
|---|---|---|
| **Buy & hold** | Always long; the contract count is resized monthly | — |
| **Trend rule** | Long when the close is above its 200-day average, otherwise cash | Re-checked daily |
| **Mean-reversion rule** | z20 = (close − 20-day average) / 20-day std. If z20 ≤ −1, go long; if z20 ≥ +1, go short (a bet on a bounce back to the average); otherwise no trade. | 5 days, like the RL agent |
| **Grid trading** | Grid lines every 1 daily σ of price around the 20-day average. For each level below the centre, hold +¼ of a full long; for each level above, −¼ (full position at 4 levels). It buys dips and sells rallies in steps. | Rebalanced daily |

### 4.5 Backtest (`backtest.py`)

- $10,000 start, Micro E-mini Nasdaq-100 at $2 per index point, marked to market daily.
- Costs per contract per side: $1.25 commission plus 1 tick ($0.50) of slippage.
- Margin is 6% of contract value. One contract is allowed when its value is at most 5 × equity.
- Maximum leverage reached in the test was 3.3×.

---

## 5. Results

### Test, 2024–2025

| Strategy | Final $ | CAGR | Sharpe | Max DD | Trades | In market |
|---|---|---|---|---|---|---|
| RL agent | 28,772 | 70.0% | 1.29 | −51.7% | 12 | 96.8% |
| Buy & hold | 27,410 | 65.9% | 1.21 | −47.8% | 1 | 100% |
| Trend rule | 25,776 | 60.9% | 1.40 | −30.8% | 2 | 90.8% |
| Memory model, long/short | 21,968 | 48.4% | 1.46 | −25.7% | 39 | 66.9% |
| Memory model, long only | 21,856 | 48.1% | 1.42 | −24.3% | 27 | 62.9% |
| Grid trading | 15,907 | 26.2% | 0.69 | −37.9% | 20 | 56.4% |
| Mean-reversion rule | 7,424 | −13.9% | 0.18 | −55.7% | 22 | 70.9% |

The agent's daily actions in the test were **389 long, 2 short and 111 cash**.

**Forecast quality.** *y* is the 5-day move in σ units; "Hit rate" is the share of trades in the right direction.

| Split | Model | Coverage | Hit rate | Avg outcome (σ) |
|---|---|---|---|---|
| Train | Memory model alone | 14.8% | 57.6% | +0.127 |
| Validation | RL agent | 60.3% | 61.3% | +0.155 |
| Validation | Memory model alone | 21.7% | 48.4% | −0.037 |
| Test | RL agent | 78.1% | **64.7%** | **+0.195** |
| Test | Memory model alone | 36.8% | 58.5% | +0.124 |
| Test | Trend rule | 90.7% | 62.5% | +0.170 |
| Test | Buy & hold | 100% | 62.4% | +0.155 |
| Test | Mean-reversion rule | 58.1% | 48.8% | +0.048 |
| Test | Grid trading | 85.5% | 45.6% | +0.012 |

### Extra test, 2023–2024

| Strategy | Final $ | CAGR | Sharpe | Max DD | Trades | In market |
|---|---|---|---|---|---|---|
| **RL agent** | **31,158** | 76.9% | 2.15 | −16.9% | 19 | 95.8% |
| Buy & hold | 30,297 | 74.4% | 2.03 | −19.0% | 1 | 100% |
| Memory model, long/short | 30,048 | 73.7% | 2.18 | −16.0% | 37 | 79.3% |
| Memory model, long only | 28,633 | 69.6% | 2.13 | −14.9% | 25 | 73.5% |
| Trend rule | 27,348 | 65.7% | 1.68 | −21.1% | 3 | 96.4% |
| Grid trading | 13,769 | 17.4% | 0.57 | −41.5% | 18 | 60.6% |
| Mean-reversion rule | 6,766 | −17.8% | −0.14 | −49.8% | 18 | 63.1% |

| Model | Coverage | Hit rate | Avg outcome (σ) |
|---|---|---|---|
| RL agent | 78.1% | **64.8%** | +0.262 |
| Memory model alone | 42.2% | 61.8% | **+0.264** |
| Trend rule | 96.4% | 61.8% | +0.223 |
| Buy & hold | 100% | 62.9% | +0.250 |
| Mean-reversion rule | 59.2% | 48.5% | +0.015 |
| Grid trading | 88.4% | 46.4% | −0.006 |

- In 2023–24 the RL agent had the highest final value and **beat buy & hold with a smaller drawdown** (−16.9% vs −19.0%). 84% of its trades were profitable.
- The memory model alone did well here: $30,048, with the best Sharpe (2.18).

### Validation, 2013–2017, $10k backtest

| RL agent | Memory model (long/short) | Memory model (long only) | Trend rule | Mean reversion | Grid trading | Buy & hold |
|---|---|---|---|---|---|---|
| $16,550 | $10,173 | $10,498 | $16,004 | $13,169 | $12,793 | $17,298 |

- The RL agent beat the trend rule but not buy & hold here. Its drawdown was lower: −10.3% vs −11.1%.
- **The memory model alone was about break-even in 2013–17**, with a 48.4% hit rate. The RL agent turned its signal into a useful input by combining it with MACD, RSI and momentum.

### Honest reading

- The memory model alone has the **best Sharpe ratio (1.46) and the smallest drawdown (−25.7%)** in the test, but it is in the market only 67% of the time, so it makes less money. It did not work in validation.
- The RL agent is mostly a **better-timed long** position. It goes long in 12 of the 31 states it has seen.
- It **beat buy & hold in 2023–24 and 2024–25**, but **not in 2013–17**.
- The two rules that **trade against the trend did worst** in every period. Grid trading ended at $15,907 and mean reversion lost money ($7,424): in a strongly rising market, shorting rallies is costly. Grid trading had the smallest validation drawdown (−7.7%).
- The agent's drawdown (−51.7%) is the second largest, after mean reversion (−55.7%). The trend rule (Sharpe 1.40) and the memory model alone (Sharpe 1.46) both have better risk-adjusted returns.

---

## 6. Outputs (`results/`)

| File | What it is |
|---|---|
| `tuning_grid_train.csv` | The 9 gate settings scored on 2000–2012; the chosen one is flagged |
| `metrics_by_split.csv` | Coverage, hit rate and average outcome for every model and split |
| `backtest_results.csv` | $10k backtest for validation, the 2023–24 test and the 2024–25 test: final $, CAGR, Sharpe, drawdown, trades, costs, leverage |
| `equity_curves_test.csv` | Daily account value of each strategy in 2024–25 |
| `equity_curves_test_2023-2024.csv` | The same for the extra 2023–24 test |
| `rl_decisions_test.csv` | **RL daily decision log:** state, value *m*, *se*, action, contracts held, realised *y* |
| `memory_model_decisions_test.csv` | **Memory-model daily log:** signal, gate result (accepted / novel pattern / low confidence / poor track record), distance, radius, t-stat, utility, memory size, realised *y* |
| `rl_policy_2025-12-31.csv` | The learned policy: every visited state, its experience, value and action |
| `sensitivity.csv` | Final $, Sharpe, drawdown and hit rate for 15 one-at-a-time setting changes (confidence z, cost c, prior, decay, horizon, gate off) |
| `runtime.csv` | Seconds per pipeline step |
| `config_used.csv` | Every setting used, after tuning |

---

## 7. No look-ahead

- **Features** use closes up to day *t* only. Standardisation uses an expanding window shifted by one day. Other markets enter with a one-day lag.
- **Learning:** the outcome of day *s* is added to the memory and the agent only once *s* + 5 ≤ *t*.
- **Tuning** looks at 2000–2012 only.
- **`python run.py --check`** cuts every data file at 30 June 2016, re-runs, and confirms that all memory-model and RL decisions before the cut are identical. It should print `ALL PASS`.

---

## 8. Limitations

- One market and one test window of two years. Results depend on the 2024–25 bull market.
- The agent is mostly long, so it does not protect well in a sharp fall; it had the largest drawdown.
- Futures roll costs and financing are not modelled.
- Index data is close-only, so there are no intraday stops.

---

## 9. Extended study: Nasdaq-100, AXON and Gold (`extended_study/`)

`extended_study/` holds the earlier, wider version of the project that `report.html` comes from. It tests the selective memory model and three RL agents on the Nasdaq-100 for the next day and the next 5 days. It also applies the NDX-tuned model, without retuning, to AXON shares and Gold Futures, and runs a synthetic check with planted patterns.

| Path | Content |
|---|---|
| `vol_selective.py` | the full study in one script: features, memory model, RL agents, backtests, report |
| `NASDAQ100.csv` | daily Nasdaq-100 close (FRED) |
| `Download Data - STOCK_US_XNAS_AXON.csv` | AXON daily prices, extra test asset |
| `Gold Futures Historical Data.csv` | Gold Futures daily prices (Investing.com), extra test asset |
| `macro/` | US bonds (IEF), 3-month T-bill yield, US CPI |
| `results/run_cache.pkl` | **the trained run**: the synthetic results and the NDX runs for both horizons (tuned settings, daily decisions, tables), saved by the last full run. AXON and Gold are re-scored from their CSVs with those settings |
| `results/*.csv` | tuning, validation, test, backtest, crisis and regime tables from that run |
| `results/test_2024_now/`, `results/validation_2013_2017/` | the same tables restricted to the test and validation windows |
| `results/run_log.txt` | console log of the last full run, including the self-tests |

Run it on the trained package from the submission root:

```bash
python run.py --extended             # load results/run_cache.pkl, rebuild the report (~1 min, no retraining)
python run.py --extended --retrain   # retrain the whole study from scratch (~10 min, overwrites the cache)
```

Both write `extended_study/results/report.html` and copy it to `report.html` in the submission root. With the cache as shipped, the rebuilt report is identical byte for byte to the one submitted.

`vol_selective.py` can also be run directly from any folder: it always reads its data and trained cache from `extended_study/`. For example, `python extended_study/vol_selective.py selftest` runs the look-ahead and sanity checks only.

`run_cache.pkl` is a Python pickle of pandas objects. Load it only with this project's code and a pandas version close to the one in `requirements.txt`.
