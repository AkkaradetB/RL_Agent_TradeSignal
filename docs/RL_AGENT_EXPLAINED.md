# The RL agent: state, action, reward, policy and training

**Agent:** "RL agent (momentum + memory model)", Nasdaq-100, 5-day horizon
**Code:** `rl_states()` builds the state and `run_rl_agent()` learns and acts, in [src/rl_agent.py](../src/rl_agent.py)
**All numbers below** come from the saved run in `results/run_cache.pkl`.

---

## 1. What kind of RL it is

It is a **contextual bandit**, which is reinforcement learning with a one-step horizon.

- Each day it sees a **state**, picks an **action**, and gets a **reward** 5 days later.
- Its action doesn't change the next state, because one micro contract doesn't move the Nasdaq. So there is nothing to plan ahead for, and the discount factor is effectively γ = 0.
- That makes a bandit the right tool. A deep Q-network would add parameters and overfitting risk without anything to gain.

**One-line version:** for each market situation, learn whether going long, going short or staying in cash pays after costs, and act only when confident.

---

## 2. State: 54 market situations

The state combines four signals, all known at the day's close:

| Signal | How it's computed | Values |
|---|---|---|
| MACD | MACD(12, 26) against its 9-day signal line | bullish (above) / bearish (below): **2** |
| RSI(14) | 14-day Relative Strength Index | oversold (< 30) / neutral / overbought (> 70): **3** |
| 20-day momentum | 20-day return ÷ (volatility × √20) | up (> +1) / flat / down (< −1): **3** |
| Memory-model signal | the layer-1 model's forecast, if it passed its gate | up / down / none: **3** |

**2 × 3 × 3 × 3 = 54 states.** An example state: `MACD bullish · RSI neutral · momentum up · model up`.

Through 2025 the agent visited 31 of the 54. The rest never happened, for example RSI oversold while momentum is up.

---

## 3. Action: long, cash or short

| Action | Meaning |
|---|---|
| **+1 long** | buy 1 Micro E-mini Nasdaq-100 contract ($2 per index point) |
| **0 cash** | no position |
| **−1 short** | sell 1 contract |

A decision is **held for 5 trading days**. If a newer decision comes in during those 5 days, the newer one wins.

---

## 4. Reward: what each action earns

The reward is measured in volatility units, so a calm week and a crash count on the same scale:

**y<sub>t</sub> = (sum of the next 5 daily log returns) ÷ (σ<sub>t</sub> × √5)**

Here σ<sub>t</sub> is today's volatility, an exponentially weighted average with λ = 0.94.

| Action | Reward |
|---|---|
| long | y<sub>t</sub> − c |
| short | −y<sub>t</sub> − c |
| cash | 0 |

c = 0.02σ is the trading cost, about 2 basis points at 1% daily volatility.

**Why it learns fast:** all three rewards follow from the same outcome y. So each day it learns what long, short **and** cash would have earned, including on days it stayed in cash. This is called counterfactual learning.

---

## 5. What it learns: a value estimate for each state

For each state s it keeps a running, Bayesian estimate of the average outcome y:

- **mean:** m<sub>s</sub> = Σ y ÷ (n<sub>s</sub> + 20)
- **uncertainty:** se<sub>s</sub> = √( variance ÷ (n<sub>s</sub> + 20) )

The **+20** is a prior of 20 imaginary days with no edge. It pulls estimates for rarely seen states toward 0, so a lucky streak isn't trusted.

Old days fade: each update multiplies past weights by **0.999**, which gives an effective memory of about 1,000 observations, roughly 4 years. That lets it adapt when the market changes.

---

## 6. Policy: the decision rule

```
if   m_s − se_s > c :  LONG
elif −m_s − se_s > c :  SHORT
else                 :  CASH
```

It acts only when the **lower edge of its confidence range** still beats the cost. With one standard error that means about **84% confident**. Otherwise it stays in cash. This is the "know when not to act" idea again.

---

## 7. Data and training

| | |
|---|---|
| **Data** | `NASDAQ100.csv`, FRED daily close, Jan 2000 to Dec 2026 |
| **How it trains** | **Online, walk-forward.** It starts knowing nothing in 2000 and updates one day at a time. |
| **When it learns an outcome** | Only after it is known: the decision made on day t is scored on day t + 5. Automated look-ahead tests check this. |
| **Warm-up** | 2000 to 2003. Its first confident trade was 10 Nov 2003. |
| **Memory model (layer 1)** | Its gate thresholds were tuned on 2000–2012 and checked on 2013–2017. |
| **RL settings** | Fixed by hand (table below), not tuned on the test period. |
| **Test** | 2 Jan 2024 to 31 Dec 2025, 502 trading days |

**Important for questions:** there is no separate "train, then freeze, then test" step. The agent **keeps learning during the test**, but only from outcomes that had already happened. That is how it would run live.

### Settings

| Setting | Value | Role |
|---|---|---|
| Prior strength | 20 days | shrinks early estimates toward "no edge" |
| Forgetting factor | 0.999 per update | about 4-year memory, adapts to change |
| Confidence | z = 1 (~84%) | how sure it must be before trading |
| Trading cost | 0.02σ | reward penalty per decision |
| Horizon | 5 days | reward window and holding period |

---

## 8. The policy it learned (snapshot at 31 Dec 2025)

"Experience" means decay-weighted days, so recent days count more.

| State | Experience | Avg 5-day move (σ) | Action |
|---|---|---|---|
| MACD bearish · RSI neutral · momentum flat · model none | 790 | +0.11 | **long** |
| MACD bullish · RSI neutral · momentum flat · model none | 770 | +0.05 | **long** |
| MACD bullish · RSI neutral · momentum up · model none | 370 | +0.15 | **long** |
| MACD bearish · RSI neutral · momentum flat · model up | 350 | +0.21 | **long** |
| MACD bullish · RSI overbought · momentum up · model none | 268 | +0.02 | cash |
| MACD bullish · RSI neutral · momentum up · model up | 167 | +0.17 | **long** |
| MACD bullish · RSI overbought · momentum up · model up | 129 | −0.06 | cash |
| MACD bearish · RSI oversold · momentum down · model none | 57 | **+0.40** | **long** |
| MACD bullish · RSI neutral · momentum down · model none | 24 | **−0.27** | **short** |

Out of 31 visited states it goes long in 12, short in 1 and stays in cash in 18.

**What it learned, in plain words:**
- **Buy oversold dips:** MACD bearish, RSI oversold, momentum down gives the strongest long signal (+0.40σ).
- **Don't chase:** when RSI is overbought and momentum is up, it stays in cash.
- **The memory model helps:** "MACD bearish · momentum flat" is worth +0.11σ alone and +0.21σ when the memory model also says up.

---

## 9. Worked example: 3 Jan 2024, the first day of the test

1. **State:** MACD bearish · RSI neutral · momentum flat · **model up**
2. **Estimate for that state:** m = +0.180σ; lower edge m − se = **+0.113σ**
3. **Rule:** 0.113 > 0.02, so **LONG** 1 contract, held 5 days
4. **5 days later:** the real outcome is added to this state's estimate

---

## 10. How it behaved in the test

- It held a position on **391 of 502 days**: **389 long, 2 short**. That fits its 96.8% time in market and 12 trades, because consecutive long signals keep the same position open.
- **Be honest about this:** it is mostly long, and its edge comes from stepping aside or going short in specific states. In a strongly rising market that is close to buy and hold, which is why its result ($28,772) is near buy and hold's ($27,410).
- That is also why it trails buy and hold over 2010–2026 ($83k vs $146k): every day in cash during a bull market costs it gains.

---

## 11. Likely questions

**Why a bandit and not deep RL (DQN, PPO)?**
Our trades don't affect future states, so there is no long-term credit assignment to learn. A bandit is the exact fit, it needs far less data, and its policy is a 54-row table a manager can read.

**What data did it train on?**
Nasdaq-100 daily closes from 2000, learned walk-forward. It never sees a future price, and the test period was never used to choose settings.

**Why does it mostly go long?**
The Nasdaq rose in most states over its learning history, so the learned average outcome is positive in most states. It refuses to go long only where history says the edge is gone, such as overbought conditions.

**How is the reward different from profit?**
The reward is the return divided by volatility, so the agent doesn't over-learn from a few wild days. Profit in dollars is computed separately in the futures backtest.

**What would you improve?**
- Position sizing instead of a fixed single contract.
- A separate confidence level for shorts (the code already tests this in `rl_short_optimisation`).
- More states, such as volatility level, with more data to support them.

---

## 12. 45-second script for the RL slide (Speaker 2)

> The second layer is a reinforcement-learning agent, specifically a contextual bandit. We chose a bandit because one contract can't move the market, so there is no future to plan for, only the next outcome.
>
> **State:** 54 market situations, built from MACD, RSI, 20-day momentum and the memory model's signal.
> **Actions:** long, cash or short, held for 5 days.
> **Reward:** the 5-day return, scaled by volatility, minus trading cost. Because all three rewards come from the same outcome, it learns from every day, even days it sat in cash.
> **Policy:** it trades only when it's about 84 percent confident the trade beats cash.
>
> It trains online from 2000, one day at a time, and learns each outcome only after it's known. For example, it learned to buy oversold dips and to stay out when the market is overbought.
