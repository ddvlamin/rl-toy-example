# Trading Environment Specification

This document provides a comprehensive technical reference for [`CryptoTraderEnv`](file:///workspace/src/trader/environment.py#L34), the reinforcement learning cryptocurrency trading environment located in [`src/trader/environment.py`](file:///workspace/src/trader/environment.py), along with the daily signal feature pipeline in [`src/trader/signals.py`](file:///workspace/src/trader/signals.py). For the 39-feature multi-scale pipeline used at minute/sub-daily resolution (`0 < dt < 1.0`), see [`docs/signals.md`](signals.md).

---

## 1. Environment Overview

[`CryptoTraderEnv`](file:///workspace/src/trader/environment.py#L34) is a discrete-action [Gymnasium](https://gymnasium.farama.org/) trading environment designed to train reinforcement learning agents (specifically [`MaskablePPO`](file:///workspace/src/trader/learn.py#L56) from `sb3_contrib` and DQN) to trade a single cryptocurrency pair against fiat currency.

### Key Architectural Properties
- **Stationary Observations**: Raw price levels are non-stationary and prone to distribution shifts across market regimes. The environment avoids raw price feeds; instead, the observation space consists strictly of normalized log returns, zero-centered oscillators, moving average distance ratios, and relative portfolio variables.
- **Warmup Period**: Because technical indicators (e.g., 60-step Z-scores/regime stats, 50-step SMAs, 20-step Bollinger Bands and 30-step mean of 20-step pullbacks, 14-step RSI) require trailing lookback history, an episode starts at `start_step`:
  $$\text{start\_step} = \max(W, 14, 20 - 1, 10 - 1, 50 - 1, 20 + 30 - 2) = \max(W, 49)$$
  where $W$ is `zscore_window` (default: 60). Steps $0$ through $\text{start\_step} - 1$ are reserved for indicator warmup.
- **Episode Duration**: An episode runs from `start_step` to the final available price index $N - 1$:
  $$\text{episode\_length} = N - \text{start\_step} - 1$$
- **Action Masking**: Supports invalid action masking to prevent the policy from choosing meaningless or illegal operations (e.g., buying when holding no cash, or selling when holding no crypto).

---

## 2. Actions & Execution Mechanics

The action space is discrete with 3 possible actions defined in [`Actions`](file:///workspace/src/trader/environment.py#L26):

```python
class Actions(IntEnum):
    Hold = 0
    Buy = 1
    Sell = 2
```

### 2.1 Action Semantics

| Action | Value | Description | Execution Logic |
| :--- | :--- | :--- | :--- |
| **`Hold`** | `0` | Maintain current portfolio allocation | If in cash, stay in cash. If in crypto, keep position open. |
| **`Buy`** | `1` | All-in market buy using all available cash | Converts entire fiat `balance` into crypto, minus transaction fees. |
| **`Sell`** | `2` | All-out market sell liquidating entire crypto holding | Converts entire `crypto_holdings` into fiat, minus transaction fees. |

### 2.2 Trade Execution Math

Let:
- $P_t$: Asset price at current timestep $t$.
- $f$: Proportional transaction fee rate (`transaction_fee_percent`, default $0.01$ or $1\%$).
- $B_t$: Fiat balance at step $t$.
- $H_t$: Cryptocurrency holdings at step $t$.
- $P_{\text{entry}}$: Cost basis price at which current position was entered.
- $P_{\text{last\_sell}}$: Execution price of the most recent sell order.

#### On `Buy` ($B_t > 0$):
1. **Fee Calculation**:
   $$\text{Fee}_{\text{buy}} = f \cdot B_t$$
2. **Purchased Crypto**:
   $$H_{t+1} = H_t + \frac{B_t - \text{Fee}_{\text{buy}}}{P_t}$$
3. **Balance Update**:
   $$B_{t+1} = 0.0$$
4. **State Tracking**:
   $$P_{\text{entry}} = P_t, \quad t_{\text{entry}} = t$$

#### On `Sell` ($H_t > 0$):
1. **Gross Proceeds**:
   $$\text{Gross}_{\text{sell}} = H_t \cdot P_t$$
2. **Fee Calculation**:
   $$\text{Fee}_{\text{sell}} = f \cdot \text{Gross}_{\text{sell}}$$
3. **Balance Update**:
   $$B_{t+1} = B_t + (\text{Gross}_{\text{sell}} - \text{Fee}_{\text{sell}})$$
4. **Holdings Update**:
   $$H_{t+1} = 0.0$$
5. **State Tracking**:
   $$P_{\text{last\_sell}} = P_t, \quad P_{\text{entry}} = \text{None}, \quad t_{\text{entry}} = \text{None}$$

### 2.3 Action Masking (`action_masks`)

The method [`CryptoTraderEnv.action_masks()`](file:///workspace/src/trader/environment.py#L191) returns a boolean NumPy array `[mask_hold, mask_buy, mask_sell]`:

$$\text{mask} = [\text{True}, \, B_t > 0, \, H_t > 0]$$

- `Hold` is always legal.
- `Buy` is only valid when the agent has liquid cash ($B_t > 0$).
- `Sell` is only valid when the agent holds open crypto ($H_t > 0$).

When unmasked agents (or random agents) pass an invalid action (e.g., `Buy` when already fully invested), the environment safely treats the trade as a no-op with $0.0$ immediate trade reward.

---

## 3. State & Observation Space

The observation space is a continuous vector:
$$\mathcal{S} \subseteq \mathbb{R}^{d}, \quad d = k + 8 + 4$$
where $k$ is `log_ret_window` (default: 10), yielding $d = 22$ features.

```
Observation Vector (22 dimensions)
┌───────────────────────────────────────────────┬─────────────────────────────┐
│ 18 Exogenous Market Features                   │ 4 Endogenous State Features │
│ [0 .. 9]   Standardized Log Return Lags (k=10)│ [18] position               │
│ [10]       rsi_centered                       │ [19] unrealized_pnl         │
│ [11]       bb_pct_b                           │ [20] rel_to_last_sell       │
│ [12]       dist_sma10                         │ [21] holding_steps_norm     │
│ [13]       dist_sma50                         │                             │
│ [14]       sma_cross_ratio                    │                             │
│ [15]       log_vr_5                           │                             │
│ [16]       drift_to_noise                     │                             │
│ [17]       mean_pullback_20                   │                             │
└───────────────────────────────────────────────┴─────────────────────────────┘
```

### 3.1 Feature Inventory

| Index | Feature Name | Source | Range / Units | Description |
| :---: | :--- | :--- | :--- | :--- |
| `0` | `norm_log_ret_lag_9` | Exogenous | $\approx [-3, +3]$ | Standardized log return lagged by 9 steps |
| `1` | `norm_log_ret_lag_8` | Exogenous | $\approx [-3, +3]$ | Standardized log return lagged by 8 steps |
| `2` | `norm_log_ret_lag_7` | Exogenous | $\approx [-3, +3]$ | Standardized log return lagged by 7 steps |
| `3` | `norm_log_ret_lag_6` | Exogenous | $\approx [-3, +3]$ | Standardized log return lagged by 6 steps |
| `4` | `norm_log_ret_lag_5` | Exogenous | $\approx [-3, +3]$ | Standardized log return lagged by 5 steps |
| `5` | `norm_log_ret_lag_4` | Exogenous | $\approx [-3, +3]$ | Standardized log return lagged by 4 steps |
| `6` | `norm_log_ret_lag_3` | Exogenous | $\approx [-3, +3]$ | Standardized log return lagged by 3 steps |
| `7` | `norm_log_ret_lag_2` | Exogenous | $\approx [-3, +3]$ | Standardized log return lagged by 2 steps |
| `8` | `norm_log_ret_lag_1` | Exogenous | $\approx [-3, +3]$ | Standardized log return lagged by 1 step |
| `9` | `norm_log_ret` | Exogenous | $\approx [-3, +3]$ | Standardized instantaneous log return at step $t$ |
| `10` | `rsi_centered` | Exogenous | $[-0.5, +0.5]$ | Zero-centered 14-period Wilder RSI |
| `11` | `bb_pct_b` | Exogenous | Centered around $0.0$ | Zero-centered 20-period Bollinger Band %B |
| `12` | `dist_sma10` | Exogenous | Percentage diff | Fractional distance from price to 10-period SMA |
| `13` | `dist_sma50` | Exogenous | Percentage diff | Fractional distance from price to 50-period SMA |
| `14` | `sma_cross_ratio`| Exogenous | Percentage diff | Fractional distance from 10-period SMA to 50-period SMA |
| `15` | `log_vr_5` | Exogenous | $[-1.0, +1.0]$ | Clipped log 5-step Variance Ratio over trailing $W$-step window (`< 0` mean-reverting, `> 0` trending) |
| `16` | `drift_to_noise` | Exogenous | $[-1.0, +1.0]$ | Clipped trailing $W$-step daily Sharpe ratio ($\mu_{W, t} / (\sigma_{W, t} + \epsilon)$) |
| `17` | `mean_pullback_20` | Exogenous | $[0.0, 1.0)$ | Trailing 30-step mean of 20-period fractional pullback from rolling peak |
| `18` | `position` | Endogenous | $\{0.0, 1.0\}$ | $1.0$ if holding crypto ($H_t > 0$), else $0.0$ |
| `19` | `unrealized_pnl` | Endogenous | Ratio | $(P_t - P_{\text{entry}}) / P_{\text{entry}}$ when holding, else $0.0$ |
| `20` | `rel_to_last_sell`| Endogenous | Ratio | $(P_t - P_{\text{last\_sell}}) / P_{\text{last\_sell}}$ when past sell exists, else $0.0$ |
| `21` | `holding_steps_norm`| Endogenous | $[0.0, 1.0]$ | Normalized duration in open position: $(t - t_{\text{entry}}) / T_{\text{max}}$ |

---

## 4. Metric Computation & Formulas

All price signal calculations are implemented in [`trader.signals`](file:///workspace/src/trader/signals.py) using vectorized NumPy operations and pandas EWMA routines.

A constant $\epsilon = 10^{-8}$ is added to denominators to prevent division by zero.

### 4.1 Standardized Rolling Log Returns

For price series $P_0, P_1, \dots, P_N$:
1. **Instantaneous 1-Step Log Return**:
   $$r_t = \ln(P_t) - \ln(P_{t-1}) \quad \text{for } t \ge 1$$
2. **Trailing Estimation Window ($W$ steps)**:
   The mean $\mu_{W, t}$ and sample standard deviation $\sigma_{W, t}$ ($\text{ddof}=1$) are calculated over the preceding $W$ returns:
   $$\mu_{W, t} = \frac{1}{W}\sum_{i=0}^{W-1} r_{t-i}$$
   $$\sigma_{W, t} = \sqrt{\frac{1}{W - 1}\sum_{i=0}^{W-1}(r_{t-i} - \mu_{W, t})^2}$$
3. **Z-Score Standardization across Lookback Horizon $k$**:
   For each lag $j \in [0, k-1]$:
   $$\tilde{r}_{t-j} = \frac{r_{t-j} - \mu_{W, t}}{\sigma_{W, t} + \epsilon}$$
   Features are ordered from oldest lag to current:
   `norm_log_ret_lag_9`, ..., `norm_log_ret_lag_1`, `norm_log_ret`.

### 4.2 Zero-Centered Wilder RSI (`rsi_centered`)

Computed over standard 14 periods ($N_{\text{RSI}} = 14$):
1. **Price Change & Gain/Loss Decomposition**:
   $$\Delta P_t = P_t - P_{t-1}$$
   $$G_t = \max(\Delta P_t, 0), \quad L_t = -\min(\Delta P_t, 0)$$
2. **Wilder Exponential Smoothing ($\alpha = \frac{1}{14}$)**:
   $$\bar{G}_t = \alpha G_t + (1 - \alpha)\bar{G}_{t-1}$$
   $$\bar{L}_t = \alpha L_t + (1 - \alpha)\bar{L}_{t-1}$$
3. **Relative Strength & Centered Rescaling**:
   $$RS_t = \frac{\bar{G}_t}{\bar{L}_t + \epsilon}$$
   $$RSI_t = 100 - \frac{100}{1 + RS_t}$$
   $$\text{rsi\_centered}_t = \frac{RSI_t}{100.0} - 0.5 \in [-0.5, 0.5]$$
   - Value $> 0$: Bullish / Overbought tendency.
   - Value $< 0$: Bearish / Oversold tendency.

### 4.3 Zero-Centered Bollinger Band %B (`bb_pct_b`)

Computed over 20 periods with 2 standard deviations ($K = 2$):
1. **Rolling Moving Average & Standard Deviation**:
   $$SMA_{20, t} = \frac{1}{20}\sum_{i=0}^{19} P_{t-i}$$
   $$\sigma_{20, t} = \sqrt{\frac{1}{19}\sum_{i=0}^{19}(P_{t-i} - SMA_{20, t})^2}$$
2. **Band Limits**:
   $$\text{Upper}_t = SMA_{20, t} + 2 \sigma_{20, t}$$
   $$\text{Lower}_t = SMA_{20, t} - 2 \sigma_{20, t}$$
3. **Zero-Centered %B**:
   $$\%B_t = \frac{P_t - \text{Lower}_t}{\text{Upper}_t - \text{Lower}_t + \epsilon} - 0.5$$
   - $\%B = 0.0$: Price is exactly at the middle band ($SMA_{20}$).
   - $\%B = +0.5$: Price touches the upper band.
   - $\%B = -0.5$: Price touches the lower band.

### 4.4 Moving Average Distances & Crossover

1. **Distance to 10-step SMA (`dist_sma10`)**:
   $$\text{dist\_sma10}_t = \frac{P_t - SMA_{10, t}}{SMA_{10, t} + \epsilon}$$
2. **Distance to 50-step SMA (`dist_sma50`)**:
   $$\text{dist\_sma50}_t = \frac{P_t - SMA_{50, t}}{SMA_{50, t} + \epsilon}$$
3. **SMA Moving Average Spread / Cross Ratio (`sma_cross_ratio`)**:
   $$\text{sma\_cross\_ratio}_t = \frac{SMA_{10, t} - SMA_{50, t}}{SMA_{50, t} + \epsilon}$$
   - Positive indicates golden-cross / short-term trend above long-term trend.
   - Negative indicates death-cross / short-term trend below long-term trend.

### 4.5 Causal Regime Detection Metrics

Three stationary features summarize the trailing market regime so the policy can adapt between mean-reversion swing trading, regime trend-timing, and Buy-and-Hold (see [`docs/swing_vs_buy_and_hold.md`](swing_vs_buy_and_hold.md#5-adapting-screening-metrics-as-rl-environment-features)):

1. **Clipped Log 5-Step Variance Ratio (`log_vr_5`)**:
   Using the trailing $W$-step price window $P_{t-W}, \dots, P_t$ ($W =$ `zscore_window`, default $60$), compute the sample variance of the $W$ 1-step log returns $r_{1\text{d}}$ and the $W - 5 + 1$ overlapping 5-step log returns $r_{5\text{d}, \tau} = \ln(P_\tau) - \ln(P_{\tau - 5})$ with stabilization constant $\epsilon_{\text{vr}} = 10^{-12}$:
   $$\text{VR}_{5, t} = \frac{\text{Var}(r_{5\text{d}}) + 5\epsilon_{\text{vr}}}{5\left(\text{Var}(r_{1\text{d}}) + \epsilon_{\text{vr}}\right)}$$
   $$\text{log\_vr\_5}_t = \text{clip}\!\left(\ln(\text{VR}_{5, t}),\; -1.0,\; 1.0\right)$$
   - Value $< 0$: Mean-reverting / oscillating regime (favors Buy-the-Dip).
   - Value $\approx 0$: Random walk (including flat zero-volatility series where $\text{VR}_{5, t} = 1.0$).
   - Value $> 0$: Persistent trending / momentum regime.

2. **Trailing Drift-to-Noise Ratio (`drift_to_noise`)**:
   Unannualized daily Sharpe ratio over the trailing $W$-step return window, clipped to $[-1.0, 1.0]$:
   $$\text{drift\_to\_noise}_t = \text{clip}\!\left(\frac{\mu_{W, t}}{\sigma_{W, t} + \epsilon},\; -1.0,\; 1.0\right)$$
   - Large positive values indicate a steady upward grind; values near $0$ indicate sideways channels; negative values indicate bear regimes.

3. **Trailing Mean 20-Period Pullback (`mean_pullback_20`)**:
   Computes the fractional pullback below the trailing 20-step rolling peak $M_{20, t} = \max_{i \in [0, 19]} P_{t-i}$:
   $$\text{Pullback}_{20, t} = \frac{M_{20, t} - P_t}{M_{20, t} + \epsilon}$$
   Then averages $\text{Pullback}_{20}$ over a trailing 30-step window (first valid at $t = 20 + 30 - 2 = 48 \le 49$, requiring no extra warmup):
   $$\text{mean\_pullback\_20}_t = \frac{1}{30}\sum_{j=0}^{29} \text{Pullback}_{20, t-j} \in [0.0, 1.0)$$
   Restores the absolute dip scale erased by Z-scoring so the agent can judge whether pullbacks exceed round-trip transaction costs ($2f$).

### 4.6 Endogenous Portfolio Metrics

Evaluated at every timestep $t$:
1. **Position Flag**:
   $$\text{position}_t = \begin{cases} 1.0 & \text{if } H_t > 0 \\ 0.0 & \text{if } H_t = 0 \end{cases}$$
2. **Unrealized Return (`unrealized_pnl`)**:
   $$\text{unrealized\_pnl}_t = \begin{cases} \frac{P_t - P_{\text{entry}}}{P_{\text{entry}}} & \text{if } H_t > 0 \text{ and } P_{\text{entry}} \ne \text{None} \\ 0.0 & \text{otherwise} \end{cases}$$
3. **Relative to Last Exit (`rel_to_last_sell`)**:
   $$\text{rel\_to\_last\_sell}_t = \begin{cases} \frac{P_t - P_{\text{last\_sell}}}{P_{\text{last\_sell}}} & \text{if } P_{\text{last\_sell}} \ne \text{None} \\ 0.0 & \text{otherwise} \end{cases}$$
4. **Normalized Holding Duration (`holding_steps_norm`)**:
   $$\text{holding\_steps\_norm}_t = \begin{cases} \frac{t - t_{\text{entry}}}{T_{\text{max}}} & \text{if } H_t > 0 \text{ and } t_{\text{entry}} \ne \text{None} \\ 0.0 & \text{otherwise} \end{cases}$$
   where $T_{\text{max}} =$ `max_holding_steps` (defaults to `episode_length`).

---

## 5. Reward Definition & Shaping

The reward signal provided to the agent balances realized trading profit, holding duration costs, entry conditioning penalties, and target return hurdles.

### 5.1 Step Reward Formulation

At each step, the total reward $R_t$ is constructed as:

$$R_t = R_{\text{trade}} - R_{\text{holding\_cost}} + R_{\text{terminal\_settlement}}$$

```mermaid
flowchart TD
    A["Agent chooses action: a"] --> B{action}
    
    B -->|Buy| C["Has Balance?"]
    C -->|Yes| C1["Check if P_t > P_last_sell"]
    C1 -->|Yes| C2["R_trade = -buy_above_last_sell_penalty"]
    C1 -->|No| C3["R_trade = 0.0"]
    C -->|No| C4["No-op: R_trade = 0.0"]

    B -->|Hold| D["R_trade = 0.0"]

    B -->|Sell| E["Has Holdings?"]
    E -->|Yes| E1["Compute net round-trip return R_net"]
    E1 --> E2{"R_net < target_profit?"}
    E2 -->|Yes| E3["R_trade = R_net - below_target_penalty"]
    E2 -->|No| E4["R_trade = R_net"]
    E -->|No| E5["No-op: R_trade = 0.0"]

    C2 --> H["Check Holdings at t+1"]
    C3 --> H
    C4 --> H
    D --> H
    E3 --> H
    E4 --> H
    E5 --> H

    H -->|Holding Crypto| J["R = R_trade - holding_penalty"]
    H -->|In Cash| K["R = R_trade"]

    J --> L{"Episode Terminated at step t+1?"}
    K --> L
    L -->|Yes and Still Holding| M["R += R_exit(P_T, P_entry)"]
    L -->|No or In Cash| N["Final Step Reward"]
    M --> N
```

### 5.2 Component Breakdown

#### 1. Realized Exit Return ($R_{\text{exit}}$)
When liquidating an open position at price $P_{\text{exit}}$ entered at $P_{\text{entry}}$ with fee rate $f$:
$$R_{\text{net}} = \frac{P_{\text{exit}} \cdot (1 - f) - P_{\text{entry}} \cdot (1 + f)}{P_{\text{entry}}}$$

- **Target Profit Hurdle**:
  $$R_{\text{exit}} = \begin{cases} R_{\text{net}} - \text{below\_target\_penalty} & \text{if } R_{\text{net}} < \text{target\_profit} \\ R_{\text{net}} & \text{otherwise} \end{cases}$$
  - Default: `target_profit = 0.0`, `below_target_penalty = 0.0`.
  - When enabled (e.g., `target_profit = 0.05`, `below_target_penalty = 0.02`), trades exiting below $5\%$ net profit suffer an additional deduction.

#### 2. Buy Above Last Sell Penalty
When buying at price $P_t$, if a prior sell occurred at $P_{\text{last\_sell}}$ and $P_t > P_{\text{last\_sell}}$:
$$R_{\text{shaping}} = -\text{buy\_above\_last\_sell\_penalty}$$
- Default: `buy_above_last_sell_penalty = 0.01` ($1\%$).
- Discourages the agent from panic re-buying higher than where it previously sold (FOMO chasing).

#### 3. Holding Cost Penalty
At every timestep where crypto is held ($H_t > 0$):
$$R_{\text{holding}} = \text{holding\_penalty}$$
- Default: `holding_penalty = 0.0001`.
- Discourages capital stagnation and encourages efficient trade rotation.

#### 4. Terminal Settlement on Episode End
If the episode reaches its boundary step ($t = N - 1$) and the agent still holds an open position, the position is automatically marked to market at terminal price $P_T$:
$$R_T \leftarrow R_T + R_{\text{exit}}(P_T, P_{\text{entry}})$$
This prevents the agent from dodging exit losses by simply holding until episode termination.

---

## 6. Step Info Dictionary & Summary Metrics

The dictionary returned in `step(...)` provides diagnostics and evaluation metrics:

```python
info = {
    "is_success": bool(self.success_fn(self)),
    "portfolio_value": current_portfolio_value,
    "baseline_value": baseline_value,
    "balance": self.balance,
    "crypto_holdings": self.crypto_holdings,
    "current_price": current_price,
    "entry_price": self.entry_price,
    "step": self.current_step,
    "scenario": self.current_scenario,
}
```

### 6.1 Metric Definitions

1. **Portfolio Value (`portfolio_value`)**:
   Mark-to-market valuation of total assets:
   $$V_t = B_t + H_t \cdot P_t$$
2. **Buy-and-Hold Baseline Value (`baseline_value`)**:
   Fee-adjusted Buy-and-Hold valuation starting from the first tradable step (`start_step`):
   $$V_{\text{baseline}, t} = V_0 (1 - f) \frac{P_t}{P_{\text{start\_step}}}$$
3. **Success Indicator (`is_success`)**:
   Evaluated by the pluggable `success_fn` callable (defaults to `success_vs_buy_and_hold`, i.e., $\mathbb{I}(V_t > V_{\text{baseline}, t})$; alternatives include `success_vs_gross_buy_and_hold` and `success_vs_initial_balance`).
4. **Net Profit and Loss (PnL)**:
   $$\text{PnL}_t = V_t - V_0$$
5. **Episode Step Log Metrics**:
   When training with [`EpisodeLogger`](file:///workspace/src/trader/callbacks.py#L17), each step records to `episode_steps_log.tsv`:
   - `episode`: Zero-indexed episode count.
   - `step`: Environment timestep index.
   - `action`: Integer action taken ($0, 1, 2$).
   - `reward`: Immediate scalar step reward.
   - `policy_q`: Value/Q-estimate from the policy network.
   - `target_q`: Value/Q-estimate from the target network (if DQN).
   - `<feature_name>`: Stationary observation features (`norm_log_ret_lag_9` through `holding_steps_norm`).

---

## 7. Configuration Parameters Reference

Parameters accepted by [`CryptoTraderEnv.__init__`](file:///workspace/src/trader/environment.py#L151):

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `crypto_prices` | `Sequence[float] \| np.ndarray \| None` | `None` | 1D sequence of strictly positive, finite prices. When `None`, regenerates a stochastic GBM series on every `reset()`. |
| `initial_balance` | `float` | `1000.0` | Initial fiat balance $V_0$ ($> 0$). |
| `transaction_fee_percent` | `float` | `0.01` | Proportional fee per trade in $[0, 1)$. |
| `log_ret_window` | `int` | `10` | Lookback horizon $k$ for rolling log-return lag features. |
| `zscore_window` | `int` | `60` | Trailing estimation window $W$ ($W \ge k$) for log-return Z-score, `log_vr_5`, and `drift_to_noise`. |
| `max_holding_steps` | `int \| None` | `None` | Horizon $T_{\text{max}}$ for `holding_steps_norm`. Defaults to `episode_length`. |
| `target_profit` | `float` | `0.0` | Net return threshold below which `below_target_penalty` is deducted on exit. |
| `below_target_penalty` | `float` | `0.0` | Penalty deducted from exit reward if net return $< \text{target\_profit}$. |
| `holding_penalty` | `float` | `0.0001` | Step penalty incurred while maintaining an open crypto position. |
| `buy_above_last_sell_penalty` | `float` | `0.01` | Penalty applied when buying at a price higher than the previous sell. |
| `gbm_kwargs` | `dict[str, Any] \| None` | `None` | Keyword arguments passed to `generate_gbm_regimes` when `crypto_prices=None` and `gbm_scenarios=None`. |
| `gbm_scenarios` | `Sequence[str] \| None` | `None` | Optional subset of `GBM_SCENARIOS` keys (`range_bound`, `high_beta_pullbacks`, `boom_and_bust`, `steady_grind`) sampled uniformly on every `reset()` when `crypto_prices=None`. |
| `reward_fn` | `RewardFn` | `reward_realized_trade` | Pluggable step reward callable (`reward_realized_trade`, `reward_step_excess_return`, `reward_hybrid_terminal_excess`, `reward_baseline_delta`, `reward_vs_baseline_ratio`). |
| `success_fn` | `SuccessFn` | `success_vs_buy_and_hold` | Pluggable success callable (`success_vs_buy_and_hold`, `success_vs_gross_buy_and_hold`, `success_vs_initial_balance`). |
