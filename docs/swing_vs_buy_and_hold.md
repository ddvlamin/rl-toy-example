# When Swing / Buy-the-Dip Trading Outperforms Buy-and-Hold

This guide explains the mathematical conditions under which active **Swing / Buy-the-Dip trading** outperforms passive **Buy-and-Hold**, how to screen any asset price signal using four quantitative metrics, and when Buy-and-Hold is strictly superior.

For an interactive simulation and visual comparison across all four market regimes, see [`notebook/swing_vs_buy_and_hold.ipynb`](../notebook/swing_vs_buy_and_hold.ipynb).

---

## 1. The Exact Mathematical Condition to Beat Buy-and-Hold

Suppose an investor holds $1$ share, sells at a local peak $P_{\text{sell}}$ (paying proportional fee $f$), and re-buys on a subsequent pullback at $P_{\text{rebuy}}$ (paying proportional fee $f$). The resulting share count is:

$$\text{New Shares} = \frac{P_{\text{sell}} \cdot (1 - f)^2}{P_{\text{rebuy}}}$$

A round-trip trade leaves you with **more shares than Buy-and-Hold** ($\text{New Shares} > 1$) if and only if the pullback depth strictly exceeds the round-trip transaction cost:

$$\frac{P_{\text{sell}} - P_{\text{rebuy}}}{P_{\text{sell}}} > 1 - (1 - f)^2 \approx 2f$$

- At a typical ETF brokerage fee ($f = 0.001$ or $0.1\%$), the pullback must exceed **$0.2\%$**.
- At a $1\%$ crypto exchange fee ($f = 0.01$), the pullback must exceed **$2.0\%$**.
- If the asset continues climbing and never pulls back below $P_{\text{sell}}(1 - 2f)$, exiting at a local "overbought" peak permanently costs shares relative to Buy-and-Hold.

---

## 2. Three Scenarios Where Swing / Buy-the-Dip Beats Buy-and-Hold

### Scenario A: Range-Bound / Mean-Reverting Channels ($\mu \approx 0$, High `ou_sigma`)
- **Price Behavior:** Oscillates $\pm 5\%\text{–}15\%$ around a flat or gently sloped trend without sustained breakouts.
- **Real-World Assets:** Cyclical sectors (energy `XLE`, financials, industrials, mining), value stocks, FX pairs, or broad equity indices during sideways macro years (e.g., 2015, 2018, 2022).
- **Why Swing Wins:** Buy-and-Hold finishes near $0\%$, whereas buying oversold troughs (`bb_pct_b < -0.35`, `rsi_centered < -0.15`) and selling upper-band extensions (`bb_pct_b > +0.35`) repeatedly compounds share count across each oscillation.
- **`generate_gbm_regimes()` Parameters:**
  ```python
  regime_lengths = (100, 80, 90, 85)
  regime_drifts = (0.0002, -0.0002, 0.0003, -0.0001)
  volatility = 0.004
  ou_theta = 0.20
  ou_sigma = 0.015
  ```

### Scenario B: High-Beta Uptrends with Deep Pullbacks (`ou_sigma >> mu`, High Volatility)
- **Price Behavior:** Positive long-term drift, *but* frequent over-extensions followed by sharp $-8\%\text{ to }-20\%$ mean-reverting pullbacks.
- **Real-World Assets:** High-beta semiconductor/tech equities (`NVDA`, `AMD`, `TSLA`), thematic ETFs (`SOXX`), emerging markets, and cryptocurrencies (`BTC`, `ETH`).
- **Why Swing Wins:** Because pullbacks are an order of magnitude larger than both the round-trip fee ($2f$) and daily drift ($\mu$), trimming into extreme positive extensions (`dist_sma10`, `rsi_centered`, `bb_pct_b`) and re-buying the pullback increases shares per cycle while riding the macro uptrend.
- **`generate_gbm_regimes()` Parameters:**
  ```python
  regime_lengths = (100, 80, 90, 85)
  regime_drifts = (0.0012, 0.0005, 0.0015, 0.0008)
  volatility = 0.008
  ou_theta = 0.18
  ou_sigma = 0.018
  ```

### Scenario C: Boom-and-Bust / Regime-Switching Markets (Deep Bear Drawdowns)
- **Price Behavior:** Alternates between strong bull expansions and $-15\%\text{ to }-30\%$ bear regimes.
- **Real-World Assets:** Broad equities during macro tightening/recession cycles (2000–2002, 2008, 2022) or cyclical commodities.
- **Why Swing / Trend-Timing Wins:** Exiting to cash when short-term momentum breaks below long-term trend (`sma_cross_ratio < 0` or `dist_sma50 < 0`) sidesteps the bulk of a $-20\%$ drawdown and lets the investor re-enter near the trough with significantly more shares.
- **`generate_gbm_regimes()` Parameters:**
  ```python
  regime_lengths = (100, 80, 90, 85)
  regime_drifts = (0.0025, -0.0005, -0.0030, 0.0025)
  volatility = 0.010
  ou_theta = 0.15
  ou_sigma = 0.010
  ```

---

## 3. When NOT to Use Swing Trading (Where Buy-and-Hold Wins)

### Scenario D: Low-Volatility "Steady Grind" Bull Markets (High $\mu / \sigma$, Low `ou_sigma`)
- **Price Behavior:** Steady upward daily drift ($\mu \approx +0.0007\text{ to }+0.0012/\text{day}$) paired with low daily volatility ($\sigma \approx 0.006\text{–}0.007$) and shallow pullbacks ($< 2\text{–}3\%$).
- **Real-World Assets:** Broad diversified ETFs like **MSCI World (`IWDA.AS`)** or **S&P 500** during calm bull expansions (e.g., 2017, 2021, 2025–2026, where `IWDA.AS` climbed $+27.0\%$ over 355 trading days with only a $-6.45\%$ max drawdown).
- **Why Swing Loses:** When RSI or Bollinger `%B` appears "overbought", the index keeps grinding higher instead of reverting. Selling into strength leaves capital uninvested in cash while missing the steady positive drift (`P_t > P_last_sell`).
- **`generate_gbm_regimes()` Parameters:**
  ```python
  regime_lengths = (100, 80, 90, 85)
  regime_drifts = (0.0012, -0.0004, 0.0013, 0.0002)
  volatility = 0.0065
  ou_theta = 0.15
  ou_sigma = 0.0040
  ```

---

## 4. Four Quantitative Metrics to Screen Any Price Signal

Compute these four diagnostics on any candidate price series before deciding whether to train/deploy a swing trader or hold passively:

| Metric | Definition | Multi-Horizon Set | Favor **Swing / Buy-the-Dip** | Favor **Buy-and-Hold** |
| :--- | :--- | :--- | :---: | :---: |
| **1. Variance Ratio $\text{VR}(q)$** | $\dfrac{\text{Var}(r_{q\text{-day}})}{q \cdot \text{Var}(r_{1\text{-day}})}$ | $q \in \{2, 5, 10, 20, 60\}$ | **$\text{VR}(q) < 0.85$** *(mean-reverting swing)* or **$> 1.05$** *(regime trend-timing)* | **$\text{VR}(q) \approx 1.0$** *(random walk with steady drift)* |
| **2. Drift-to-Noise Ratio** | $\dfrac{\mu_{\text{daily}}}{\sigma_{\text{daily}}}$ *(daily Sharpe)* | Rolling $W \in \{20, 60, 120\}$ | **$\lvert \mu \rvert / \sigma < 0.05$** *(oscillations dominate drift)* | **$\mu / \sigma > 0.08$** *(drift dominates noise)* |
| **3. Pullback-to-Fee Ratio** | $\dfrac{\text{Mean } W\text{-day Pullback}}{2f}$ | $W \in \{5, 10, 20, 60\}$ | **$> 5\times$** *(pullbacks easily clear fees)* | **$< 3\times$** *(fees + drift consume dips)* |
| **4. Return Autocorrelation** | $\text{corr}(r_{k,\,h},\; r_{k-\ell,\,h})$ *(non-overlapping)* | Block $h \in \{1, 3, 5, 10, 20\}$, lag $\ell \in \{1, 2, 3\}$ | **$< -0.08$** *(dips reliably rebound)* | **$\ge 0.0$** *(momentum persists)* |

Evaluating these metrics at **only one lag or window** can miss an asset's natural cycle length—for example, a stock may mean-revert over 5–10 days while trending strongly over 60 days. Computing each metric across multiple horizons tells you both **whether** to trade actively and **which holding period** matches the signal.

---

### 4.1 Variance Ratio $\text{VR}(q)$

Because log-returns are additive, a $q$-day log-return is the sum of $q$ consecutive 1-day log-returns:

$$r_{q\text{-day}} = \ln\left(\frac{P_t}{P_{t-q}}\right) = r_1 + r_2 + \dots + r_q$$

In general, the variance of a sum includes all pairwise covariances across days:

$$\text{Var}\left(\sum_{i=1}^{q} r_i\right) = \sum_{i=1}^{q} \text{Var}(r_i) + 2\sum_{i < j} \text{Cov}(r_i, r_j)$$

For a **pure random walk** with independent, identically distributed daily returns ($\text{Cov}(r_i, r_j) = 0$ and $\text{Var}(r_i) = \sigma^2$), the cross terms vanish and variances simply add to $q \cdot \sigma^2 = q \cdot \text{Var}(r_{1\text{-day}})$. Dividing through by $q \cdot \text{Var}(r_{1\text{-day}})$ gives:

$$\text{VR}(q) = \frac{\text{Var}(r_{q\text{-day}})}{q \cdot \text{Var}(r_{1\text{-day}})} = 1 + \frac{2}{q \cdot \text{Var}(r_{1\text{-day}})} \sum_{i < j} \text{Cov}(r_i, r_j)$$

- **$\text{VR}(q) < 1$ (e.g. `< 0.85`):** Negative cross-day covariance—up days tend to be followed by down days, so multi-day moves **cancel out**. Strongly favors **Swing / Buy-the-Dip**.
- **$\text{VR}(q) \approx 1$:** Uncorrelated random walk; multi-day variance scales linearly with $q$ (and standard deviation scales as $\sqrt{q}$). Favors **Buy-and-Hold** when drift is positive.
- **$\text{VR}(q) > 1$ (e.g. `> 1.05`):** Positive cross-day covariance—moves **compound** in the same direction. Favors **Regime / Trend-Following**.
- **Multi-horizon profile ($q \in \{2, 5, 10, 20, 60\}$):**
  - Comparing short horizons ($q = 2, 5, 10$) against long horizons ($q = 20, 60$) detects hybrid markets: e.g., $\text{VR}(5) < 0.85$ with $\text{VR}(60) > 1.10$ signals short-term mean-reverting pullbacks inside a persistent macro trend (Scenario B).

---

### 4.2 Drift-to-Noise Ratio ($\mu / \sigma$)

The **Drift-to-Noise Ratio** is the unannualized daily Sharpe ratio of log-returns:

$$\text{Drift-to-Noise} = \frac{\mu_{\text{daily}}}{\sigma_{\text{daily}}}$$

It compares the strength of the secular trend ($\mu$) against daily price noise ($\sigma$):

- **High positive ratio ($\mu / \sigma > 0.08$):** Trend dominates noise. Over $h$ trading days, expected drift grows linearly ($\mu \cdot h$) while random dispersion only grows as $\sigma\sqrt{h}$, so the price steadily pulls away from prior exit levels ($P_t > P_{\text{last\_sell}}$) and **Buy-and-Hold** wins.
- **Low magnitude ($\lvert \mu \rvert / \sigma < 0.05$):** Oscillations and noise dominate the drift; price repeatedly revisits earlier levels, giving **Swing Trading** room to harvest dips.
- **Rolling-window check ($W \in \{20, 60, 120\}$):**
  - Compute rolling $\mu_W / \sigma_W$ across short (20d), medium (60d), and long (120d) windows. A consistently positive ratio across all windows indicates a **Steady Grind** (Scenario D), whereas a ratio that flips sign across 60d/120d windows signals **Regime Switching** (Scenario C).

---

### 4.3 Pullback-to-Fee Ratio

The **Pullback-to-Fee Ratio** measures how many times larger a typical pullback over window $W$ is than the round-trip transaction cost ($\approx 2f$ from Section 1):

$$\text{Pullback-to-Fee Ratio}(W) = \frac{\text{Mean } W\text{-day Pullback}}{2f}$$

1. **Computing the $W$-day Pullback:**
   On each trading day $t$, measure how far today's price $P_t$ sits below the highest price reached over the trailing $W$ trading days:
   $$\text{Pullback}_t(W) = \frac{\max(P_{t-W+1}, \dots, P_t) - P_t}{\max(P_{t-W+1}, \dots, P_t)}$$
   - At a $W$-day high, $\text{Pullback}_t(W) = 0\%$.
   - If price peaked at `€100` within the last $W$ days and sits at `€96` today, $\text{Pullback}_t(W) = 4\%$.
   - Averaging $\text{Pullback}_t(W)$ over the series gives the typical dip depth available at holding cadence $W$.

2. **Why the Threshold Is $> 5\times$ (Not Just $> 1\times$):**
   A ratio of $1.0\times$ only breaks even under **perfect** peak-to-trough execution. Real agents and indicators typically capture only **30%–50%** of a swing and incur occasional false signals:
   - **Ratio $< 3\times$ (Fees erode the strategy):** For example, MSCI World (`Mean 20d Pullback ≈ 1.7%`) with a $1\%$ per-side fee ($2f = 2.0\%$) yields $\frac{1.7\%}{2.0\%} = 0.85\times$—even capturing the entire average dip loses money. At $2\times$ ($4\%$ dip vs. $2\%$ round-trip fee), capturing $40\%$ of the move yields $1.6\% < 2.0\%$ fee.
   - **Ratio $> 5\times$ (Sufficient margin for imperfect timing):** With a `4.1%–4.5%` average pullback and a $0.1\%$ ETF fee ($2f = 0.2\%$), the ratio is $\approx 20\times$. Even capturing $25\%$ of a dip ($\approx 1\%$) comfortably clears the $0.2\%$ round-trip cost.

3. **Multi-window check ($W \in \{5, 10, 20, 60\}$):**
   - Checking across multiple windows identifies the **minimum viable swing cadence** for a given fee $f$: an asset may fail the $> 5\times$ screen at $W = 5$ days (weekly dips too small for fees) while comfortably passing at $W = 20$ or $60$ days (monthly/quarterly swings).

4. **Necessary, Not Sufficient:**
   A high Pullback-to-Fee Ratio confirms that **transaction costs will not block active trading**, not that dips will reliably rebound. For instance, MSCI World at a $0.1\%$ fee has a 20-day ratio of $\approx 8.5\times$, yet Buy-and-Hold still wins because $\text{VR}(10) \approx 1.0$ and $\mu/\sigma > 0.07$. Always evaluate it alongside $\text{VR}(q)$, Drift-to-Noise, and return autocorrelation.

---

### 4.4 Multi-Horizon Return Autocorrelation

Partition the price series into **non-overlapping** $h$-day return blocks:

$$r_{k,\,h} = \ln\left(\frac{P_{k \cdot h}}{P_{(k-1) \cdot h}}\right)$$

Then compute the lag-$\ell$ autocorrelation between block $k$ and block $k - \ell$:

$$\rho(h, \ell) = \text{corr}\left(r_{k,\,h},\; r_{k-\ell,\,h}\right)$$

- **Why negative autocorrelation ($\rho(h, 1) < -0.08$) favors Buy-the-Dip:**
  - A down block ($r_{k-1,\,h} < \bar{r}$) tends to be followed by an up block ($r_{k,\,h} > \bar{r}$), so buying after a dip has positive expected edge.
  - Conversely, an up block tends to be followed by a pullback block, so selling into strength avoids the reversion.
- **Why zero ($\rho \approx 0$) favors Buy-and-Hold:** Past blocks contain no predictive information about the next block (random walk).
- **Why positive ($\rho > +0.08$) favors Trend-Following:** Down blocks predict further down blocks ("catching a falling knife"), while up blocks predict continued rallies.
- **Why non-overlapping blocks & multiple horizons ($h \in \{1, 3, 5, 10, 20\}$, $\ell \in \{1, 2, 3\}$):**
  - Non-overlapping blocks avoid spurious correlation caused by rolling windows sharing overlapping days.
  - Scanning across block sizes $h$ reveals the **exact timescale of mean reversion** (1-day autocorrelation is often micro-noise too small to clear fees, while $h = 5$ or $10$ days aligns with realistic swing durations).
  - Checking lags $\ell = 1, 2, 3$ distinguishes immediate bounces ($\rho(h, 1) < 0$) from slower multi-week reversals ($\rho(h, 2) < 0$ or $\rho(h, 3) < 0$).

---

### 4.5 Reading the Combined Multi-Horizon Profile

| Short Horizon ($q, h, W \in \{5, 10\}$) | Medium/Long Horizon ($q, h, W \in \{20, 60\}$) | Market Structure | Recommended Strategy |
| :--- | :--- | :--- | :--- |
| $\text{VR} < 0.85$, $\rho < -0.08$, $\text{PF} > 5\times$ | $\text{VR} < 0.85$, $\lvert\mu\rvert/\sigma < 0.05$ | **Range-Bound Channel** (Scenario A) | **Mean-Reversion Swing / Buy-the-Dip** |
| $\text{VR} < 0.85$, $\rho < -0.08$, $\text{PF} > 5\times$ | $\text{VR} \ge 0.95$, $\mu/\sigma > 0.04$ | **High-Beta Uptrend + Deep Pullbacks** (Scenario B) | **Buy-the-Dip inside Macro Trend** |
| $\text{VR} \ge 1.0$, $\rho \ge 0$ | $\text{VR} > 1.05$, rolling $\mu/\sigma$ flips sign | **Boom-and-Bust Regimes** (Scenario C) | **Regime / SMA Trend-Timing** |
| $\text{VR} \approx 1.0$, $\text{PF} < 3\times$ (or low $\sigma$) | $\text{VR} \approx 1.0$, consistent $\mu/\sigma > 0.07$ | **Steady Low-Vol Bull Grind** (Scenario D) | **Passive Buy-and-Hold** |

---

## 5. Adapting Screening Metrics as RL Environment Features

While the multi-horizon diagnostics in Section 4 are ideal for offline market screening, feeding 15+ multi-lag rolling features directly into an on-policy PPO agent hurts learning due to:
1. **Short-window estimation noise:** Inside a 60-day warmup window, non-overlapping 5-day return autocorrelation has only 12 samples (standard error $\approx \pm 0.29$), and long-horizon metrics like $\text{VR}(60)$ require hundreds of bars of warmup.
2. **Feature bloat & collinearity:** Multi-lag variance ratios and autocorrelations measure the same cross-day covariance structure and inflate observation dimensionality.
3. **Unbounded scales (no `VecNormalize`):** Because `CryptoTraderEnv` supplies stationary, pre-scaled observations directly to the MLP without `VecNormalize`, features must be finite, scale-invariant, and well-bounded near `0.0`.

To give the agent regime awareness without increasing the 60-day warmup period, the four screening concepts are condensed into **three compact, strictly causal exogenous features** in [`src/trader/signals.py`](../src/trader/signals.py):

| Feature | Formula (Causal Trailing Window) | Scale & Zero Point | Purpose |
| :--- | :--- | :--- | :--- |
| **`log_vr_5`** | $\text{clip}\!\left(\ln\!\dfrac{\text{Var}_{W}(r_{5\text{d}}) + 5\epsilon_{\text{vr}}}{5(\text{Var}_{W}(r_{1\text{d}}) + \epsilon_{\text{vr}})},\; -1,\; 1\right)$ | $[-1.0, +1.0]$; `0.0` = random walk, `< 0` = mean-reverting, `> 0` = trending | Captures both Variance Ratio and multi-day return autocorrelation in a single lower-variance log-centered statistic. |
| **`drift_to_noise`** | $\text{clip}\!\left(\dfrac{\mu_{W}(r_{1\text{d}})}{\sigma_{W}(r_{1\text{d}}) + \epsilon},\; -1,\; 1\right)$ | $[-1.0, +1.0]$ (typically $[-0.3, +0.3]$); zero-centered | Identifies steady uptrends, sideways channels, and bear regimes over the trailing $W$ steps (default $W = 60$). |
| **`mean_pullback_20`** | Trailing 30-step mean of $\text{Pullback}_t(20) = \dfrac{\max_{i \in [0,19]} P_{t-i} - P_t}{\max_{i \in [0,19]} P_{t-i} + \epsilon}$ | $[0.0, 1.0)$ (typically $0.01\text{–}0.10$) | Restores the absolute dip magnitude erased by Z-scoring so the agent can judge whether pullbacks clear transaction fees. |

When [`CryptoTraderEnv`](../src/trader/environment.py#L138) is trained across all four scenarios (sampling `range_bound`, `high_beta_pullbacks`, `boom_and_bust`, and `steady_grind` on `reset()`), these three features let a single policy dynamically switch between **Mean-Reversion Swing**, **Regime Trend-Timing**, and **Buy-and-Hold**.
