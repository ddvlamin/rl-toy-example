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

| Metric | Definition | Favor **Swing / Buy-the-Dip** | Favor **Buy-and-Hold** |
| :--- | :--- | :---: | :---: |
| **1. Variance Ratio $\text{VR}(q)$** | $\dfrac{\text{Var}(r_{q\text{-day}})}{q \cdot \text{Var}(r_{1\text{-day}})}$ (e.g. $q = 10$) | **$\text{VR}(q) < 0.85$** *(mean-reverting swing)* or **$> 1.05$** *(regime trend-timing)* | **$\text{VR}(q) \approx 1.0$** *(random walk with steady drift)* |
| **2. Drift-to-Noise Ratio** | $\dfrac{\mu_{\text{daily}}}{\sigma_{\text{daily}}}$ *(daily Sharpe)* | **$\lvert \mu \rvert / \sigma < 0.05$** *(oscillations dominate drift)* | **$\mu / \sigma > 0.08$** *(drift dominates noise)* |
| **3. Pullback-to-Fee Ratio** | $\dfrac{\text{Mean 20d Pullback}}{2f}$ | **$> 5\times$** *(pullbacks easily clear fees)* | **$< 3\times$** *(fees + drift consume dips)* |
| **4. 5-Day Return Autocorrelation** | $\text{corr}(r_{t,\,5\text{d}},\; r_{t-5,\,5\text{d}})$ | **$< -0.08$** *(dips reliably rebound)* | **$\ge 0.0$** *(momentum persists)* |

### 4.1 Understanding the Pullback-to-Fee Ratio

The **Pullback-to-Fee Ratio** measures how many times larger a typical short-term dip is than the round-trip transaction cost ($\approx 2f$ from Section 1):

$$\text{Pullback-to-Fee Ratio} = \frac{\text{Mean 20d Pullback}}{2f}$$

1. **Computing the 20-day Pullback:**
   On each trading day $t$, measure how far today's price $P_t$ sits below the highest price reached over the trailing 20 trading days ($\approx 1$ month):
   $$\text{Pullback}_t = \frac{\max(P_{t-19}, \dots, P_t) - P_t}{\max(P_{t-19}, \dots, P_t)}$$
   - At a 20-day high, $\text{Pullback}_t = 0\%$.
   - If price peaked at `€100` within the last 20 days and sits at `€96` today, $\text{Pullback}_t = 4\%$.
   - Averaging $\text{Pullback}_t$ over the series gives `Mean 20d Pullback`, representing the typical dip depth available to a swing trader.

2. **Why the Threshold Is $> 5\times$ (Not Just $> 1\times$):**
   A ratio of $1.0\times$ only breaks even under **perfect** peak-to-trough execution. Real agents and indicators typically capture only **30%–50%** of a swing and incur occasional false signals:
   - **Ratio $< 3\times$ (Fees erode the strategy):** For example, MSCI World (`Mean 20d Pullback ≈ 1.7%`) with a $1\%$ per-side fee ($2f = 2.0\%$) yields $\frac{1.7\%}{2.0\%} = 0.85\times$—even capturing the entire average dip loses money. At $2\times$ ($4\%$ dip vs. $2\%$ round-trip fee), capturing $40\%$ of the move yields $1.6\% < 2.0\%$ fee.
   - **Ratio $> 5\times$ (Sufficient margin for imperfect timing):** With a `4.1%–4.5%` average pullback and a $0.1\%$ ETF fee ($2f = 0.2\%$), the ratio is $\approx 20\times$. Even capturing $25\%$ of a dip ($\approx 1\%$) comfortably clears the $0.2\%$ round-trip cost.

3. **Necessary, Not Sufficient:**
   A high Pullback-to-Fee Ratio confirms that **transaction costs will not block active trading**, not that dips will reliably rebound. For instance, MSCI World at a $0.1\%$ fee has a ratio of $\approx 8.5\times$, yet Buy-and-Hold still wins because $\text{VR}(10) \approx 1.0$ and $\mu/\sigma > 0.07$ (shallow random pullbacks inside a steady uptrend). Always evaluate it alongside $\text{VR}(q)$, Drift-to-Noise, and 5-day return autocorrelation.
