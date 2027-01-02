# Multi-Scale Causal Feature Engineering (`signals.py`)

This document specifies the stationary, strictly causal feature engineering pipeline in [`src/trader/signals.py`](../src/trader/signals.py) for both daily (`dt == 1.0`) and minute/sub-minute (`1/86400 <= dt <= 1/1440`, e.g. `DT_MINUTE = 1 / 1440`) price series. Unsupported intermediate values (`1/1440 < dt < 1.0`) and sub-second values (`dt < 1/86400`) raise `ValueError`.

---

## 1. Motivation: Why Multi-Scale Horizons Matter at 1-Minute Resolution

The legacy daily pipeline uses bar-count lookbacks (`log_ret_window = 10`, `RSI = 14`, `BB = 20`, `SMA = 10 / 50`, `VR lag = 5`, `zscore_window = 60`). On daily bars those span **5–60 days**. Applied naively to 1-minute bars (`dt = 1/1440`), the exact same bar counts collapse to **5–60 minutes**:

- **OU mean reversion becomes invisible:** Scenario OU half-lives are ~3.1–4.3 days (`ou_theta` in `[0.15, 0.20]` per day). A 5-minute variance ratio or 1-minute autocorrelation sees effectively pure white noise.
- **Drift is drowned by diffusion:** At 1-minute scale, $\sigma_{\min} = \sigma_{\text{day}}/\sqrt{1440}$ is ~38× larger relative to $\mu_{\min} = \mu_{\text{day}}/1440$ than on daily bars.
- **Quadratic / $O(N \cdot W)$ rolling costs blow up:** Naive `sliding_window_view` reductions over $N = 525{,}600$ steps and $W = 20{,}160$ require tens of gigabytes of temporary memory.

Passing `dt` (in days) into `compute_stationary_price_features(..., dt=DT_MINUTE)` or `build_stationary_features(..., dt=DT_MINUTE)` switches cleanly to a **49-feature multi-scale pipeline** anchored in calendar time (minutes → hours → days → weeks → 50d/200d macro), implemented entirely with $O(N)$ vectorized NumPy and Cython-backed `pandas` rolling/expanding/EWM primitives (no Python loops over the price series).

When `dt == 1.0` (the default), the legacy daily schema (`log_ret_window + 16` features, documented in [`environment.md`](environment.md)) is preserved identically for backwards compatibility.

---

## 2. Multi-Scale Feature Specification (`1/86400 <= dt <= 1/1440`)

Calendar horizons $h_{\text{days}}$ are converted to integer bar counts via `max(minimum, round(h_days / dt))`. At `dt = DT_MINUTE = 1/1440`, the exact bar counts are: `1m = 1`, `5m = 5`, `15m = 15`, `1h = 60`, `4h = 240`, `1d = 1,440`, `1w = 10,080`, `2w = 20,160`, `50d = 72,000`, `200d = 288,000`.

Let $P_t > 0$, $\ell_t = \ln P_t$, $r_t = \ell_t - \ell_{t-1}$, $r^{(q)}_t = \ell_t - \ell_{t-q}$, $\epsilon = 10^{-8}$, and $\epsilon_{\text{vr}} = 10^{-12}$.

| Group | Feature Name(s) | Horizon / Window | Formula & Rationale | Range |
| :--- | :--- | :--- | :--- | :--- |
| **Log Returns** (10) | `norm_log_ret_{1m,5m,15m,1h,4h,1d,1w,2w,50d,200d}` | Lag $h \in \{1\text{m}, 5\text{m}, 15\text{m}, 1\text{h}, 4\text{h}, 1\text{d}, 1\text{w}, 2\text{w}, 50\text{d}, 200\text{d}\}$, scale ref `1w` | $r^{(h)}_t / (\sigma_{\text{1w}, t}\sqrt{h} + \epsilon)$. Brownian-scaled without drift subtraction so random-walk variance is $\approx 1$ at every scale while preserving trend direction and mean-reversion damping. | Unbounded ($\approx [-3, 3]$) |
| **Wilder RSI** (3) | `rsi_{1h,1d,14d}_centered` | $\alpha = 1/W$, $W \in \{1\text{h}, 1\text{d}, 14\text{d}\}$ | $\text{RSI}_W / 100 - 0.5$. Spans intraday overbought/oversold, swing cycles, and classic 14-day momentum. | $[-0.5, 0.5]$ |
| **Bollinger %B** (3) | `bb_pct_b_{1h,1d,1w}` | $W \in \{1\text{h}, 1\text{d}, 1\text{w}\}$, $2\sigma$ bands | $(P_t - (\text{SMA}_W - 2s_W)) / (4 s_W + \epsilon) - 0.5$. Captures short-term breakouts vs. weekly range position. | Centered at $0$ |
| **EMA Distances** (6) | `dist_ema_{1h,1d,1w,2w,50d,200d}` | Span $W \in \{1\text{h}, 1\text{d}, 1\text{w}, 2\text{w}, 50\text{d}, 200\text{d}\}$ | $(P_t - \text{EMA}_W) / (\text{EMA}_W + \epsilon)$. Smooth, lag-efficient trend deviation across intraday, swing, medium (50d), and secular (200d) scales. | Ratio |
| **EMA Crosses** (5) | `ema_cross_{1h_1d,1d_1w,1w_2w,2w_50d,50d_200d}` | Pairs `(1h,1d)`, `(1d,1w)`, `(1w,2w)`, `(2w,50d)`, `(50d,200d)` | $(\text{EMA}_{\text{fast}} - \text{EMA}_{\text{slow}}) / (\text{EMA}_{\text{slow}} + \epsilon)$. Encodes multi-scale trend alignment including the classic 50d/200d Golden/Death Cross. | Ratio |
| **Variance Ratio** (4) | `log_vr_{15m_1d,4h_1w,1d_2w}`, `exp_log_vr_1d` | `(lag, window)` = `(15m,1d)`, `(4h,1w)`, `(1d,2w)`, `(1d, expanding)` | $\text{clip}(\ln((\text{Var}(r^{(q)}) + q\epsilon_{\text{vr}}) / (q(\text{Var}(r) + \epsilon_{\text{vr}}))), -1, 1)$. The `1d` lag over `2w` / expanding window matches the 3–4 day OU half-life while `15m_1d` detects intraday whipsaw. | $[-1, 1]$ |
| **Drift-to-Noise** (5) | `drift_to_noise_{1d,1w,2w,50d,200d}` | $W \in \{1\text{d}, 1\text{w}, 2\text{w}, 50\text{d}, 200\text{d}\}$ | $\text{clip}((\mu_W / \Delta t) / (\sigma_W / \sqrt{\Delta t} + \epsilon), -1, 1)$. Dailyized Sharpe ratio—invariant to sampling granularity `dt`. | $[-1, 1]$ |
| **Realized Volatility** (5) | `vol_{1h,1d,1w,50d}`, `exp_vol` | $W \in \{1\text{h}, 1\text{d}, 1\text{w}, 50\text{d}, \text{expanding}\}$ | $\sigma_W / \sqrt{\Delta t}$. Dailyized volatility—granularity-invariant and exposes vol compression/spikes (e.g., breakouts, crashes). | $[0, \infty)$ |
| **Autocorrelation** (4) | `autocorr_{15m_1d,1h_1w,1d_2w}`, `exp_autocorr_1d` | `(lag, window)` = `(15m,1d)`, `(1h,1w)`, `(1d,2w)`, `(1d, expanding)` | Pearson correlation between non-overlapping consecutive returns $(r^{(q)}_{t-q}, r^{(q)}_t)$ computed via `cov / (sqrt(var_u * var_v) + eps)`, clipped to $[-1, 1]$. Directly exposes mean reversion (`< 0`) vs. momentum (`> 0`). | $[-1, 1]$ |
| **Mean Pullback** (4) | `mean_pullback_{4h,1d,1w,50d}` | Peak window = Mean window $\in \{4\text{h}, 1\text{d}, 1\text{w}, 50\text{d}\}$ | Trailing mean of $(M_{W, t} - P_t)/(M_{W, t} + \epsilon)$ where $M_{W, t} = \max_{0 \le i < W} P_{t-i}$. Preserves absolute dip scale erased by Z-scoring for fee-aware swing sizing and medium-term drawdown tracking. | $[0, 1)$ |

**Total:** **49 features** (plus endogenous state features in `CryptoTraderEnv`, e.g., 50 dims by default).

### Warmup Policy
- Every rolling/EMA/EWM feature requires its **full** calendar lookback before becoming valid (no truncated fake windows disguised as 200-day signals).
- At `dt = DT_MINUTE`, `start_step = 288,000` bars (**200.0 days**). Default training configs use `duration_days = 565` (200d warmup + 365d = **525,600** tradable 1-minute steps).
- `CryptoTraderEnv` raises `ValueError` if a series length is $\le \text{start\_step} + 1$.
- `CryptoTraderEnv` automatically forwards `gbm_kwargs["dt"]` when generating dynamic GBM paths, and also accepts an explicit `dt=...` keyword argument (which overrides `gbm_kwargs["dt"]`).
- In multi-scale mode, `log_ret_window` and `zscore_window` are still validated for input safety, but are unused (superseded by the fixed calendar horizons above).

---

## 3. Causality, Stationarity & Numerical Stability

- **Strict causality (zero lookahead leakage):** Every operator (`diff`, shift `lag`, `rolling(min_periods=W)`, `expanding(min_periods=2)`, `ewm(adjust=False)`) depends strictly on prices at indices $\le t$. Verified by unit tests proving mutating `prices[cutoff:]` by $1000\times$ leaves every row at $t < \text{cutoff}$ unchanged (`atol=1e-12`).
- **Price-level stationarity:** Every feature depends exclusively on log returns, return variances/correlations, or dimensionless price ratios. Verified by unit tests multiplying prices by $500\times$ (`rtol=1e-5, atol=1e-5`).
- **Flat-series safety:** Denominators use `EPSILON = 1e-8` / `VR_EPSILON = 1e-12` (scaled by `pair_count - 1` for rolling autocorrelation and `counts - 1` for expanding autocorrelation), guaranteeing strictly finite values on constant price series. On flat prices, zero-centered RSI and Bollinger `%B` output `-0.5` (because `0 / (0 + EPSILON) = 0`), while return, trend, volatility, variance-ratio, autocorrelation, and pullback features output `0.0`.
- **No catastrophic cancellation:** Rolling means, variances, covariances, and maxima use `pandas`'s Cython online rolling engine rather than naive `cumsum(x^2) - cumsum(x)^2 / W`. Verified by a $1000\times$ step-jump recovery test confirming finite-window features agree with a clean post-jump slice to `rtol=1e-9, atol=1e-9`.

---

## 4. Benchmark on 525,600 Steps (1-Year, 1-Minute Series)

Measured on `sample_gbm_scenario(("steady_grind",), seed=42, dt=DT_MINUTE, duration_days=365)` (pandas 2.3.3, numpy 2.4.2):

- **Wall-clock time:** **~692.5 ms** for all 39 features over 525,600 bars.
- **Feature matrix footprint:** **156.4 MiB** (`float64`) during computation; **78.2 MiB** (`float32`) stored in `CryptoTraderEnv.price_features` per ADR-0001 `IMP-002`.
- **Peak traced allocation:** **~385.0 MiB** (transient during `np.column_stack`).
- **Empirical regime separation (seed 7, 1-year 1-minute):**
  - `range_bound`: `ret_std(1m/1h/1d/2w) = 1.00 / 1.00 / 0.93 / 0.47`, `log_vr_1d_2w = -0.214`, `autocorr_1d_2w = -0.195`, `drift_to_noise_2w = +0.010`, `mean_pullback_1w = 0.0285`.
  - `steady_grind`: `ret_std(1m/1h/1d/2w) = 1.00 / 1.00 / 0.99 / 0.70`, `log_vr_1d_2w = -0.110`, `autocorr_1d_2w = -0.128`, `drift_to_noise_2w = +0.116`, `mean_pullback_1w = 0.0124`.
