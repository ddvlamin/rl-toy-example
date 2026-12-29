# Stochastic Price Generation: Geometric Brownian Motion & Ornstein-Uhlenbeck (AR(1))

This document explains the mathematical model and vectorized NumPy implementation behind [`generate_gbm_regimes()`](../src/trader/random_walk.py) in [`src/trader/random_walk.py`](../src/trader/random_walk.py), which generates synthetic price series at configurable step size `dt` (daily by default, down to 1-minute resolution) with controllable upward, horizontal, and downward trend regimes for training and evaluating [`CryptoTraderEnv`](../src/trader/environment.py).

---

## 1. Model Overview

A single price trajectory $P_0, P_1, \dots, P_{T-1}$ is constructed in **log-price space** as the sum of two independent stochastic processes:

1. **A permanent piecewise-drift Geometric Brownian Motion (GBM) trend** (`log_price_trend`), representing macro bull, sideways, and bear regimes.
2. **A temporary zero-mean Ornstein-Uhlenbeck (OU) / AR(1) cycle** (`ou_cycle`, denoted $X_t$), representing short-term overbought/oversold swings that mean-revert back toward the macro trend.

Exponentiating their sum guarantees strictly positive prices at every timestep:

$$P_t = P_0 \cdot \exp\left(\text{log\_price\_trend}_t + X_t\right) = \underbrace{P_0 e^{\text{log\_price\_trend}_t}}_{\text{permanent GBM trend}} \cdot \underbrace{e^{X_t}}_{\text{temporary OU swing}}$$

At $t = 0$, both `log_returns[0]` and `ou_shocks[0]` are set to `0.0`, guaranteeing $P_0 = \text{initial\_price}$.

---

## 2. Component 1: Piecewise-Drift Geometric Brownian Motion (GBM)

### 2.1 Discrete-Time Formula & Term-by-Term Semantics

In [`src/trader/random_walk.py`](../src/trader/random_walk.py), the macro trend is simulated over configurable step size `dt` in days (defaulting to $\Delta t = 1$ for daily steps; `dt = 1 / 1440` for 1-minute resolution). The snippet below shows the general `dt`-scaled form:

```python
mu_t = np.repeat(drifts_arr, step_lengths)
n_steps = int(mu_t.size)
shocks = rng.standard_normal(n_steps)
vol_step = volatility * math.sqrt(dt)
log_returns = (mu_t - 0.5 * volatility**2) * dt + vol_step * shocks
log_returns[0] = 0.0
log_price_trend = np.cumsum(log_returns)
```

For the daily base case ($\Delta t = 1$), this simplifies mathematically to:

$$\underbrace{r_t}_{\text{log\_returns}} = \underbrace{\left(\mu_t - \frac{1}{2}\sigma^2\right)}_{\text{effective log-drift}} + \underbrace{\sigma \cdot Z_t}_{\text{scaled random shock}}, \qquad Z_t \sim \mathcal{N}(0, 1)$$

| Term | Code Variable | Meaning |
| :--- | :--- | :--- |
| $\mu_t$ | `mu_t` | Piecewise daily target drift for the current regime (`> 0` bull, `0` sideways, `< 0` bear). |
| $Z_t$ | `shocks` | Independent standard normal daily market surprise, $\mathcal{N}(0, 1)$. |
| $\sigma \cdot Z_t$ | `volatility * shocks` | Diffusion noise with daily standard deviation $\sigma$. |
| $-\frac{1}{2}\sigma^2$ | `- 0.5 * volatility**2` | **Itô / volatility drag correction** so that expected price growth matches $e^{\mu_t}$ regardless of volatility. |

---

### 2.2 Why Subtract $\frac{1}{2}\sigma^2$? (Expectation Proof)

Because $e^x$ is strictly convex, symmetric normal shocks in the exponent do not average out to $1$: positive shocks expand prices by more than equal-sized negative shocks shrink them. Specifically, for $Z_t \sim \mathcal{N}(0, 1)$:

$$\mathbb{E}\left[e^{\sigma Z_t}\right] = e^{\frac{1}{2}\sigma^2}$$

#### Derivation by Completing the Square
Using the standard normal PDF $f(z) = \frac{1}{\sqrt{2\pi}} e^{-\frac{z^2}{2}}$:

$$\mathbb{E}\left[e^{\sigma Z_t}\right] = \int_{-\infty}^{\infty} e^{\sigma z} \cdot \frac{1}{\sqrt{2\pi}} e^{-\frac{z^2}{2}} \, dz = \frac{1}{\sqrt{2\pi}} \int_{-\infty}^{\infty} e^{-\frac{1}{2}(z^2 - 2\sigma z)} \, dz$$

Completing the square via $z^2 - 2\sigma z = (z - \sigma)^2 - \sigma^2$:

$$-\frac{1}{2}(z^2 - 2\sigma z) = -\frac{(z - \sigma)^2}{2} + \frac{1}{2}\sigma^2$$

Factoring the constant $e^{\frac{1}{2}\sigma^2}$ outside the integral leaves the PDF of $\mathcal{N}(\sigma, 1)$, which integrates to $1$:

$$\mathbb{E}\left[e^{\sigma Z_t}\right] = e^{\frac{1}{2}\sigma^2} \underbrace{\int_{-\infty}^{\infty} \frac{1}{\sqrt{2\pi}} e^{-\frac{(z - \sigma)^2}{2}} \, dz}_{=\,1} = e^{\frac{1}{2}\sigma^2}$$

*(Equivalently, expanding $e^{\sigma Z_t} = \sum_{n=0}^{\infty} \frac{(\sigma Z_t)^n}{n!}$ eliminates odd moments $\mathbb{E}[Z_t^{2k+1}] = 0$ and leaves even moments $\mathbb{E}[Z_t^{2k}] = (2k-1)!!$, summing to $\sum_{k=0}^{\infty} \frac{1}{k!}\left(\frac{\sigma^2}{2}\right)^k = e^{\frac{1}{2}\sigma^2}$.)*

Subtracting $\frac{1}{2}\sigma^2$ in the exponent cancels this convexity bias so that volatility does not inflate the expected return:

$$\mathbb{E}\left[\frac{P_t}{P_{t-1}}\right] = \mathbb{E}\left[e^{(\mu_t - \frac{1}{2}\sigma^2) + \sigma Z_t}\right] = e^{\mu_t - \frac{1}{2}\sigma^2} \cdot e^{+\frac{1}{2}\sigma^2} = e^{\mu_t}$$

---

### 2.3 Continuous-Time Derivation (Itô's Lemma)

In continuous time, GBM is defined by the stochastic differential equation (SDE):

$$\frac{dP_t}{P_t} = \mu \, dt + \sigma \, dW_t \implies dP_t = P_t(\mu \, dt + \sigma \, dW_t)$$

where $dW_t = \sqrt{dt} \cdot Z_t$ is an infinitesimal Brownian increment with $\text{Var}(dW_t) = dt$.

1. **Second-Order Taylor Expansion of $\ln(P_t)$:**
   Using $\frac{d}{dP}(\ln P) = \frac{1}{P}$ and $\frac{d^2}{dP^2}(\ln P) = -\frac{1}{P^2}$:
   $$d(\ln P_t) = \frac{1}{P_t}\, dP_t - \frac{1}{2 P_t^2}\, (dP_t)^2 + \dots$$
   Unlike deterministic calculus (where $(dt)^2$ vanishes), Brownian motion satisfies $dW_t \propto \sqrt{dt}$, so **$(dP_t)^2$ contains a first-order $dt$ term** that must be retained.

2. **Expand $(dP_t)^2$:**
   $$(dP_t)^2 = P_t^2 \left[\mu^2 (dt)^2 + 2\mu\sigma (dt \cdot dW_t) + \sigma^2 (dW_t)^2\right]$$
   As $dt \to 0$, $(dt)^2 \to 0$ and $dt \cdot dW_t \propto (dt)^{3/2} \to 0$, while $(dW_t)^2 = dt$ (since $\mathbb{E}[Z_t^2] = 1$), leaving:
   $$(dP_t)^2 = P_t^2 \sigma^2 \, dt$$
   All higher-order terms $(dP_t)^k$ ($k \ge 3$) vanish as $dt \to 0$.

3. **Substitute Back and Simplify:**
   $$d(\ln P_t) = \frac{1}{P_t}\left[P_t(\mu \, dt + \sigma \, dW_t)\right] - \frac{1}{2 P_t^2}\left[P_t^2 \sigma^2 \, dt\right] = \left(\mu - \frac{1}{2}\sigma^2\right) dt + \sigma \, dW_t$$

4. **Integrate Over One Day ($s \in [t-1, t]$, $\Delta t = 1$):**
   Because the left-hand side is an exact total differential $d(\ln P_s)$, the Fundamental Theorem of Calculus gives the endpoint difference:
   $$\int_{t-1}^{t} d(\ln P_s) = \Big[\ln(P_s)\Big]_{s=t-1}^{s=t} = \ln(P_t) - \ln(P_{t-1})$$
   Integrating the right-hand side over $\Delta t = 1$ yields the exact discrete log-return formula:
   $$\ln(P_t) - \ln(P_{t-1}) = \left(\mu_t - \frac{1}{2}\sigma^2\right) + \sigma Z_t$$

---

## 3. Component 2: Ornstein-Uhlenbeck (AR(1)) Mean-Reverting Swings

Pure GBM increments are independent and memoryless: once a random shock moves the price, there is no pull back toward the trend, leaving mean-reversion oscillators (RSI, Bollinger `%B`) without predictive edge. Adding a zero-mean **Ornstein-Uhlenbeck (OU) / AR(1)** process $X_t$ acts like a rubber band anchored to the GBM trend—producing realistic short-term oversold dips and overbought rallies.

### 3.1 Discrete AR(1) Recurrence & Parameter Semantics

For each step $t \ge 1$ starting from $X_0 = 0$:

$$X_t = (1 - \theta)\, X_{t-1} + \sigma_{\text{ou}} \, \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, 1)$$

- **`ou_theta` ($\theta \in [0, 1]$) — Mean-Reversion Speed:**
  - Sets persistence $\phi = 1 - \theta$. Each step decays a fraction $\theta$ of yesterday's deviation back toward $0$.
  - **Half-life** of a swing:
    $$t_{1/2} = \frac{\ln(0.5)}{\ln(1 - \theta)}$$
    For example, `ou_theta = 0.15` ($\phi = 0.85$) gives a half-life of **~4.3 days**; smaller `ou_theta` (e.g. `0.05`) produces multi-week cycles; `ou_theta = 0.0` disables the OU component.
- **`ou_sigma` ($\sigma_{\text{ou}} \ge 0$) — Swing Shock Amplitude:**
  - Scales the daily random displacement away from the trend.
  - Unlike GBM (whose variance grows linearly forever), $X_t$ converges to a **finite stationary standard deviation**:
    $$\text{Std}(X_\infty) = \frac{\sigma_{\text{ou}}}{\sqrt{1 - (1 - \theta)^2}} = \frac{\sigma_{\text{ou}}}{\sqrt{2\theta - \theta^2}}$$
    - With `ou_theta = 0.15`, `ou_sigma = 0.0040` (MSCI World preset) $\implies \text{Std}(X_\infty) \approx 0.76\%$.
    - With `ou_theta = 0.15`, `ou_sigma = 0.0200` (default) $\implies \text{Std}(X_\infty) \approx 3.8\%$.

---

### 3.2 Relationship Between Continuous-Time OU and Discrete AR(1)

An **AR(1)** process with $0 < \phi < 1$ is the **exact discrete-time sampling** of a continuous-time **Ornstein-Uhlenbeck** process at fixed intervals $\Delta t$.

Starting from the zero-mean continuous OU SDE:

$$dX_t = -\kappa X_t \, dt + \sigma \, dW_t \qquad (\kappa > 0)$$

Multiplying by the integrating factor $e^{\kappa s}$, integrating from $t - \Delta t$ to $t$, and dividing by $e^{\kappa t}$ yields:

$$X_t = e^{-\kappa \Delta t} X_{t - \Delta t} + \sigma \int_{t - \Delta t}^{t} e^{-\kappa(t - s)} \, dW_s$$

By Itô isometry, the stochastic integral is zero-mean Gaussian with variance $\sigma^2 \int_{t-\Delta t}^t e^{-2\kappa(t-s)}\,ds = \frac{\sigma^2}{2\kappa}(1 - e^{-2\kappa \Delta t})$, yielding the exact AR(1) transition:

$$X_t = \underbrace{e^{-\kappa \Delta t}}_{\phi} X_{t - \Delta t} + \underbrace{\sigma \sqrt{\frac{1 - e^{-2\kappa \Delta t}}{2\kappa}}}_{\sigma_{\text{ou}}} \, \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, 1)$$

| Property | Continuous OU | Discrete AR(1) ($\Delta t = 1$) | In [`random_walk.py`](../src/trader/random_walk.py) |
| :--- | :---: | :---: | :--- |
| **Persistence** | $e^{-\kappa \Delta t}$ | $\phi$ | `phi = 1.0 - ou_theta` *(exact match for $\kappa = -\ln(1-\theta)$; Euler-Maruyama approximation for small $\theta$)* |
| **Step Shock Std** | $\sigma \sqrt{\frac{1 - e^{-2\kappa\Delta t}}{2\kappa}}$ | $\sigma_{\text{ou}}$ | `ou_sigma` |
| **Stationary Variance** | $\dfrac{\sigma^2}{2\kappa}$ | $\dfrac{\sigma_{\text{ou}}^2}{1 - \phi^2}$ | $\dfrac{\text{ou\_sigma}^2}{1 - (1 - \text{ou\_theta})^2}$ |

> **Domain Note:** Every sampled continuous-time OU process has $\phi = e^{-\kappa \Delta t} \in (0, 1)$ (non-negative persistence). Discrete AR(1) also permits $\phi \in (-1, 0)$ (sign-alternating oscillations), which has no real continuous OU counterpart. `_validate_gbm_params()` constrains `ou_theta` to $[0, 1]$, keeping $\phi \in [0, 1]$.

---

### 3.3 Linear-Time Vectorized Implementation ($O(N)$, No Python Loops)

Unrolling $X_t = \phi_{\text{step}} X_{t-1} + \sigma_{\text{ou,step}} \varepsilon_t$ from $X_0 = 0$ is algebraically identical to an exponentially weighted moving average with smoothing factor $\alpha = \theta_{\text{step}} = 1 - \phi_{\text{step}}$ applied to scaled shocks $s_t = (\sigma_{\text{ou,step}} / \theta_{\text{step}})\varepsilon_t$ (with $s_0 = 0$):

$$y_0 = 0, \qquad y_t = (1 - \theta_{\text{step}})\, y_{t-1} + \theta_{\text{step}} \cdot \frac{\sigma_{\text{ou,step}}}{\theta_{\text{step}}}\varepsilon_t = \phi_{\text{step}}\, y_{t-1} + \sigma_{\text{ou,step}}\,\varepsilon_t$$

[`src/trader/random_walk.py`](../src/trader/random_walk.py) computes this recurrence in $O(N)$ time and $O(N)$ memory via Cython-backed `pandas.Series.ewm`:

```python
theta_step, sigma_ou_step = _rescale_ou_params(ou_theta, ou_sigma, dt)
ou_shocks = rng.standard_normal(n_steps)
ou_shocks[0] = 0.0
scaled_shocks = (sigma_ou_step / theta_step) * ou_shocks
ou_cycle = (
    pd.Series(scaled_shocks)
    .ewm(alpha=theta_step, adjust=False)
    .mean()
    .to_numpy(dtype=np.float64)
)
```

For sub-daily step sizes $\Delta t$ (e.g., $\Delta t = 1/1440$ day for 1-minute resolution over 1 year = $525{,}600$ steps), `_rescale_ou_params()` maps daily parameters continuously via $\kappa = -\ln(1 - \theta_{\text{day}})$, $\theta_{\text{step}} = 1 - e^{-\kappa \Delta t}$, and $\sigma_{\text{ou,step}} = \sigma_\infty \sqrt{1 - e^{-2\kappa \Delta t}}$, preserving both calendar-day half-life and stationary swing standard deviation $\sigma_\infty$.

---

## 4. Parameter Reference & Environment Integration

### 4.1 Function Parameters (`generate_gbm_regimes`)

| Parameter | Type | Default | Constraint | Description |
| :--- | :--- | :--- | :--- | :--- |
| `regime_lengths` | `Sequence[int]` | `(100, 80, 90, 85)` | Non-empty, all $\ge 1$, same length as `regime_drifts` | Duration in days per regime whenever `duration_days` and `total_steps` are `None` (for any `dt`); otherwise relative weights used to allocate steps across regimes. |
| `regime_drifts` | `Sequence[float]` | `(0.003, 0.0, -0.0025, 0.002)` | All finite | Daily drift $\mu$ per regime. |
| `volatility` | `float` | `0.015` | Finite, $\ge 0$ | Daily GBM diffusion volatility $\sigma$. |
| `ou_theta` | `float` | `0.15` | Finite, $\in [0, 1]$ | OU mean-reversion speed $\theta$ (`0` disables OU). |
| `ou_sigma` | `float` | `0.02` | Finite, $\ge 0$ | OU daily shock standard deviation $\sigma_{\text{ou}}$. |
| `initial_price` | `float` | `100.0` | Finite, $> 0$ | Starting asset price $P_0$. |
| `seed` | `int \| np.random.Generator \| None` | `None` | Optional | Seed or NumPy `Generator` for reproducibility. |
| `dt` | `float` | `1.0` | Finite, $> 0$ | Step size in days (`1.0` daily, `1/1440` 1-minute). |
| `duration_days` | `float \| None` | `None` | Finite, $> 0$ (mutually exclusive with `total_steps`) | Optional episode length in calendar days (`round(duration_days / dt)` steps). |
| `total_steps` | `int \| None` | `None` | $\ge 1$ (mutually exclusive with `duration_days`) | Optional exact number of generated steps allocated proportionally across regimes. |

### 4.2 Integration with `CryptoTraderEnv`

When [`CryptoTraderEnv`](../src/trader/environment.py#L138) is instantiated with `crypto_prices=None`, it enters dynamic GBM mode:
- On initialization, it generates an initial series via `generate_gbm_regimes(**gbm_kwargs)`.
- On every `env.reset(seed=...)`, it regenerates a fresh stochastic series using Gymnasium's `self.np_random` generator and recomputes all stationary features before returning the initial post-warmup observation.

For calibration against real **MSCI World ETF (`IWDA.AS`)** closing prices, see [`notebook/msci_world_gbm.ipynb`](../notebook/msci_world_gbm.ipynb). For regime presets comparing Swing / Buy-the-Dip vs. Buy-and-Hold behavior, see [`docs/swing_vs_buy_and_hold.md`](swing_vs_buy_and_hold.md) and [`notebook/swing_vs_buy_and_hold.ipynb`](../notebook/swing_vs_buy_and_hold.ipynb).
