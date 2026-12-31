# Multi-Scenario PPO Bottlenecks & Next-Step Improvements

## 1. Context & Diagnostic Evidence

After implementing dense step excess log-return rewards ([`reward_step_excess_log_return`](../src/trader/rewards.py)), zeroing conflicting shaping penalties, extending the planning horizon (`gamma=0.995`, `gae_lambda=0.95`, reward-only `VecNormalize`), balancing 8 parallel scenario workers (`2` per scenario), ablating sunk-cost endogenous features, and adding 20-step regime features (`log_vr_5_20`, `drift_to_noise_20`), overall `rollout/success_rate` still plateaus near `~50–55%`:

| Scenario | Current 4-Scenario PPO (`logs/env_*.monitor.csv`, last 100 eps) | Isolated PPO (200k steps, single scenario) | Pure Buy & Hold | Universal BB Swing (`bb < -0.25` / `> 0.25`) | Universal SMA Cross (`sma_cross > 0` / `< 0`) | Scenario-Known Causal Heuristic |
|---|---:|---:|---:|---:|---:|---:|
| `range_bound` | `+0.188` (`98.5%`) | — | `-0.005` (`20.3%` > / `100%` >=) | `+0.269` (`99.7%`) | `-0.324` (`0.3%`) | `+0.269` (`99.7%`) |
| `high_beta_pullbacks` | `+0.097` (`75.5%`) | — | `-0.005` (`16.7%` > / `100%` >=) | `+0.074` (`68.7%`) | `-0.318` (`1.3%`) | `+0.074` (`68.7%`) |
| `boom_and_bust` | `-0.063` (`31.0%`) | **`+0.117` (`74.0%`)** | `-0.005` (`21.0%` > / `100%` >=) | `-0.140` (`17.7%`) | **`+0.143` (`83.3%`)** | **`+0.122` (`80.0%`)** |
| `steady_grind` | `-0.099` (`5.0%`) | **`-0.0065` (`20.0%` >)** | **`-0.005` (`17.7%` > / `100%` >=)** | `-0.154` (`4.3%`) | `-0.073` (`18.3%`) | **`-0.005` (`100%` >=)** |
| **Overall (4-scenario avg)** | **`+0.031` (`52.5%`)** | — | `-0.005` (`18.9%` > / `100%` >=) | `+0.012` (`47.6%`) | `-0.143` (`25.8%`) | **`+0.115` (`66.5%` > / `87.1%` >=)** |

### Key Takeaway from the Diagnostics

The isolated runs prove that **the reward function, horizon, and MLP policy can already solve `boom_and_bust` (`+0.117`, `74%`) and `steady_grind` (`-0.0065`, within `0.15%` of Buy & Hold) in just 200k steps**. The failure in joint 4-scenario training is caused by three distinct issues detailed below:

1. **Metric artifact:** Strict `>` in [`success_vs_buy_and_hold`](../src/trader/environment.py#L62-L64) scores optimal Buy-and-Hold on `steady_grind` as a failure `~80%` of the time.
2. **Observation representation & scaling:** Missing realized volatility/autocorrelation plus unnormalized feature variance (up to `2,700×` spread) starve the regime-identifying inputs.
3. **Optimization local optimum:** Fast mean-reversion rewards collapse policy entropy early onto a single universal **BB Swing** policy before the agent learns to switch strategies across contrasting regimes.

---

## 2. Point 1: Fixing `success_vs_buy_and_hold` Strict Inequality

### 2.1 Why Pure Buy-and-Hold Is Optimal in `steady_grind`

In [`src/trader/random_walk.py`](../src/trader/random_walk.py#L37-L44):

```python
"steady_grind": {
    "regime_lengths": (100, 80, 90, 85),
    "regime_drifts": (0.0012, -0.0004, 0.0013, 0.0002),
    "volatility": 0.0065,
    "ou_theta": 0.15,
    "ou_sigma": 0.0040,
}
```

- **Swings do not clear transaction costs:** Short-term mean-reverting volatility is `ou_sigma = 0.0040` (`0.40%`), smaller than a single-side trading fee `f = 0.005` (`0.50%`) and less than half the round-trip hurdle `2f = 1.0%`.
- **The only negative-drift leg is indistinguishable from noise:** Regime 2 drifts `-0.0004/day` over `80` days (`-3.2%` mean), while cumulative GBM diffusion noise is $0.0065 \sqrt{80} \approx 5.8\%$ — a signal-to-noise ratio of only $0.55\sigma$. Exiting and re-entering costs `1.0%` in guaranteed fees plus missed rallies on upward realizations.
- Therefore, the Bayes-optimal causal policy on `steady_grind` is to buy at `start_step` and hold until termination, yielding cumulative excess log-return `ln(1 - f) = -0.0050` and final portfolio value **identical** to the fee-adjusted Buy-and-Hold baseline:
  $$V_T = V_0 (1 - f) \frac{P_T}{P_{t_0}} = V_{\text{baseline}, T}$$

### 2.2 Why Strict `>` Breaks `success_rate`

In [`src/trader/environment.py`](../src/trader/environment.py#L62-L64):

```python
def success_vs_buy_and_hold(env: CryptoTraderEnv) -> bool:
    """Return True if portfolio value exceeds fee-adjusted Buy-and-Hold baseline."""
    return bool(env._get_assets_value() > env.get_baseline_value(include_fee=True))
```

When an agent executes Pure Buy-and-Hold:
- Portfolio value is computed as `((V_0 * (1 - f)) / P_0) * P_T`.
- Baseline value is computed as `(V_0 * (1 - f)) * (P_T / P_0)`.
- Mathematically these are identical, so the strict `>` check evaluates to `True` only `~18–20%` of the time due to IEEE-754 floating-point rounding order (`±1e-13`).
- Even the isolated `steady_grind` PPO agent—which achieved near-optimal `rew = -0.0065`—was graded at only **`20.0%` success**. Across 4 equally weighted scenarios, this artificially caps the achievable `rollout/success_rate` at `~66.5%` instead of `~87.1%`.

### 2.3 Recommended Fix

Replace strict `>` with a floating-point tolerance check (or add a companion `success_match_or_beat_buy_and_hold` and use it as default):

```python
def success_vs_buy_and_hold(env: CryptoTraderEnv, rel_tol: float = 1e-9) -> bool:
    """Return True if portfolio value matches or exceeds fee-adjusted Buy-and-Hold."""
    portfolio = env._get_assets_value()
    baseline = env.get_baseline_value(include_fee=True)
    return bool(portfolio >= baseline * (1.0 - rel_tol))
```

- **Effect on `range_bound`, `high_beta_pullbacks`, `boom_and_bust`:** Unchanged (active policies rarely finish within `1e-9` of Buy-and-Hold).
- **Effect on `steady_grind`:** Matching Buy-and-Hold registers `100%` instead of `~18%` float noise, aligning `rollout/success_rate` with the actual economic objective.
- **Note for reporting:** In evaluation notebooks, you can still report both `>= B&H (%)` (matches or beats) and strictly `> B&H (%)` alongside mean excess log-return `mean(r)`.

---

## 3. Point 2: Adding Realized Volatility & Autocorrelation + Fixing Observation Scale

### 3.1 Problem A: Up to 2,700× Feature Variance Disparity under `norm_obs=False`

Measured raw standard deviations of the current 20 market features across all four scenarios:

| Feature Group | Features | Raw Std | Relative Variance vs. `norm_log_ret` |
|---|---|---:|---:|
| Standardized returns | `norm_log_ret_lag_9` … `norm_log_ret` (10 dims) | `0.99` | `1.00×` (10 dims $\implies \sum \text{var} \approx 10.0$) |
| Fast VR & Bollinger | `log_vr_5_20`, `bb_pct_b`, `log_vr_5` | `0.30–0.46` | `0.09×–0.21×` |
| Drift & RSI | `drift_to_noise_20`, `drift_to_noise`, `rsi_centered` | `0.10–0.19` | `0.01×–0.04×` |
| SMA distances & cross | `dist_sma50`, `sma_cross_ratio`, `dist_sma10` | `0.022–0.045` | **`0.0005×–0.002×`** (`500–2,000×` smaller) |
| Pullback magnitude | `mean_pullback_20` | **`0.019`** | **`0.00037×`** (**`2,700×` smaller**) |

With `VecNormalize(norm_obs=False)` and standard orthogonal weight initialization, the first hidden layer pre-activation $h = W x + b$ is overwhelmingly dominated by the 10 `norm_log_ret` columns and `bb_pct_b`. Both `sma_cross_ratio` (the primary `boom_and_bust` trend signal) and `mean_pullback_20` (the primary `steady_grind` volatility proxy) contribute negligible initial activation variance and gradient signal.

**Controlled 400k-step A/B test (same seed, same 8-env setup, `ent_coef=0.01`):**

| Configuration | `range_bound` | `high_beta_pullbacks` | `boom_and_bust` | `steady_grind` | **Overall Mean Rew** | **Overall `> B&H`** |
|---|---:|---:|---:|---:|---:|---:|
| `norm_obs=False` (current) | `+0.187` (`100%`) | `+0.097` (`77.5%`) | `-0.050` (`38.8%`) | `-0.123` (`1.2%`) | `+0.0280` | `54.4%` |
| **`norm_obs=True`** | **`+0.216` (`100%`)** | **`+0.120` (`81.2%`)** | **`-0.039` (`41.2%`)** | **`-0.069` (`8.8%`)** | **`+0.0570` (+104%)** | **`57.8%`** |

Simply normalizing observations doubled overall excess log-return and cut the `steady_grind` overtrading loss nearly in half—even before adding better regime features.

### 3.2 Problem B: Scale-Invariant Indicators Erase the Cleanest Regime Separator

Comparing the true stochastic parameters across the four scenarios:

| Scenario | GBM `volatility` ($\sigma$) | `ou_sigma` | `ou_theta` | Approx. Daily $\text{std}(r_1)$ | Return Lag-1 Autocorr ($\rho_1$) | Optimal Regime Behavior |
|---|---:|---:|---:|---:|---:|---|
| `range_bound` | `0.0040` | `0.015` | `0.20` | `~0.016` | Strongly negative | Aggressive BB/RSI swing |
| `high_beta_pullbacks` | `0.0080` | `0.018` | `0.18` | `~0.020` | Moderately negative | Dip-buying swing |
| `boom_and_bust` | `0.0100` | `0.010` | `0.15` | `~0.014` | Weakly negative / near 0 | Trend-follow (`sma_cross`, `drift_to_noise_20`) |
| `steady_grind` | `0.0065` | `0.004` | `0.15` | **`~0.0077`** | Near 0 | Pure Buy & Hold |

- `norm_log_ret`, `bb_pct_b`, and `rsi_centered` all **divide out scale**. A tiny `0.4%` dip in `steady_grind` (unprofitable after `1%` round-trip fees) produces the **exact same `bb_pct_b = -0.5` and `norm_log_ret = -2.0`** as a `2.5%` dip in `range_bound`.
- Meanwhile, `log_vr_5` over a 60-day window has only `60 / 5 = 12` non-overlapping 5-day blocks, giving huge estimation noise (`std ≈ 0.29`) and overlapping distributions (`range_bound: -0.41 ± 0.27` vs. `boom_and_bust: -0.20 ± 0.29`).

### 3.3 Proposed Causal Features

All features below are strictly causal (depend only on prices $P_0 \dots P_t$) and require **zero extra warmup** beyond `zscore_window = 60`:

1. **Realized Volatility (`roll_std_20`, `roll_std_60`, and expanding `exp_std`):**
   $$\sigma_W(t) = \sqrt{\frac{1}{W-1}\sum_{i=0}^{W-1} (r_{t-i} - \bar{r}_W)^2}$$
   - Directly exposes whether price swings can clear the `2f = 1.0%` fee hurdle.
   - Linearly separates `steady_grind` (`~0.0077`) from `boom_and_bust` (`~0.014`), `range_bound` (`~0.016`), and `high_beta_pullbacks` (`~0.020`).
   - Expanding `exp_std` (computed over $r_1 \dots r_t$) converges rapidly as the episode progresses, eliminating short-window sampling noise.

2. **Lag-1 Return Autocorrelation (`autocorr_1_60` and expanding `exp_autocorr_1`):**
   $$\rho_1(t) = \operatorname{Corr}(r_{\tau}, r_{\tau-1})$$
   - For an OU process $x_t = (1 - \theta) x_{t-1} + \sigma_{\text{ou}} \varepsilon_t$, first differences $\Delta x_t$ have analytical negative lag-1 autocorrelation $-\theta / 2$, whereas pure GBM increments have $\rho_1 = 0$.
   - Uses all `W - 1` consecutive pairs instead of 5-step blocks, yielding much lower estimator variance than `log_vr_5` when separating `range_bound` / `high_beta_pullbacks` from `boom_and_bust`.

3. **Expanding Log Variance Ratio (`exp_log_vr_5`):**
   - Same clipped $\ln(\operatorname{Var}(r_5) / (5 \operatorname{Var}(r_1)))$ formula, but computed causally from `t = 0` up to current step `t`.
   - As `t` grows from `60` to `354`, variance ratio noise drops by `~2.4×`, sharpening the boundary between OU mean-reverting regimes and `boom_and_bust`.

**Empirical Regime-Identifiability Benchmark (`[128, 64]` Tanh MLP classifier, standardized inputs, held-out trajectories):**

| Feature Set | Overall Acc | `range_bound` | `high_beta_pullbacks` | `boom_and_bust` | `steady_grind` |
|---|---:|---:|---:|---:|---:|
| Current 20 features | `87.5%` | `82.3%` | `85.2%` | `83.2%` | `99.4%` |
| **+ Vol + Autocorr + Expanding VR (26 features)** | **`93.8%`** | **`86.5%`** | **`98.9%`** | **`89.6%`** | **`100.0%`** |

### 3.4 How to Normalize Observations Cleanly (Two Options)

| Approach | How It Works | Pros | Cons / Caveats |
|---|---|---|---|
| **Option 1: `VecNormalize(norm_obs=True, norm_reward=True)`** | SB3 tracks running mean/variance of every feature automatically and standardizes all 27 dims to $\mu \approx 0, \sigma \approx 1$. | Exact unit-variance inputs for every feature (including `position` and new vol/autocorr stats); zero manual scaling constants to tune. | Must save `vec_env.save("vec_normalize.pkl")` at end of `learn.py` and wrap eval envs with `VecNormalize.load(...)` (`training=False`, `norm_reward=False`). |
| **Option 2: Fixed rescaling in `signals.py`** | Multiply low-scale features by fixed constants (e.g., `roll_std * 100`, `mean_pullback_20 * 25`, `sma_cross_ratio * 20`, `dist_sma* * 20`) so all features naturally sit near $\mathcal{O}(1)$. | Evaluation stays completely stateless (no `vec_normalize.pkl` file needed); works identically in single-env notebooks. | Approximate scaling; must re-check constants if asset volatility regime changes dramatically (e.g., 1-min vs. daily bars). |

For training + evaluation pipelines in this repo, **Option 1 (`VecNormalize(norm_obs=True)` + saving `vec_normalize.pkl`)** is the most robust and standard SB3 practice; **Option 2** is viable if avoiding an extra artifact file is a priority.

---

## 4. Point 3: Breaking the Universal "BB Swing" Local-Optimum Trap

### 4.1 Why On-Policy PPO Gets Trapped in Universal Mean-Reversion

Even with normalized observations and strong regime features, standard on-policy PPO suffers from a structural **gradient & exploration trap** across these four scenarios:

1. **Polar-Opposite Optimal Policies:**
   - On `range_bound` and `high_beta_pullbacks`, optimal actions are **contrarian**: Buy when `bb_pct_b` / `norm_log_ret` drops, Sell when it spikes (`BB Swing` gets `+0.269` and `+0.074`; `SMA Cross` gets `-0.324` and `-0.318`).
   - On `boom_and_bust`, optimal actions are **momentum/trend-following**: Buy when trend is up (`sma_cross_ratio > 0`), Sell when trend turns down (`SMA Cross` gets `+0.143` / `83.3%`; `BB Swing` gets `-0.140` / `17.7%`).
   - On `steady_grind`, optimal action is **do not trade**: Buy once and Hold forever.

2. **Horizon & Advantage Asymmetry in Early Training:**
   - In `range_bound` and `high_beta_pullbacks`, buying a low `bb_pct_b` dip produces immediate positive excess log-return within **2–4 steps**. Even with an inaccurate early critic (`explained_variance < 0.10` in iterations 1–20), 1-to-5-step TD errors immediately reinforce "buy dips / sell rips".
   - In `boom_and_bust`, avoiding a 90-day bear leg or riding an 85-day bull leg requires accurate long-horizon value estimates ($V(s)$ over 50–100 steps), which the critic has not learned yet in iterations 1–30.
   - In `steady_grind`, staying invested only saves `-0.005` per avoided bad trade—a tiny gradient compared to `range_bound`'s `+0.27` swing gains.

3. **Premature Entropy Collapse Locks In the Local Optimum:**
   - In `logs/progress.csv`, `train/entropy_loss` collapsed from `-0.60` (iter 4) $\to$ `-0.145` (iter 19) $\to$ `-0.067` (iter 50), meaning the policy became `~98%` deterministic on universal BB Swing before `explained_variance` even reached `0.40`.
   - Once deterministic on BB Swing, the agent almost never samples "Hold through high `bb_pct_b`" in `steady_grind` or "Sell on low `bb_pct_b` during negative `sma_cross_ratio`" in `boom_and_bust`. With zero exploration of the alternative actions in those regimes, PPO receives no gradient to escape the local optimum.

### 4.2 Path A: Causal Composite Warm-Start (Behavior Cloning) + PPO Fine-Tuning *(Recommended for Fastest, Highest Ceiling)*

Instead of relying on random exploration to simultaneously discover three mutually contradictory strategies from scratch, initialize the actor inside the multi-regime basin via supervised **behavior cloning (BC)** on a **strictly causal** expert, then refine with PPO.

#### Crucial Rule: Never Clone a Future-Peeking Oracle
- Do **not** train on optimal hindsight/oracle actions (which know future prices). That teaches the network to memorize spurious noise.
- Instead, generate demonstration trajectories `(obs_t, action_mask_t, expert_action_t)` using **causal policies** that depend only on observable state:
  - `range_bound` & `high_beta_pullbacks`: causal BB/RSI swing rule (`buy if bb_pct_b < -0.25`, `sell if bb_pct_b > 0.25`)
  - `boom_and_bust`: causal trend rule (`buy if sma_cross_ratio > 0`, `sell if sma_cross_ratio < 0`)
  - `steady_grind`: causal Buy-and-Hold (`buy if position == 0`, else `hold`)
- During offline data generation, the simulator knows which scenario generated the episode, so the student network must learn to infer the regime **strictly from the causal observations** (realized volatility, autocorrelation, `log_vr_5`, `mean_pullback_20`, `drift_to_noise_20`). As shown in Section 3.3, the `[128, 64]` MLP can classify the regime with `93.8%` accuracy from causal features alone.

#### Critical Implementation Detail: Critic Warm-Up Before Unfreezing the Actor
If you load BC-pretrained actor weights directly into `MaskablePPO.learn()`, the critic `vf` still has **random weights**. On iteration 1, huge noisy critic errors produce garbage advantages $\hat{A}_t$ that immediately overwrite and destroy the pretrained actor weights ("BC catastrophic forgetting").

To prevent this cleanly:
1. **Stage 1 — Actor Behavior Cloning (10–20 epochs, ~10–20s on CPU):**
   - Collect `~100` episodes per scenario (`~117k` transitions) through the normalized environment (initializing `VecNormalize` observation stats at the same time!).
   - Minimize masked cross-entropy loss between `model.policy.get_distribution(obs, action_masks=masks).distribution.logits` and `expert_action` using Adam (`lr=1e-3`).
2. **Stage 2 — Value-Function Warm-Up (5–10 rollouts):**
   - Freeze actor parameters (`pi` and `action_net`), keep `vf` and `value_net` trainable, and run `model.learn(...)` for `~100k` steps (or regress `V(s)` onto Monte Carlo returns from the BC policy) until `explained_variance > 0.7`.
3. **Stage 3 — End-to-End PPO Fine-Tuning:**
   - Unfreeze the actor with a conservative learning rate (`1e-4` $\to$ `1e-5`) and low entropy (`ent_coef=0.005`), letting PPO optimize exact entry/exit thresholds and smooth regime-blending boundaries beyond the hand-coded heuristic (starting from `~+0.10` excess return and `~80%+ >= B&H` instead of `-0.78` / `0%`).

### 4.3 Path B: Pure RL (No Behavior Cloning)

If you want the policy discovered purely via reinforcement learning with zero hand-coded expert rules, you must give PPO both **representation capacity** and **sustained exploration** until the critic converges across all four regimes:

1. **Add realized vol + autocorrelation features (Section 3.3) and `norm_obs=True` (Section 3.4)** so all four regimes are cleanly separated in layer 1 from step 0.
2. **Increase network capacity:** Expand `net_arch` from `{"pi": [128, 64], "vf": [128, 64]}` to **`{"pi": [256, 128], "vf": [256, 128]}`** so the actor can represent conditionally inverted decision boundaries (`bb_pct_b` flipped by volatility/autocorrelation) without destructive weight interference, and the critic can model distinct regime value functions accurately.
3. **Prevent premature entropy collapse:**
   - Keep `ent_coef` higher initially (`0.02–0.025`) or anneal it slowly (`0.025` $\to$ `0.003` via a custom callback) instead of fixing `0.01`, so the actor stays stochastic in `boom_and_bust` and `steady_grind` long enough for `explained_variance` to exceed `0.6+`.
4. **Add a Periodic Per-Scenario Evaluation Callback (Section 6.6 of [`strategies_and_learning.md`](./strategies_and_learning.md)):**
   - Evaluate every `~200k` steps on fixed seeds across all 4 scenarios, logging per-scenario mean excess log-return and `>= B&H (%)`, and checkpointing the model with the highest **worst-case or mean** cross-scenario score.

---

## 5. Summary & Recommended Implementation Order

| Step | Change | Target Files | Primary Bottleneck Solved |
| :---: | :--- | :--- | :--- |
| **1** | Tolerance-based `>=` in `success_vs_buy_and_hold` | [`environment.py`](../src/trader/environment.py), [`test_environment.py`](../tests/test_environment.py) | Removes fake `~80%` failure rate on optimal `steady_grind` Buy-and-Hold. |
| **2** | Add causal realized vol (`roll_std_20`, `roll_std_60`, `exp_std`), lag-1 autocorr (`autocorr_1_60`, `exp_autocorr_1`), and `exp_log_vr_5` | [`signals.py`](../src/trader/signals.py), [`test_signals.py`](../tests/test_signals.py) | Lifts causal regime separability from `87.5%` $\to$ `93.8%` (`steady_grind` `100%`, `boom_and_bust` `89.6%`). |
| **3** | Enable `VecNormalize(norm_obs=True)` + save/load `vec_normalize.pkl` in eval (or rescale in `signals.py`) | [`learn.py`](../src/trader/learn.py), [`evaluation.py`](../src/trader/evaluation.py), [`scenario_evaluation.ipynb`](../notebook/scenario_evaluation.ipynb) | Fixes `2,700×` feature variance disparity (already proved `+104%` reward gain in A/B test). |
| **4** | Break BB-Swing local optimum via **Path A** (causal composite BC + critic warm-up + PPO fine-tune) **or Path B** (`[256, 128]` + entropy annealing + per-scenario checkpointing) | [`learn.py`](../src/trader/learn.py) (and optional `pretrain.py`) | Escapes universal BB-Swing collapse so `boom_and_bust` reaches `+0.12` (`~80%`) and `steady_grind` reaches `~0.00` (`~95%+ >= B&H`). |

---

## 6. Empirical Results Achieved (Pure RL, Path B)

Implementing Steps 1–4 via **Pure RL (Path B)**—without any behavior cloning or scenario-ID inputs—resolved all four bottlenecks and surpassed the scenario-known causal heuristic on out-of-sample evaluation (`500` episodes per scenario, `seed=42`, `2,000` total runs, `fee = 0.5%`):

| Scenario | Model >= B&H (%) | Model > B&H (%) | B&H > Start (%) | Model >= Start (%) | Model >= Start & B&H (%) | Mean Excess Log-Ret | Mean Final Value | Mean B&H Value | Avg Trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`range_bound`** | **`98.4%`** | `98.4%` | `53.0%` | **`99.4%`** | **`98.2%`** | **`+0.2585`** | **`$1,309.22`** | `$1,007.83` | `21.73` |
| **`high_beta_pullbacks`** | **`87.4%`** | `87.4%` | `96.4%` | **`99.6%`** | **`87.2%`** | **`+0.1568`** | **`$1,552.41`** | `$1,326.09` | `22.86` |
| **`boom_and_bust`** | **`75.8%`** | `75.6%` | `45.0%` | **`76.6%`** | **`61.6%`** | **`+0.1042`** | **`$1,105.15`** | `$1,002.05` | `5.88` |
| **`steady_grind`** | **`85.0%`** | `9.6%` | `91.8%` | **`91.6%`** | **`78.4%`** | **`-0.0009`** | **`$1,157.70`** | `$1,158.84` | **`1.00`** |
| **4-Scenario Mean** | **`86.7%`** | `67.8%` | `71.6%` | **`91.8%`** | **`81.4%`** | **`+0.1297`** | **`$1,281.12`** | `$1,123.70` | — |

### Progression Across Iterations (500-Epoch OOS `seed=42`)

| Iteration | `range_bound` (Excess / >=B&H) | `high_beta_pullbacks` | `boom_and_bust` | `steady_grind` | **4-Scenario Mean Excess** | **Mean >=B&H** |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (`master`, `norm_obs=False`) | `+0.188` (`98.5%`) | `+0.097` (`75.5%`) | `-0.063` (`31.0%`) | `-0.099` (`5.0%`) | `+0.031` | `52.5%` |
| Pure RL + vol/autocorr + `norm_obs=True` (1.76M steps) | `+0.242` (`98.4%`) | `+0.131` (`79.6%`) | `+0.095` (`72.2%`) | `-0.0006` (`85.2%`) | `+0.117` | `83.9%` |
| Extended 12k eps (3.53M steps) | `+0.254` (`98.6%`) | `+0.152` (`85.0%`) | `+0.091` (`74.6%`) | `-0.0007` (`89.8%`) | `+0.124` | `87.0%` |
| **Polished 16k-ep schedule (4.52M checkpoint)** | **`+0.259` (`98.4%`)** | **`+0.157` (`87.4%`)** | **`+0.104` (`75.8%`)** | **`-0.0009` (`85.0%`)** | **`+0.130`** | **`86.7%`** |

> [!NOTE]
> Always read `Model >= Buy & Hold (%)` alongside **`Mean Excess Log-Ret`** and **`Avg Trades`**. Because `>=` treats exact ties as success, a degenerate always-Buy-and-Hold policy would score `100%` on `Model >= B&H (%)` while scoring `0.000` on `Mean Excess Log-Ret`. Here, the agent clearly executes three distinct regime-adapted policies (`~22` swing trades on `range_bound` / `high_beta_pullbacks`, `~5.9` trend trades on `boom_and_bust`, and `1.00` Buy-and-Hold trade on `steady_grind`), outperforming Buy-and-Hold by **`+$157.42`** on average across all four scenarios.
