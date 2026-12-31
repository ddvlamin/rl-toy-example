# Benchmark Strategies (Causal SMA Cross & Single-Trade Oracle) and RL Learning Improvements

This document details two reference strategies used to diagnose the trained `MaskablePPO` agent—the **Causal SMA Cross** trend-timing rule and the **Single-Trade Oracle** theoretical upper bound—presents their empirical performance across all four [`GBM_SCENARIOS`](../src/trader/random_walk.py#L12-L45), explains why the current training setup in [`src/trader/learn.py`](../src/trader/learn.py) fails to learn trend exits in `boom_and_bust` and Buy-and-Hold in `steady_grind`, and outlines concrete changes to enable the RL agent to learn swing trading, trend-following, and passive holding within a single policy.

For the 500-run per-scenario evaluation of the current model, see [`notebook/scenario_evaluation.ipynb`](../notebook/scenario_evaluation.ipynb). For the theoretical screening framework behind the four scenarios, see [`docs/swing_vs_buy_and_hold.md`](swing_vs_buy_and_hold.md).

---

## 1. Cross-Scenario Benchmark Comparison

All strategies below were evaluated on the exact same `n_epoch = 500` simulated price trajectories per scenario (`SEED = 42`, `initial_balance = 1000.0`, `transaction_fee_percent = 0.005`, `log_ret_window = 10`, `zscore_window = 60`):

| Scenario | Strategy | Beat B&H (%) | > Start (%) | Beat Both (%) | Mean Final Value | Activity |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`range_bound`** | Buy & Hold | — | 55.8 | — | 1,012.52 | 1 buy |
| | Trained Model | **96.8** | **84.4**\* | **83.4** | 1,126.41 | 4.6 buys, 3.7 sells, 90.2% invested |
| | Causal SMA Cross | 0.4 | 0.0 | 0.0 | 734.64 | 15.4 orders (heavy whipsaw) |
| | Single-Trade Oracle | 100.0 | 100.0 | 100.0 | 1,169.60 | $\le 1$ round-trip |
| **`high_beta_pullbacks`** | Buy & Hold | — | 96.6 | — | 1,321.60 | 1 buy |
| | Trained Model | **91.2** | **99.2**\* | **90.8** | **1,526.43** | 9.0 buys, 8.2 sells, 74.3% invested |
| | Causal SMA Cross | 0.6 | 36.2 | 0.6 | 970.39 | 11.2 orders (whipsaw) |
| | Single-Trade Oracle | 99.0 | 100.0 | 99.0 | 1,487.50 | $\le 1$ round-trip |
| **`boom_and_bust`** | Buy & Hold | — | 43.8 | — | 990.69 | 1 buy |
| | Trained Model | 45.4 | 38.8\* | 17.6 | 964.49 | 3.0 buys, 2.1 sells, **99.4% invested in bear** |
| | **Causal SMA Cross** | **78.4** | **72.8** | **61.4** | **1,116.68** | 6.7 orders |
| | Single-Trade Oracle | 99.8 | 100.0 | 99.8 | 1,317.72 | $\le 1$ round-trip |
| **`steady_grind`** | **Buy & Hold** | — | **88.4** | — | **1,154.54** | 1 buy |
| | Trained Model | 20.4 | 85.0\* | 17.0 | 1,101.00 | 3.7 buys, 2.7 sells, 86.9% invested |
| | Causal SMA Cross | 16.0 | 70.4 | 13.8 | 1,077.70 | 7.9 orders |
| | Single-Trade Oracle | 99.0 | 100.0 | 99.0 | 1,245.02 | $\le 1$ round-trip |

*\*For the trained model, `>= 1000.0` and `> 1000.0` are identical across all 2,000 runs (`0` runs ended at exactly `1000.0`).*

Two immediate takeaways stand out:
1. **`boom_and_bust` is highly winnable by a simple causal policy**: Causal SMA Cross beats both starting value and Buy-and-Hold in **61.4%** of runs (vs. **17.6%** for the trained model) using a single feature already present in the observation vector.
2. **No single fixed rule wins every scenario**: Swing trading dominates `range_bound` and `high_beta_pullbacks` (even outperforming the Single-Trade Oracle in `high_beta_pullbacks` by compounding multiple dips), SMA Cross dominates `boom_and_bust`, and passive Buy-and-Hold dominates `steady_grind`.

---

## 2. Strategy 1: Causal SMA Cross (Trend-Timing)

### 2.1 Definition & Exact Decision Rule

The Causal SMA Cross strategy is a strictly **causal** (no lookahead) trend-following rule built directly on `sma_cross_ratio` (observation index `14`), computed in [`src/trader/signals.py`](../src/trader/signals.py#L236-L240):

$$\text{sma\_cross\_ratio}_t = \frac{\text{SMA}_{10, t} - \text{SMA}_{50, t}}{\text{SMA}_{50, t} + \epsilon}$$

where $\text{SMA}_{N, t} = \frac{1}{N} \sum_{i=0}^{N-1} P_{t-i}$ uses only current and past prices.

At each post-warmup step $t \in [\text{start\_step}, T - 1]$:

$$a_t = \begin{cases}
\text{Buy}  & \text{if } B_t > 0 \text{ and } \text{sma\_cross\_ratio}_t > 0 \quad (\text{golden cross / uptrend}) \\
\text{Sell} & \text{if } H_t > 0 \text{ and } \text{sma\_cross\_ratio}_t < 0 \quad (\text{death cross / downtrend}) \\
\text{Hold} & \text{otherwise}
\end{cases}$$

### 2.2 Why It Wins in `boom_and_bust`

In `boom_and_bust`, the post-warmup episode (steps `60` to `354`) passes through four drift regimes:
- Steps `60–99`: bull expansion ($\mu = +0.0025/\text{day}$)
- Steps `100–179`: mild rollover ($\mu = -0.0005/\text{day}$)
- Steps `180–269`: sustained bear drawdown ($\mu = -0.0030/\text{day}$, roughly $-24\%$ expected)
- Steps `270–354`: bull recovery ($\mu = +0.0025/\text{day}$, roughly $+23\%$ expected)

When the bear leg begins, `SMA_10` drops below `SMA_50` within ~10–20 days, triggering a `Sell` to cash—**even if the current trade is at a loss**. Sitting in cash sidesteps most of the $-24\%$ drawdown, and when the recovery regime starts, `SMA_10` crosses back above `SMA_50`, re-entering with substantially more shares than Buy-and-Hold.

### 2.3 Failure Mode: Whipsaw in Mean-Reverting Chop

Because `SMA_10` and `SMA_50` are lagging filters:
- In `range_bound` and `high_beta_pullbacks` (high `ou_sigma`, fast mean reversion), `SMA_10` crosses above `SMA_50` near local **peaks** and below `SMA_50` near local **troughs**. The rule buys high, sells low, and pays $0.5\%$ per side across 11–15 orders (`mean = 734.64` in `range_bound`).
- In `steady_grind`, brief shallow pullbacks occasionally flip `sma_cross_ratio < 0`, causing unnecessary stop-outs and late re-entries.

### 2.4 Learnability by the RL Agent

**Fully learnable.** Every variable required (`sma_cross_ratio` and `position`) is already in [`CryptoTraderEnv`](../src/trader/environment.py#L142)'s 22-dimensional observation space, and the causal regime features (`log_vr_5`, `drift_to_noise`, `mean_pullback_20`) allow a nonlinear policy to activate trend exits only when market structure is persistent/bearish rather than mean-reverting.

---

## 3. Strategy 2: Single-Trade Oracle (Clairvoyant Upper Bound)

### 3.1 Mathematical Definition

The Single-Trade Oracle is a **non-causal** benchmark that observes the entire post-warmup price series $P_{t_0}, P_{t_0+1}, \dots, P_T$ ($t_0 = \text{start\_step} = 60$, $T = 354$) in advance and selects the highest final mark-to-market portfolio value achievable with **at most one entry** (paying fee $f$ per executed side):

$$V_{\text{oracle-1}} = \max\!\Big(\underbrace{V_0}_{\text{1. stay in cash}},\; \underbrace{V_0 (1 - f)^2 \max_{t_0 \le t_1 \le t_2 \le T} \frac{P_{t_2}}{P_{t_1}}}_{\text{2. best single round-trip}},\; \underbrace{V_0 (1 - f) \max_{t_0 \le t_1 \le T} \frac{P_T}{P_{t_1}}}_{\text{3. best single buy \& hold to } T}\Big)$$

Branch (3) matters because [`CryptoTraderEnv._get_assets_value()`](../src/trader/environment.py#L546-L549) marks open holdings to market at $P_T$ without charging a terminal exit fee—matching the Buy-and-Hold benchmark.

In vectorized NumPy ($O(T)$ time):

```python
sub = prices[start_step:]
min_so_far = np.minimum.accumulate(sub)
best_round_trip = initial_balance * (1.0 - fee) ** 2 * np.max(sub / min_so_far)
best_hold_to_end = initial_balance * (1.0 - fee) * (sub[-1] / np.min(sub))
oracle_1_value = max(initial_balance, best_round_trip, best_hold_to_end)
```

*(For reference, allowing **unlimited** trades yields the Multi-Trade Oracle via 2-state dynamic programming over cash and shares: on `boom_and_bust` at $f = 0.005$, it averages `3,154.06` vs. `1,317.72` for the Single-Trade Oracle.)*

### 3.2 Can an RL Agent Learn the Oracle?

**No—not directly, and it must never be given future prices as inputs.** Because the oracle picks exact global troughs $t_1$ and peaks $t_2$ with hindsight, replicating it causally is impossible under stochastic GBM/OU shocks (any real-time policy faces future uncertainty).

However, the Single-Trade Oracle is still directly useful for **diagnosing and guiding training**:
1. **Feasibility check**: Confirms whether profitable trajectories exist in a scenario (`100% > 1000` in `boom_and_bust`, ruling out "unwinnable signals").
2. **Multi-trade compounding benchmark**: In `high_beta_pullbacks`, the trained model (`1,526.43`) already *exceeds* the Single-Trade Oracle (`1,487.50`) because repeated dip buying compounds shares beyond any single wave.
3. **Regret measurement**: Comparing $\ln(V_{\text{oracle-1}} / V_{\text{agent}})$ across scenarios pinpoints where the policy leaves the largest causal opportunity on the table (`boom_and_bust` and `steady_grind`).

---

## 4. Why the Current Training Setup Fails to Learn Trend Exits

Diagnostic inspection of the trained policy on `boom_and_bust` exposes a severe **disposition effect** ("refuse to realize losses"):
- **Time invested during the bear leg (steps `180–269`)**: **99.4%**
- **Sells executed at a loss (`unrealized_pnl < 0`)**: only **2.4%** (out of 125 sells across 50 episodes; worst realized `unrealized_pnl` at exit was `-1.10%`, median sell was `+6.17%`).

Four interacting design choices in [`src/trader/learn.py`](../src/trader/learn.py) and [`src/trader/environment.py`](../src/trader/environment.py) cause this trap:

```mermaid
flowchart TD
    A["Bear regime starts: unrealized_pnl drops to -2%"] --> B{"Agent choice"}
    B -->|"Sell now (SMA death cross)"| C["Immediate reward: -0.03 - 0.02 penalty = -0.05"]
    B -->|"Hold underwater"| D["Immediate reward: -0.0001 holding_penalty"]
    D --> E["Loss deferred 90-170 steps to episode end"]
    E --> F["Discounted by gamma=0.98: 0.98^90 = 0.16"]
    C --> G["PPO learns: NEVER sell at a loss"]
    F --> G
    G --> H["Wins in range_bound & high_beta_pullbacks (mean reversion)"]
    G --> I["Rides full -24% drawdown in boom_and_bust (99.4% invested)"]
```

1. **Asymmetric Exit Shaping (`target_profit = 0.05`, `below_target_penalty = 0.02`)**
   In [`_compute_exit_reward`](../src/trader/environment.py#L462-L470), selling any position with net return below `+5%` triggers an immediate extra `-0.02` penalty. Cutting a `-2%` loser early costs `-0.05` *right now*, whereas holding costs `-0.0001/step` and pushes settlement to the end of the episode.
2. **Re-Entry Penalty (`buy_above_last_sell_penalty = 0.01`)**
   In [`_execute_trade`](../src/trader/environment.py#L481-L497), buying at $P_t > P_{\text{last\_sell}}$ incurs `-0.01`. Trend-following routinely exits on a stop-loss or whipsaw and re-enters slightly higher once momentum turns positive; this penalty directly punishes trend re-entry.
3. **Sparse Realized Rewards + Short Discount Horizon (`gamma = 0.98`, `gae_lambda = 0.90`)**
   [`reward_hybrid_terminal_excess`](../src/trader/environment.py#L82-L98) emits almost zero signal while holding (`-0.0001`) and dumps PnL only on exit/termination. With $\gamma = 0.98$ and $\lambda = 0.90$, the GAE trace decays as $(\gamma\lambda)^k = 0.882^k$ (half-life $\approx 5.5$ steps), and terminal excess at step `294` is discounted by $0.98^{170} \approx 0.032$ from the bear onset—making a 90-day bear avoidance or a 294-day `steady_grind` hold nearly invisible to the advantage estimator.
4. **High Constant Entropy (`ent_coef = 0.03`) + Single-Env Rollouts**
   With a single `DummyVecEnv` and `n_steps = 2048` (~7 episodes per update), each PPO update sees only 1–2 episodes per scenario, creating high gradient variance across conflicting regimes. Meanwhile, constant `ent_coef = 0.03` forces unnecessary exploratory trades in `steady_grind`, leaking `0.5%` fees per side.

---

## 5. Why the Current Training Setup Fails to Learn Buy-and-Hold in `steady_grind`

In `steady_grind`, the trained policy beats Buy-and-Hold in only **20.4%** of runs (`mean = 1,101.00` vs. Buy-and-Hold's `1,154.54`). The root cause is **not** that the agent cannot recognize `steady_grind`—`mean_pullback_20` cleanly separates `steady_grind` (`0.017 ± 0.011`) from the other three scenarios (`0.036–0.042`). Rather, under the current reward and discount factor, **Pure Buy-and-Hold is mathematically suboptimal in the training MDP**.

### 5.1 The Discounted Return Trap ($G_0$ vs. Final Wealth)

PPO optimizes the discounted return $G_0 = \sum_{t=0}^{T-1} \gamma^t r_t$ with `gamma = 0.98`, `holding_penalty = 0.0001`, and [`reward_hybrid_terminal_excess`](../src/trader/environment.py#L82-L98) ([`src/trader/learn.py`](../src/trader/learn.py#L46-L78)):

- **Pure Buy-and-Hold** pays `-0.0001` on all `294` steps while holding crypto:
  $$\sum_{t=0}^{293} 0.98^t (-0.0001) \approx -0.0050$$
  Its entire ~`+15%` gain is deferred to the terminal step `293`, where discounting crushes it by $0.98^{293} = 0.00267$ (`+0.15 × 0.00267 ≈ +0.0004`). As a result, **Pure Buy-and-Hold produces a strictly negative discounted return** ($G_0 \approx -0.0046 < 0$)—worse than holding cash forever (`0.0`).
- **Early profit-taking** (selling as soon as `unrealized_pnl` clears `target_profit = 0.05` plus fees around step `60`) captures an immediate `+0.05` exit reward discounted by $0.98^{60} \approx 0.30$ ($\approx +0.015$). Meanwhile, the terminal excess-return penalty at step `293` for finishing below Buy-and-Hold is multiplied by $0.98^{293} = 0.00267$, making it practically invisible to PPO.

Evaluated on 100 `steady_grind` episodes in the exact training environment (`transaction_fee_percent = 0.005`, `gamma = 0.98`):

| Policy (`steady_grind`, 100 eps) | Mean Final Value | Mean Undiscounted $R$ | Mean Discounted $G_0$ ($\gamma = 0.98$) |
| :--- | ---: | ---: | ---: |
| **Pure Buy & Hold** | **1,154.61** | **+0.1152** | **`-0.00460`** |
| **Trained Model** | 1,111.44 | -0.0270 | **`+0.01194`** |

In **90.0%** of `steady_grind` episodes, the trained model achieves a **higher** discounted RL return $G_0$ than Pure Buy-and-Hold—even though its actual terminal portfolio finishes `€43` lower. PPO is not failing to optimize; it is exploiting the discounted reward mismatch.

### 5.2 Observed Behavior & Feature Separability

Across 100 `steady_grind` evaluation episodes (`0.5%` fee):
- **Pure Buy-and-Hold runs (`0` sells)**: only **7 / 100** episodes.
- **Average sells**: **2.81 per episode**, executed at a median `unrealized_pnl` of **`+5.73%`** (mean `+5.51%`, `p10 = +2.91%`, `p90 = +7.95%`)—matching the `target_profit = 0.05` + fee threshold.
- **Time out of market after each sell**: mean **10.5 steps** (median `8.0` steps), during which price rises **`+0.23%`** on average.
- **Re-buys above the previous sell price**: **109 / 269 (40.5%)**, paying `0.5%` fees per side while missing steady upward drift.

Post-warmup regime feature statistics (`mean (std)` across 100 episodes per scenario) confirm that the signal needed to identify `steady_grind` is already present:

| Scenario | `log_vr_5` | `drift_to_noise` | `mean_pullback_20` | `rsi_centered` | `bb_pct_b` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `range_bound` | `-0.394 (0.286)` | `+0.003 (0.050)` | `0.036 (0.011)` | `+0.001 (0.069)` | `+0.004 (0.286)` |
| `high_beta_pullbacks` | `-0.329 (0.287)` | `+0.048 (0.065)` | `0.040 (0.016)` | `+0.029 (0.078)` | `+0.069 (0.290)` |
| `boom_and_bust` | `-0.182 (0.300)` | `-0.006 (0.166)` | `0.042 (0.026)` | `-0.003 (0.130)` | `-0.003 (0.328)` |
| **`steady_grind`** | **`-0.157 (0.299)`** | **`+0.074 (0.133)`** | **`0.017 (0.011)`** | **`+0.041 (0.115)`** | **`+0.069 (0.316)`** |

### 5.3 How Dense Step Excess Log-Return Resolves It

Under the dense step excess log-return reward proposed in Section 6.1 ($r_t = \ln(V_t / V_{t-1}) - \ln(P_t / P_{t-1})$ with `holding_penalty = 0.0`):
- **Holding crypto** earns `0.0` at every step—no per-step holding tax and no deferred payout destroyed by discounting.
- **Selling early** in a steady bull grind immediately loses `-f` (`-0.005`) on exit, suffers a negative step reward $-\ln(P_t / P_{t-1}) < 0$ every day spent in cash while the market climbs, and pays another `-f` (`-0.005`) upon re-entry.

**Why selling immediately loses $\approx -f$ on exit:**
1. Before the sell at step $t-1$, the agent holds $H$ units of crypto and no cash, so $V_{t-1} = H \cdot P_{t-1}$.
2. Executing `Sell` at $P_{t-1}$ deducts fee $f$ (e.g., $f = 0.005$, or $0.5\%$), leaving cash $V_{t-1}(1 - f)$ and zero holdings. When the step advances to $t$, the portfolio is in cash only, so $V_t = V_{t-1}(1 - f)$.
3. Substituting into the portfolio log-return term gives:
   $$\ln\!\left(\frac{V_t}{V_{t-1}}\right) = \ln\!\left(\frac{V_{t-1}(1 - f)}{V_{t-1}}\right) = \ln(1 - f) \approx -f$$
   For example, selling $\$1{,}000$ of crypto with a $0.5\%$ fee pays $\$5$ and leaves $\$995$ in cash: $\ln(995 / 1000) = \ln(0.995) \approx -0.00501$.
4. The full reward on the sell step is therefore:
   $$r_t = \underbrace{\ln(1 - f)}_{\approx -0.005\text{ exit fee}} - \underbrace{\ln\!\left(\frac{P_t}{P_{t-1}}\right)}_{\text{missed move on that step}}$$

Thus, Pure Buy-and-Hold becomes strictly optimal under $G_0$ in `steady_grind` even with $\gamma < 1$, aligning the RL objective with actual terminal wealth.

---

## 6. Concrete Changes to Learn Swing Trading, Trend-Timing, and Buy-and-Hold

The changes below are ordered by expected impact.

### 6.1 Switch from Realized-Trade Shaping to Dense Mark-to-Market Step Rewards (Highest Impact)

Replace `reward_hybrid_terminal_excess` (with `target_profit`, `below_target_penalty`, `buy_above_last_sell_penalty`, and `holding_penalty`) with a **fee-exact, dense mark-to-market step reward** so every day spent in cash during a crash is rewarded *immediately* and every day spent in cash during a bull grind is penalized *immediately*.

Two clean options:

1. **Step Excess Log-Return (recommended default):**
   $$r_t = \ln\!\left(\frac{V_t}{V_{t-1}}\right) - \ln\!\left(\frac{P_t}{P_{t-1}}\right)$$
   - **While holding crypto** (no trade): $V_t / V_{t-1} = P_t / P_{t-1} \implies r_t = 0$. Market noise cancels out, drastically reducing critic variance.
   - **While in cash**: $V_t = V_{t-1} \implies r_t = -\ln(P_t / P_{t-1})$.
     - During a bear regime ($P_t < P_{t-1}$): sitting in cash earns **immediate positive reward** every step $\implies$ agent learns to cut losses on `sma_cross_ratio < 0` / negative `drift_to_noise`.
     - During a steady bull grind ($P_t > P_{t-1}$): sitting in cash earns **immediate negative reward** every step $\implies$ agent learns to stay invested in `steady_grind`.
   - **On a Buy or Sell**: the fee factor $(1 - f)$ enters $\ln(V_t / V_{t-1})$ directly ($\approx -f$), preventing overtrading unless the avoided drop or captured dip exceeds $2f$.
   - **Mathematical invariance ($\gamma \to 1$)**: Because $\sum_{t} \ln(P_t / P_{t-1}) = \ln(P_T / P_{t_0})$ is independent of the agent's actions, maximizing cumulative excess log-return is mathematically identical to maximizing final log wealth $\ln(V_T / V_0)$—simultaneously optimizing `Beat Buy & Hold`, `Model >= Starting Value`, and `Beat Start & B&H`.

   *(Note: [`reward_step_excess_return`](../src/trader/environment.py#L67-L79) and [`reward_baseline_delta`](../src/trader/environment.py#L101-L118) already implement arithmetic versions of this idea in [`src/trader/environment.py`](../src/trader/environment.py). Preferring log-returns avoids multiplicative compounding bias across regimes of different price scales.)*

2. **Remove All Conflicting Shaping Penalties:**
   Set `target_profit = 0.0`, `below_target_penalty = 0.0`, `buy_above_last_sell_penalty = 0.0`, and `holding_penalty = 0.0`. Fees alone provide the exact economic friction needed to prevent churn.

### 6.2 Extend the Effective Planning Horizon (`gamma`, `gae_lambda`)

In [`src/trader/learn.py`](../src/trader/learn.py#L66-L78):
- Increase `gamma` from `0.98` to **`0.995`** (or `0.999` with `episode_length = 294`, giving $0.995^{100} \approx 0.61$ vs. $0.98^{100} \approx 0.13$).
- Increase `gae_lambda` from `0.90` to **`0.95`**.
- Normalize step rewards for critic stability using `VecNormalize(env, norm_obs=False, norm_reward=True, gamma=0.995)` (keep `norm_obs=False` because features are already stationary and bounded; remember to freeze/skip `VecNormalize` stats at evaluation since observations are unnormalized).

### 6.3 Balance Multi-Scenario Gradients & Tune Exploration

- **Vectorize across parallel environments**: Replace the single `DummyVecEnv([lambda: monitored_env])` with `8` or `16` parallel environments (`SubprocVecEnv` or multi-env `DummyVecEnv`), assigning an equal number of workers to each scenario (`2` or `4` per scenario). Every PPO rollout then contains a balanced mix of all four regimes instead of noisy random sampling.
- **Lower / anneal entropy**: Reduce `ent_coef` from `0.03` to **`0.005–0.01`** (or linearly decay from `0.02` $\to$ `0.002`) so exploration stops injecting costly random round-trips once regime policies emerge.
- **Schedule learning rate**: Use a linear decay (e.g., `3e-4` $\to$ `3e-5`) and increase `n_epochs` to `10` with `batch_size = 256` once parallel envs provide larger rollouts (`n_envs * n_steps`).

### 6.4 Observation Hygiene & Faster Regime Detection

1. **Audit sunk-cost endogenous features (`unrealized_pnl`, `rel_to_last_sell`, `holding_steps_norm`)**:
   Under a fee-only mark-to-market MDP, the mathematically optimal next action depends only on market state and binary `position` $\in \{0, 1\}$, **not** on historical entry price or last sell price. Including `unrealized_pnl` and `rel_to_last_sell` makes it easier for the network to fall back into sunk-cost heuristics ("only sell if `unrealized_pnl > 0`"). Test ablating them (keeping only `position`) once exit shaping is removed.
2. **Add shorter-horizon regime reactivity or recurrence**:
   `drift_to_noise` and `log_vr_5` use a 60-day trailing window (`zscore_window = 60`), which takes ~25–30 days to flip sign when `boom_and_bust` enters a bear leg. Two ways to react faster without extra warmup:
   - Add a fast 20-day `drift_to_noise_20` (alongside the 60-day window) so the policy can contrast short-term trend reversal against the medium-term regime.
   - Or swap `MlpPolicy` for a recurrent policy (`RecurrentPPO` / LSTM, or frame-stacking the last 4–8 observations) so the agent maintains internal regime belief state across steps.

### 6.5 Optional: Causal Expert Warm-Start (Never Clone the Oracle)

If pure on-policy PPO converges slowly across four distinct regimes:
- **Do NOT behavior-clone the Single-Trade or Multi-Trade Oracle**: their actions depend on future prices that do not exist in the causal observation vector, causing the student policy to overfit noise.
- **DO optionally warm-start (or evaluate against) a causal composite expert**:
  - `range_bound` & `high_beta_pullbacks` $\to$ Bollinger/RSI swing rule
  - `boom_and_bust` $\to$ Causal SMA Cross (`sma_cross_ratio > 0` / `< 0`)
  - `steady_grind` $\to$ Buy-and-Hold
  Pretraining the actor weights for a few epochs via supervised learning (behavior cloning) on trajectories from this causal expert gives PPO a strong multi-regime initialization, after which PPO fine-tuning can discover smoother, higher-returning switching boundaries than any hand-coded rule.

### 6.6 Per-Scenario Validation & Checkpointing

Add a periodic evaluation callback (running e.g. `50–100` fixed-seed episodes per scenario using the same logic as [`notebook/scenario_evaluation.ipynb`](../notebook/scenario_evaluation.ipynb)) that logs per-scenario `Beat Buy & Hold (%)`, `Model >= Starting Value (%)`, and `Beat Start & B&H (%)`, saving the checkpoint with the best **worst-case or mean** cross-scenario score instead of blindly keeping the last training step.

---

## 7. Recommended Implementation Order

| Step | Target | Change | Expected Effect |
| :---: | :--- | :--- | :--- |
| 1 | [`environment.py`](../src/trader/environment.py), [`learn.py`](../src/trader/learn.py) | Add dense log excess return `reward_fn`; set `target_profit=0`, `below_target_penalty=0`, `buy_above_last_sell_penalty=0`, `holding_penalty=0`. | Eliminates the disposition effect; rewards exiting bear regimes and staying invested in bull grinds immediately. |
| 2 | [`learn.py`](../src/trader/learn.py) | Raise `gamma=0.995`, `gae_lambda=0.95`; use balanced parallel envs (2–4 per scenario) + `VecNormalize(norm_obs=False, norm_reward=True)`; lower `ent_coef` to `0.01`. | Stabilizes multi-regime gradients and enables 100+ step credit assignment. |
| 3 | [`scenario_evaluation.ipynb`](../notebook/scenario_evaluation.ipynb) | Re-run 500-epoch per-scenario evaluation and check `boom_and_bust` time-in-bear and `steady_grind` trade count. | Quantifies improvement across all four scenarios before adding model complexity. |
| 4 | [`signals.py`](../src/trader/signals.py), [`environment.py`](../src/trader/environment.py) | Only if needed after Step 3: ablate sunk-cost features (`unrealized_pnl`, `rel_to_last_sell`) and add fast 20-day `drift_to_noise` (or recurrent policy). | Sharpens regime transition speed without overfitting entry anchors. |
