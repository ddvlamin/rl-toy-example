---
title: "ADR-0001: Next-Generation Multi-Scenario RL CryptoTrader Architecture"
status: "Proposed"
date: "2026-12-29"
authors: "CryptoTrader Engineering"
tags: ["architecture", "decision", "rl", "trading", "simulation"]
supersedes: ""
superseded_by: ""
---

# ADR-0001: Next-Generation Multi-Scenario RL CryptoTrader Architecture

## Status

**Proposed**

## Context

`CryptoTrader` currently trains and evaluates a `MaskablePPO` agent on 355-step daily synthetic GBM+OU price series across four regimes (`range_bound`, `high_beta_pullbacks`, `boom_and_bust`, `steady_grind`) with binary all-in/all-out actions (`Hold`, `Buy`, `Sell`) and a single initial balance.

Extending `CryptoTrader` to support 1-minute resolution over 1-year episodes (**525,600 ticks/year**), richer market regimes, fractional position sizing, and periodic DCA-style cash injections surfaces four structural bottlenecks that must be resolved before implementation:

1. **Quadratic Simulation & Sliding-Window Bottleneck:** `generate_gbm_regimes()` computes the Ornstein-Uhlenbeck (OU) cycle via an explicit $N \times N$ lower-triangular decay matrix (`decay @ (ou_sigma * ou_shocks)`). At $N = 525{,}600$, a float64 matrix requires $525{,}600^2 \times 8 \approx 2.21\text{ TB}$ of RAM and crashes immediately. Similarly, `signals.py` uses `sliding_window_view` reductions that scale as $O(N \cdot W)$, becoming prohibitive for multi-day or multi-week minute windows ($W \ge 10{,}080$).
2. **RL Horizon & Throughput Collapse at 1-Minute Stepping:** Stepping an RL policy every minute (525,600 agent steps/episode) reduces training throughput to days per run, makes 1-minute price diffusion ($\sim 0.02\%$) 50× smaller than the $1\%$ round-trip fee, and causes `gamma = 0.995` to decay to a 2.3-hour half-life—blinding the agent to multi-day and multi-week trends.
3. **Binary Action Rigidity:** All-in/all-out actions cannot scale into positions gradually, manage cash reserves across flash crashes, or deploy periodic cash inflows without full-portfolio turnover.
4. **Cashflow Distortion of Rewards & Baselines:** Crediting periodic external cash inflows directly to `balance` without adjusting step rewards creates artificial positive reward spikes on injection steps (`V_t / V_{t-1} >> 1`), and comparing against a static lump-sum Buy-and-Hold baseline invalidates evaluation.

## Decision

We adopt the following four architectural decisions as the technical baseline for downstream implementation tickets (#6–#13):

### 1. 1-Minute Simulation with $O(N)$ Dynamics & Decoupled Agent Decision Cadence

- **Linear-Time OU Recurrence:** Replace the $O(N^2)$ matrix multiplication in `generate_gbm_regimes()` with an exact $O(N)$ recurrence using Cython-backed `pandas.Series.ewm(alpha=ou_theta, adjust=False).mean()` applied to `(ou_sigma / ou_theta) * ou_shocks` (with `ou_shocks[0] = 0.0`). Benchmarked at $N = 525{,}600$, this runs in **~14.6 ms**, uses **4.2 MB** RAM, achieves **$\sim 2 \times 10^{-16}$** max error vs. the exact AR(1) recurrence over a full 50,000-step series (float64 machine precision; $\sim 2.2 \times 10^{-18}$ was observed only on the first 1,000 steps), and requires **zero new dependencies** (`scipy` and `numba` are not currently installed).
- **Exact Per-Minute Parameter Rescaling:** Given $\Delta t = 1/1440$ day ($525{,}600$ minutes/year), rescale daily parameters via:
  - Drift: $\mu_{\min} = \mu_{\text{day}} \cdot \Delta t$
  - Diffusion volatility: $\sigma_{\min} = \sigma_{\text{day}} \cdot \sqrt{\Delta t}$
  - Exact continuous-to-discrete OU mapping (preserving calendar-day half-life $t_{1/2}$ and stationary swing std $\sigma_\infty = \sigma_{\text{ou,day}} / \sqrt{1 - (1 - \theta_{\text{day}})^2}$):
    $$\kappa_{\text{day}} = -\ln(1 - \theta_{\text{day}}), \quad \phi_{\min} = e^{-\kappa_{\text{day}} \Delta t}, \quad \theta_{\min} = 1 - \phi_{\min}, \quad \sigma_{\text{ou,min}} = \sigma_\infty \sqrt{1 - \phi_{\min}^2}$$
- **Linear-Time Multi-Scale Features:** Replace $O(N \cdot W)$ `sliding_window_view` reductions for large lookbacks with $O(N)$ cumulative-sum rolling moments and exponential moving averages (`ewm`), spanning minute, hourly, daily, and weekly horizons while remaining strictly causal.
- **Decoupled Simulation Tick vs. Agent Decision Cadence:** Simulate prices and compute causal features at full **1-minute resolution** (`dt = 1 min`), while stepping the RL agent on a configurable `decision_interval_steps` boundary:
  - Default training cadence: **`decision_interval_steps = 60`** (1-hour decisions = **8,760 agent steps/year**) or **`240`** (4-hour decisions = **2,190 agent steps/year**), with `decision_interval_steps = 1` supported for minute-level verification tests.
  - Scale the PPO discount factor `gamma` to maintain a target economic planning half-life $H_{\text{days}}$ (14–21 days):
    $$\gamma = 0.5^{\Delta t_{\text{decision,days}} / H_{\text{days}}}$$
    (e.g., $\gamma \approx 0.998$ for 1-hour cadence with $H = 14$ days; $\gamma \approx 0.994$ for 4-hour cadence with $H = 20$ days).

### 2. Discrete Fractional Action Space Preserving `MaskablePPO`

- Adopt a **7-action discrete fractional action space** in `CryptoTraderEnv`:
  - `0: Hold`
  - `1: Buy 25%` of available cash
  - `2: Buy 50%` of available cash
  - `3: Buy 100%` of available cash
  - `4: Sell 25%` of current crypto holdings
  - `5: Sell 50%` of current crypto holdings
  - `6: Sell 100%` of current crypto holdings
- **Action Safety & Dust Thresholds:** Introduce a configurable `min_trade_notional` (default `10.0` or `0.01 * initial_balance`). Mask any Buy action where `fraction * balance < min_trade_notional` and any Sell action where `fraction * holdings * price < min_trade_notional` (allowing `Sell 100%` only if total holdings value $\ge$ `min_trade_notional`, preventing fee-burning micro-trades).
- **Endogenous Observations:** Replace binary `position` with continuous `allocation_weight = holdings_value / total_portfolio_value` in $[0, 1]$ and `cash_fraction = balance / total_portfolio_value` in $[0, 1]$. When `include_sunk_cost_features=True`, maintain a weighted-average entry price across partial buys and preserve it across partial sells (resetting to `None` only on full exit).

### 3. Cashflow-Neutral Time-Weighted Rewards & Fee-Aware DCA Buy-and-Hold Baseline

Let $V_{t-1}$ be portfolio value at the end of decision step $t-1$, $C_t \ge 0$ be the sum of scheduled cash injections credited during the interval $(t-1, t]$ (added to `balance` before the agent acts at step $t$), and $V_t$ be portfolio value at the end of step $t$:

- **Cashflow-Neutral Step Return (Time-Weighted):** Capital at risk over step $t$ is $V_{t-1} + C_t$.
  - Simple cashflow-neutral return:
    $$r^{\text{agent}}_t = \frac{V_t - (V_{t-1} + C_t)}{V_{t-1} + C_t}$$
  - Log cashflow-neutral return (default `reward_step_excess_log_return`):
    $$R_t = \ln\!\left(\frac{V_t}{V_{t-1} + C_t}\right) - \ln\!\left(\frac{P_t}{P_{t-1}}\right)$$
  - *Invariance guarantee:* Holding 100% cash across an injection step yields $V_t = V_{t-1} + C_t \implies \ln(V_t / (V_{t-1} + C_t)) = 0$ (zero artificial reward spike).
  - For `reward_baseline_delta`, normalize by cumulative contributed capital $K_t = V_0 + \sum_{\tau \le t} C_\tau$; external cashflow $C_t$ cancels identically in $(V_t - B_t) - (V_{t-1} - B_{t-1})$.
- **Fee-Aware DCA Buy-and-Hold Baseline ($B_t$):**
  - Initial purchase at $t_0$: $Q^{\text{BH}}_{t_0} = \frac{V_0 (1 - f)}{P_{t_0}}$
  - On each scheduled injection $C_t > 0$ at price $P_t$:
    $$Q^{\text{BH}}_t = Q^{\text{BH}}_{t-1} + \frac{C_t (1 - f)}{P_t}$$
  - Mark-to-market baseline value: $B_t = Q^{\text{BH}}_t \cdot P_t$ (omitting $(1 - f)$ when `include_fee=False`). Reduces identically to the existing lump-sum formula when $C_t = 0\ \forall t$.
- **Success Metrics:** Keep `success_vs_buy_and_hold` as $V_T \ge B_T (1 - 10^{-9})$ against the DCA baseline, and update `success_vs_initial_balance` / add `success_vs_contributed_capital` as $V_T > K_T$.

### 4. Expanded 8-Scenario Market Suite

Retain the four canonical scenarios (`range_bound`, `high_beta_pullbacks`, `boom_and_bust`, `steady_grind`) rescaled to 1-minute resolution, and add four genuinely distinct regimes:

| Scenario | Market Dynamics | Annualized Behavior (Target) | Expected Optimal Strategy |
| :--- | :--- | :--- | :--- |
| **`secular_bear`** | Persistent negative multi-quarter drift with brief dead-cat rallies and elevated downside diffusion | $\mu_{\text{ann}} \approx -45\%$ to $-60\%$, $\sigma_{\text{ann}} \approx 45\%$ | Capital preservation (stay predominantly in cash; vastly outperforms DCA Buy-and-Hold) |
| **`flash_crash_recovery`** | Moderate positive drift punctuated by discrete log-price jump shocks ($-15\%$ to $-30\%$ sudden drops) with temporary volatility spikes and partial/full mean-reverting recovery | Base $\mu_{\text{ann}} \approx +15\%$, 2–4 jump events/year, elevated post-shock OU | Hold partial cash reserve / dry powder, scale into post-crash dislocations, trim on recovery |
| **`choppy_whipsaw`** | Near-zero net drift, high GBM diffusion volatility, weak/noisy OU reversion where standard oscillators whipsaw | $\mu_{\text{ann}} \approx 0\%$, $\sigma_{\text{ann}} \approx 55\%$, low SNR | Low-turnover patience and conservative fractional sizing to avoid fee bleed |
| **`consolidation_breakout`** | Extended low-volatility sideways compression followed by a sustained directional breakout (bull or bear) with volatility expansion | Phase 1: $\sigma_{\text{ann}} \approx 15\%, \mu \approx 0$; Phase 2: $\sigma_{\text{ann}} \approx 45\%, |\mu_{\text{ann}}| \approx 60\%$ | Stay patient during tight range compression; scale aggressively into trend upon breakout confirmation |

## Consequences

### Positive

- **POS-001**: Reduces 1-year 1-minute OU generation from an infeasible 2.21 TB $O(N^2)$ operation to **~14.6 ms and 4.2 MB** using existing `pandas` Cython primitives with float64 machine-precision equivalence ($\sim 2 \times 10^{-16}$ over 50,000 steps; $\sim 2.2 \times 10^{-18}$ on the first 1,000 steps).
- **POS-002**: Decoupling 1-minute price simulation from configurable hourly/4-hour decision cadence keeps full intra-bar path fidelity (including flash crashes and minute-scale realized volatility) while keeping RL training episodes fast (~2,190–8,760 steps/year) and planning horizons economically meaningful.
- **POS-003**: Discrete fractional actions preserve `MaskablePPO` hard action masking, prevent continuous-action Gaussian micro-rebalancing fee bleed, and keep compatibility with existing callbacks, entropy schedules, and evaluation pipelines.
- **POS-004**: Time-weighted cashflow-neutral rewards and fee-aware DCA Buy-and-Hold accounting mathematically eliminate inflow reward hacking while remaining 100% backwards compatible when cash injections are disabled.
- **POS-005**: Expanding to 8 genuinely distinct regimes tests capital preservation, crash-buying, whipsaw restraint, and breakout detection alongside mean-reversion and Buy-and-Hold.

### Negative

- **NEG-001**: At `decision_interval_steps > 1`, the agent cannot react to intra-interval price moves until the next decision boundary (e.g., up to 60 minutes during a flash crash).
- **NEG-002**: Expanding from 3 to 7 discrete actions increases policy exploration space and may require slightly higher initial entropy or longer warmup before convergence across 8 scenarios.
- **NEG-003**: Precomputing ~25–30 multi-scale float64 features over 525,600 ticks uses ~100–130 MB per parallel worker (~1.0–2.0 GB across 16 workers), requiring `float32` feature storage or careful worker count sizing on memory-constrained machines.
- **NEG-004**: Adding jump shocks and regime-dependent volatility to `generate_gbm_regimes()` slightly increases generator parameter surface area and validation logic.

## Alternatives Considered

### Stepping the RL Agent Every Minute (`decision_interval_steps = 1`)

- **ALT-001**: **Description**: Run the Gymnasium `step()` loop on every 1-minute tick (525,600 steps per episode) with `gamma >= 0.9999`.
- **ALT-002**: **Rejection Reason**: At ~2,000 steps/sec, a single episode takes >4 minutes and 500 episodes take >35 hours; 1-minute returns (~0.02%) are drowned by 1% round-trip fees, and PPO GAE variance explodes at $\gamma \ge 0.9999$. Keeping `decision_interval_steps` configurable still permits minute-level tests without crippling full-year training.

### Continuous Action Space (Target Weight $w \in [0, 1]$ or Signed Trade Fraction $a \in [-1, 1]$)

- **ALT-003**: **Description**: Switch from `MaskablePPO` to standard continuous `PPO` or `SAC` outputting a continuous target allocation weight or signed trade fraction.
- **ALT-004**: **Rejection Reason**: Loses native `MaskablePPO` hard action masking for cash/holdings/dust constraints; Gaussian exploration noise causes continuous small-weight jitter that triggers constant fee-draining micro-trades unless wrapped in an ad-hoc deadband; requires rewriting callbacks, evaluation, and policy inspection tooling for minimal practical benefit over 25%/50%/100% discrete sizing.

### Adding `scipy` or `numba` as Mandatory Core Dependencies for OU Recurrence

- **ALT-005**: **Description**: Add `scipy` (`scipy.signal.lfilter`) or `numba` (`@njit`) to `pyproject.toml` strictly to compute the linear-time AR(1) OU process.
- **ALT-006**: **Rejection Reason**: Neither package is currently installed in `.venv` or `pyproject.toml`. `pandas.Series.ewm(alpha=ou_theta, adjust=False).mean()` is already available, runs in Cython in 14.6 ms for 525,600 steps, and matches the exact recurrence to float64 machine precision (`~2e-16` over 50,000 steps; `2.2e-18` on the first 1,000 steps), avoiding unnecessary dependency bloat.

### Raw Unadjusted Portfolio Return During Cash Injections

- **ALT-007**: **Description**: Keep existing $\ln(V_t / V_{t-1}) - \ln(P_t / P_{t-1})$ reward and credit injections directly into `balance`.
- **ALT-008**: **Rejection Reason**: Every periodic injection creates a large positive reward spike independent of agent actions, corrupting critic value estimates ($V(s)$) and biasing advantage estimation around injection timestamps.

## Implementation Notes

- **IMP-001**: **Ticket Sequencing**: Implement in dependency order across tickets #6 (O(N) minute-resolution GBM), #7 (fractional actions & masking), #8 (multi-scale $O(N)$ causal features), #9 (expanded 8-scenario suite), #10 (periodic cash injections, time-weighted rewards & DCA baseline), #11 (immutable run artifacts & storage-safe Parquet/summary logging), #12 (full training & evaluation), and #13 (artifact-driven diagnostic notebooks).
- **IMP-002**: **Memory Budget for Parallel Workers**: Store precomputed feature matrices in `np.float32` (matching Gym `Box(dtype=np.float32)`) once computed in `np.float64` to cut per-worker memory footprint in half (~50–65 MB per 1-year episode).
- **IMP-003**: **Parquet Dependency Note**: `pyarrow` is not currently installed in `.venv`; Ticket #11 should either add `pyarrow` to `pyproject.toml` for Parquet export or support compressed CSV/Parquet cleanly with explicit dependency declaration.
- **IMP-004**: **Backwards Compatibility**: Default `dt` / `decision_interval_steps` and disabled cash injections (`injection_amount=0.0` or `injection_interval=None`) must keep existing unit test invariants verifiable on short synthetic price arrays.

## References

- **REF-001**: [Implementation Prompt](../prompt.md) — Phase 0 Design & Feasibility Gate and Detailed Requirements.
- **REF-002**: [Stochastic Price Generation Math](../random_walk.md) — Continuous-to-discrete GBM and OU/AR(1) derivations.
- **REF-003**: [Multi-Scenario PPO Bottlenecks](../multi_scenario_bottlenecks.md) — Empirical regime-identifiability, observation normalization, and entropy collapse diagnostics.
- **REF-004**: [GitHub Issue #5](https://github.com/ddvlamin/rl-toy-example/issues/5) — Tracking issue for this Design & Feasibility Gate.
