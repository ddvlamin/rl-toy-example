"""Unit tests for reward functions in trader.rewards."""

from __future__ import annotations

import math

import numpy as np
import pytest
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from trader.environment import Actions, CryptoTraderEnv
from trader.rewards import (
    reward_baseline_delta,
    reward_hybrid_terminal_excess,
    reward_realized_trade,
    reward_step_excess_log_return,
    reward_step_excess_return,
    reward_vs_baseline_ratio,
)


def test_rewards_module_exports_all_reward_functions() -> None:
    """Verify trader.rewards exposes all expected reward callables."""
    reward_fns = (
        reward_realized_trade,
        reward_step_excess_return,
        reward_step_excess_log_return,
        reward_hybrid_terminal_excess,
        reward_baseline_delta,
        reward_vs_baseline_ratio,
    )
    assert all(callable(fn) for fn in reward_fns)


def test_reward_step_excess_log_return_step_semantics_and_telescoping() -> None:
    """Verify cash, buy, hold-crypto, sell, and telescoping sum for excess log-return."""
    prices = np.linspace(95.0, 100.0, 66)
    prices[60] = 100.0
    prices[61] = 110.0  # +10% (in cash -> -ln(1.1))
    prices[62] = 99.0  # -10% (in cash -> -ln(0.9) > 0)
    prices[63] = 108.9  # Buy at 99 -> price rises to 108.9 -> ln(1 - f)
    prices[64] = 120.0  # Hold crypto -> 0.0
    prices[65] = 132.0  # Sell at 120 -> ln(1 - f) - ln(132 / 120)

    fee = 0.005
    env = CryptoTraderEnv(
        initial_balance=1000.0,
        crypto_prices=prices,
        transaction_fee_percent=fee,
        reward_fn=reward_step_excess_log_return,
    )
    env.reset()

    # Step 60 -> 61: Hold in cash during rally
    _, r1, _, _, _ = env.step(int(Actions.Hold))
    assert r1 == pytest.approx(-math.log(110.0 / 100.0), abs=1e-12)

    # Step 61 -> 62: Hold in cash during drop (positive reward)
    _, r2, _, _, _ = env.step(int(Actions.Hold))
    assert r2 == pytest.approx(-math.log(99.0 / 110.0), abs=1e-12)
    assert r2 > 0.0

    # Step 62 -> 63: Buy at 99.0 (fee enters ln(V_t / V_{t-1}), market return cancels)
    _, r3, _, _, _ = env.step(int(Actions.Buy))
    assert r3 == pytest.approx(math.log(1.0 - fee), abs=1e-12)

    # Step 63 -> 64: Hold crypto (market noise cancels out -> 0.0)
    _, r4, _, _, _ = env.step(int(Actions.Hold))
    assert r4 == pytest.approx(0.0, abs=1e-12)

    # Step 64 -> 65: Sell at 120.0 (pays exit fee and misses 120 -> 132 move)
    _, r5, terminated, _, info = env.step(int(Actions.Sell))
    assert terminated is True
    assert r5 == pytest.approx(
        math.log(1.0 - fee) - math.log(132.0 / 120.0), abs=1e-12
    )

    # Telescoping sum equals ln(V_T / V_0) - ln(P_T / P_0)
    total_reward = r1 + r2 + r3 + r4 + r5
    expected_total = math.log(float(info["portfolio_value"]) / 1000.0) - math.log(
        132.0 / 100.0
    )
    assert total_reward == pytest.approx(expected_total, abs=1e-12)


def test_maskable_ppo_with_vec_normalize_reward_only() -> None:
    """Verify MaskablePPO trains cleanly with reward-only VecNormalize and gamma=0.995."""
    prices = np.linspace(95.0, 110.0, 90)
    base_env = CryptoTraderEnv(
        initial_balance=1000.0,
        crypto_prices=prices,
        transaction_fee_percent=0.005,
        target_profit=0.0,
        below_target_penalty=0.0,
        buy_above_last_sell_penalty=0.0,
        holding_penalty=0.0,
        reward_fn=reward_step_excess_log_return,
    )
    env = VecNormalize(
        DummyVecEnv([lambda: base_env]),
        norm_obs=False,
        norm_reward=True,
        gamma=0.995,
    )
    model = MaskablePPO(
        "MlpPolicy",
        env,
        n_steps=16,
        batch_size=16,
        n_epochs=1,
        gamma=0.995,
        gae_lambda=0.95,
        verbose=0,
    )
    model.learn(total_timesteps=32)
    assert env.norm_obs is False
    assert env.norm_reward is True
    assert env.ret_rms.count > 0
    env.close()
