"""Reward functions for CryptoTraderEnv."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from trader.environment import CryptoTraderEnv

RewardFn = Callable[["CryptoTraderEnv", float, float, float, bool], float]


def reward_realized_trade(
    env: CryptoTraderEnv,
    trade_reward: float,
    prev_portfolio_value: float,
    prev_price: float,
    terminated: bool,
) -> float:
    """Compute realized round-trip trade reward with holding and exit shaping."""
    del prev_portfolio_value, prev_price
    reward = trade_reward
    if env.crypto_holdings > 0.0:
        reward -= env.holding_penalty
        if terminated and env.entry_price is not None:
            current_price = float(env.crypto_prices[env.current_step])
            reward += env._compute_exit_reward(current_price, env.entry_price)
    return float(reward)


def reward_step_excess_return(
    env: CryptoTraderEnv,
    trade_reward: float,
    prev_portfolio_value: float,
    prev_price: float,
    terminated: bool,
) -> float:
    """Compute step-by-step differential return over Buy-and-Hold market return."""
    del trade_reward, terminated
    agent_ret = (env._get_assets_value() - prev_portfolio_value) / prev_portfolio_value
    current_price = float(env.crypto_prices[env.current_step])
    market_ret = (current_price - prev_price) / prev_price
    return float(agent_ret - market_ret)


def reward_step_excess_log_return(
    env: CryptoTraderEnv,
    trade_reward: float,
    prev_portfolio_value: float,
    prev_price: float,
    terminated: bool,
) -> float:
    """Compute step excess log-return: ln(V_t / V_{t-1}) - ln(P_t / P_{t-1})."""
    del trade_reward, terminated
    current_portfolio = env._get_assets_value()
    current_price = float(env.crypto_prices[env.current_step])
    return float(
        math.log(current_portfolio / prev_portfolio_value)
        - math.log(current_price / prev_price)
    )


def reward_hybrid_terminal_excess(
    env: CryptoTraderEnv,
    trade_reward: float,
    prev_portfolio_value: float,
    prev_price: float,
    terminated: bool,
) -> float:
    """Compute realized trade rewards plus terminal excess over Buy-and-Hold."""
    reward = reward_realized_trade(
        env, trade_reward, prev_portfolio_value, prev_price, terminated
    )
    if terminated:
        excess = (
            env._get_assets_value() - env.get_baseline_value(include_fee=True)
        ) / env.initial_balance
        reward += excess
    return float(reward)


def reward_baseline_delta(
    env: CryptoTraderEnv,
    trade_reward: float,
    prev_portfolio_value: float,
    prev_price: float,
    terminated: bool,
) -> float:
    """Compute step change in (portfolio_value - baseline_value) / initial_balance."""
    del trade_reward, terminated
    start_price = float(env.crypto_prices[env.start_step])
    fee_factor = 1.0 - env.transaction_fee_percent
    prev_baseline = env.initial_balance * fee_factor * (prev_price / start_price)
    current_baseline = env.get_baseline_value(include_fee=True)
    current_portfolio = env._get_assets_value()
    delta_gap = (current_portfolio - current_baseline) - (
        prev_portfolio_value - prev_baseline
    )
    return float(delta_gap / env.initial_balance)


def reward_vs_baseline_ratio(
    env: CryptoTraderEnv,
    trade_reward: float,
    prev_portfolio_value: float,
    prev_price: float,
    terminated: bool,
) -> float:
    """Compute relative outperformance (portfolio_value - baseline_value) / baseline_value."""
    del trade_reward, prev_portfolio_value, prev_price, terminated
    baseline_value = env.get_baseline_value(include_fee=True)
    return float((env._get_assets_value() - baseline_value) / baseline_value)
