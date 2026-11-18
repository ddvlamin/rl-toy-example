"""Evaluation script for a trained MaskablePPO cryptocurrency trading agent."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks
from stable_baselines3.common.vec_env import DummyVecEnv

from trader.environment import (
    Actions,
    CryptoTraderEnv,
    reward_hybrid_terminal_excess,
    success_vs_buy_and_hold,
)

logger = logging.getLogger(__name__)


def main() -> None:
    """Evaluate a saved MaskablePPO policy over one full episode."""
    logging.basicConfig(level=logging.INFO)

    logger.info("Initializing dynamic GBM regime evaluation environment.")
    gbm_kwargs = {
        "regime_lengths": (100, 80, 90, 85),
        "regime_drifts": (0.0012, -0.0004, 0.0013, 0.0002),
        "volatility": 0.0065,
        "ou_theta": 0.15,
        "ou_sigma": 0.0040,
        "initial_price": 100.0,
    }
    # Available reward_fn: reward_realized_trade, reward_step_excess_return,
    # reward_hybrid_terminal_excess, reward_baseline_delta, reward_vs_baseline_ratio
    # Available success_fn: success_vs_buy_and_hold, success_vs_gross_buy_and_hold,
    # success_vs_initial_balance
    base_env = CryptoTraderEnv(
        initial_balance=1000.0,
        transaction_fee_percent=0.001,
        log_ret_window=10,
        zscore_window=60,
        gbm_kwargs=gbm_kwargs,
        reward_fn=reward_hybrid_terminal_excess,
        success_fn=success_vs_buy_and_hold,
    )

    eval_env = DummyVecEnv([lambda: base_env])

    model = MaskablePPO.load("maskable_ppo_crypto_trader", env=eval_env)

    obs = eval_env.reset()
    done = False
    terminal_info: dict[str, Any] = {}
    while not done:
        masks = get_action_masks(eval_env)
        action, _ = model.predict(obs, deterministic=True, action_masks=masks)
        action_enum = Actions(int(action[0]))
        step_obs, _, dones, infos = eval_env.step(action)
        if not isinstance(step_obs, np.ndarray):
            raise TypeError("Expected Box ndarray observation from DummyVecEnv.")
        obs = step_obs
        done = bool(dones[0])
        terminal_info = infos[0]
        obs_vec = terminal_info.get("terminal_observation", obs[0]) if done else obs[0]
        obs_dict = dict(
            zip(base_env.feature_names, (float(val) for val in obs_vec), strict=True)
        )
        logger.info("Action: %s | Obs: %s", action_enum.name, obs_dict)

    logger.info(
        "Evaluation finished | Step: %s | Balance: %.2f | Holdings: %.6f | "
        "Price: %.2f | Final Portfolio Value: %.2f",
        terminal_info.get("step"),
        float(terminal_info.get("balance", 0.0)),
        float(terminal_info.get("crypto_holdings", 0.0)),
        float(terminal_info.get("current_price", 0.0)),
        float(terminal_info.get("portfolio_value", 0.0)),
    )
    eval_env.close()


if __name__ == "__main__":
    main()
