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
from trader.random_walk import GBM_SCENARIOS

logger = logging.getLogger(__name__)


def evaluate_scenario(model: MaskablePPO, scenario_name: str) -> dict[str, Any]:
    """Run one deterministic evaluation episode for a single GBM scenario.

    Args:
        model: Loaded MaskablePPO policy to evaluate.
        scenario_name: Preset scenario key from ``GBM_SCENARIOS``.

    Returns:
        Terminal step ``info`` dictionary from the completed episode.
    """
    base_env = CryptoTraderEnv(
        initial_balance=1000.0,
        transaction_fee_percent=0.001,
        log_ret_window=10,
        zscore_window=60,
        gbm_scenarios=(scenario_name,),
        reward_fn=reward_hybrid_terminal_excess,
        success_fn=success_vs_buy_and_hold,
    )
    eval_env = DummyVecEnv([lambda: base_env])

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
        logger.debug(
            "[%s] Action: %s | Obs: %s", scenario_name, action_enum.name, obs_dict
        )

    logger.info(
        "Evaluation finished | Scenario: %s | Step: %s | Balance: %.2f | "
        "Holdings: %.6f | Price: %.2f | Final Portfolio Value: %.2f | "
        "Buy & Hold Baseline: %.2f | Beat B&H: %s",
        scenario_name,
        terminal_info.get("step"),
        float(terminal_info.get("balance", 0.0)),
        float(terminal_info.get("crypto_holdings", 0.0)),
        float(terminal_info.get("current_price", 0.0)),
        float(terminal_info.get("portfolio_value", 0.0)),
        float(terminal_info.get("baseline_value", 0.0)),
        bool(terminal_info.get("is_success", False)),
    )
    eval_env.close()
    return terminal_info


def main() -> None:
    """Evaluate a saved MaskablePPO policy across all four GBM market scenarios."""
    logging.basicConfig(level=logging.INFO)

    logger.info(
        "Evaluating saved MaskablePPO policy across GBM scenarios: %s.",
        list(GBM_SCENARIOS),
    )
    model = MaskablePPO.load("maskable_ppo_crypto_trader")
    for scenario_name in GBM_SCENARIOS:
        evaluate_scenario(model, scenario_name)


if __name__ == "__main__":
    main()
